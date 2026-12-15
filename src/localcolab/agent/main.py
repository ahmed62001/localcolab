"""CLI entrypoint for running the LocalColab Agent inside a Colab runtime."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import ssl
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
)

from localcolab import __version__
from localcolab.agent.transfer_server import (
    BUILD_ID_RE,
    AgentControlHandler,
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.errors import ErrorCategory, InvalidInputError, LocalColabError, ServerStartupError
from localcolab.protocol import (
    PROTOCOL_VERSION,
    BuildJobState,
    BuildJobStatus,
    CacheEntryMetadata,
    ControlAction,
    ControlRequest,
    ControlResponse,
    KvCacheType,
    LlamaServerConfig,
    ModelDownloadManifest,
)

CONTROL_SECRET_ENV = "LOCALCOLAB_CONTROL_SECRET"
_MAX_SEEN_REQUEST_IDS = 1024


class _EmptyPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _BuildLlamaPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    work_dir: StrictStr | None = None


class _BuildStatusPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    build_id: StrictStr
    tail_lines: StrictInt = Field(default=20, ge=1, le=2000)


class _BuildLogPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    build_id: StrictStr
    offset: StrictInt = Field(default=0, ge=0)
    limit: StrictInt = Field(default=200, ge=1, le=2000)


class _VerifyCachedBuildPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    build_id: StrictStr
    expected_archive_sha256: StrictStr
    expected_binary_sha256: StrictStr


class _UploadDrivePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    build_id: StrictStr
    expected_sha256: StrictStr | None = None
    drive_mount_dir: StrictStr = "/content/drive"
    metadata: CacheEntryMetadata | None = None


class _DownloadReleaseBuildPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    build_id: StrictStr
    url: StrictStr
    expected_archive_sha256: StrictStr
    expected_size_bytes: StrictInt | None = Field(default=None, ge=0)


class _GetLogsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_lines: StrictInt = Field(default=200, ge=1, le=5000)


class _DownloadModelPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest: ModelDownloadManifest
    hf_token: StrictStr | None = None


class _DownloadStatusPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    download_id: StrictStr


class _StartServerPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: LlamaServerConfig | None = None
    build_id: StrictStr | None = None
    model_path: StrictStr | None = None
    mmproj_path: StrictStr | None = None
    host: StrictStr = "127.0.0.1"
    port: StrictInt = Field(default=8081, ge=1, le=65535)
    alias: StrictStr | None = None
    context_length: StrictInt | None = Field(default=None, ge=1)
    total_ctx_size: StrictInt | None = Field(default=None, ge=1)
    parallel_slots: StrictInt = Field(default=1, ge=1)
    gpu_layers: StrictInt = 999
    cache_type_k: KvCacheType = KvCacheType.F16
    cache_type_v: KvCacheType = KvCacheType.F16
    flash_attn: StrictBool = True
    batch_size: StrictInt = Field(default=2048, ge=1)
    ubatch_size: StrictInt = Field(default=512, ge=1)
    enable_jinja: StrictBool = True
    chat_template: StrictStr | None = None
    metrics_enabled: StrictBool = True
    max_oom_attempts: StrictInt = Field(default=5, ge=0)
    readiness_timeout: StrictInt | StrictFloat = Field(default=60.0, gt=0)
    poll_interval: StrictInt | StrictFloat = Field(default=0.2, gt=0)
    verify_tool_calling: StrictBool = True


_ACTION_PAYLOAD_MODELS: dict[ControlAction, type[BaseModel]] = {
    ControlAction.HEALTH: _EmptyPayload,
    ControlAction.INSPECT_RUNTIME: _EmptyPayload,
    ControlAction.BUILD_LLAMA: _BuildLlamaPayload,
    ControlAction.BUILD_STATUS: _BuildStatusPayload,
    ControlAction.BUILD_LOG: _BuildLogPayload,
    ControlAction.VERIFY_CACHED_BUILD: _VerifyCachedBuildPayload,
    ControlAction.UPLOAD_DRIVE: _UploadDrivePayload,
    ControlAction.DOWNLOAD_RELEASE_BUILD: _DownloadReleaseBuildPayload,
    ControlAction.DOWNLOAD_MODEL: _DownloadModelPayload,
    ControlAction.DOWNLOAD_STATUS: _DownloadStatusPayload,
    ControlAction.START_SERVER: _StartServerPayload,
    ControlAction.SERVER_STATUS: _EmptyPayload,
    ControlAction.STOP_SERVER: _EmptyPayload,
    ControlAction.COLLECT_METRICS: _EmptyPayload,
    ControlAction.GET_LOGS: _GetLogsPayload,
    ControlAction.SHUTDOWN: _EmptyPayload,
}


@dataclass
class _BuildJob:
    build_id: str
    work_dir: Path
    log_path: Path
    started_monotonic: float
    state: BuildJobState = BuildJobState.RUNNING
    stage: str = "starting"
    progress: str = "Initializing build job..."
    metadata: CacheEntryMetadata | None = None
    error_message: str | None = None
    finished_monotonic: float | None = None


@dataclass
class _BuildJobManager:
    work_dir: Path
    builds_dir: Path
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _jobs: dict[str, _BuildJob] = field(default_factory=dict)

    def start_build(self, *, requested_work_dir: str | None = None) -> BuildJobStatus:
        from localcolab.agent.build_llama import build_and_package_llama, make_build_id
        from localcolab.agent.runtime_info import inspect_runtime

        info = inspect_runtime()
        build_id = make_build_id(info)
        build_work_dir = (
            Path(requested_work_dir)
            if isinstance(requested_work_dir, str) and requested_work_dir
            else self.work_dir / "build_work"
        )
        for candidate in (self.builds_dir, *self.builds_dir.parents):
            if candidate.is_symlink():
                raise InvalidInputError(
                    summary=f"Refusing symlinked builds directory: {candidate}.",
                    suggested_fix="Provide a non-symlink builds directory path.",
                )
        build_work_dir.mkdir(parents=True, exist_ok=True)
        self.builds_dir.mkdir(parents=True, exist_ok=True)

        work_log_path = build_work_dir / "build.log"
        served_log_path = self.builds_dir / f"{build_id}.build.log"

        with self._lock:
            existing = self._jobs.get(build_id)
            if existing is not None and existing.state == BuildJobState.RUNNING:
                return self._snapshot_locked(existing, tail_lines=20)

            work_log_path.write_text("", encoding="utf-8")
            if served_log_path.is_symlink() or served_log_path.exists():
                served_log_path.unlink(missing_ok=True)
            try:
                served_log_path.symlink_to(work_log_path)
            except OSError:
                served_log_path.write_text("", encoding="utf-8")

            job = _BuildJob(
                build_id=build_id,
                work_dir=build_work_dir,
                log_path=work_log_path,
                started_monotonic=time.monotonic(),
            )
            self._jobs[build_id] = job

        def _on_stage(step: str, detail: str) -> None:
            with self._lock:
                job.stage = step
                job.progress = detail[:300]

        def _worker() -> None:
            try:
                archive_path, metadata = build_and_package_llama(
                    info,
                    build_work_dir,
                    on_stage=_on_stage,
                )
                target_archive = self.builds_dir / f"{metadata.build_id}.tar.gz"
                if archive_path.resolve() != target_archive.resolve():
                    shutil.copy2(archive_path, target_archive)
                metadata_path = self.builds_dir / f"{metadata.build_id}.metadata.json"
                metadata_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
                with self._lock:
                    job.state = BuildJobState.DONE
                    job.stage = "completed"
                    job.progress = f"Packaged {metadata.build_id}"
                    job.metadata = metadata
                    job.finished_monotonic = time.monotonic()
            except Exception as exc:
                # Clean up any partial archive so it can never be mistaken for a valid cache entry.
                for stale in (
                    self.builds_dir / f"{build_id}.tar.gz",
                    self.builds_dir / f"{build_id}.tar.gz.tmp",
                    self.builds_dir / f"{build_id}.metadata.json",
                ):
                    stale.unlink(missing_ok=True)
                err_msg = exc.summary if isinstance(exc, LocalColabError) else str(exc)
                with self._lock:
                    job.state = BuildJobState.FAILED
                    job.stage = "failed"
                    job.progress = err_msg[:300]
                    job.error_message = err_msg
                    job.finished_monotonic = time.monotonic()
            finally:
                if not served_log_path.is_symlink() and work_log_path.is_file():
                    shutil.copy2(work_log_path, served_log_path)

        thread = threading.Thread(
            target=_worker,
            name=f"localcolab-build-{build_id}",
            daemon=True,
        )
        thread.start()

        with self._lock:
            return self._snapshot_locked(job, tail_lines=20)

    def get_status(self, build_id: str, *, tail_lines: int = 20) -> BuildJobStatus:
        with self._lock:
            job = self._jobs.get(build_id)
            if job is None:
                raise InvalidInputError(
                    summary=f"Build job '{build_id}' was not found.",
                    suggested_fix="Start a build with ControlAction.BUILD_LLAMA first.",
                )
            return self._snapshot_locked(job, tail_lines=tail_lines)

    def get_log_slice(
        self,
        build_id: str,
        *,
        offset: int = 0,
        limit: int = 200,
    ) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(build_id)
            log_path = (
                job.log_path if job is not None else self.builds_dir / f"{build_id}.build.log"
            )
        if not log_path.is_file():
            raise InvalidInputError(
                summary=f"Build log for '{build_id}' was not found.",
                suggested_fix="Ensure a build has started for this build_id.",
            )
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        safe_offset = max(0, offset)
        safe_limit = max(1, min(limit, 2000))
        sliced = lines[safe_offset : safe_offset + safe_limit]
        return {
            "build_id": build_id,
            "offset": safe_offset,
            "total_lines": len(lines),
            "lines": sliced,
        }

    def _snapshot_locked(self, job: _BuildJob, *, tail_lines: int) -> BuildJobStatus:
        end_t = job.finished_monotonic if job.finished_monotonic is not None else time.monotonic()
        elapsed = max(0.0, end_t - job.started_monotonic)
        all_lines: list[str] = []
        if job.log_path.is_file():
            all_lines = job.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = all_lines[-max(1, tail_lines) :] if tail_lines > 0 else []
        return BuildJobStatus(
            build_id=job.build_id,
            state=job.state,
            stage=job.stage,
            progress=job.progress,
            elapsed_seconds=round(elapsed, 2),
            log_tail=tail,
            log_total_lines=len(all_lines),
            metadata=job.metadata,
            error_message=job.error_message,
            build_log_path=str(job.log_path),
        )


def _validate_build_id(build_id: Any) -> str:
    if (
        not isinstance(build_id, str)
        or build_id in {".", ".."}
        or not BUILD_ID_RE.fullmatch(build_id)
    ):
        raise InvalidInputError(
            summary=f"Invalid build_id {build_id!r}.",
            suggested_fix="Provide a build_id matching [A-Za-z0-9._-]+ (not '.' or '..').",
        )
    return build_id


def _resolve_verify_dir(work_dir: Path, build_id: str) -> Path:
    """Resolve and verify containment of ``work_dir / 'verify' / build_id``."""
    safe_id = _validate_build_id(build_id)
    verify_root = (work_dir / "verify").resolve()
    extract_dir = (verify_root / safe_id).resolve()
    if verify_root not in extract_dir.parents:
        raise InvalidInputError(
            summary=f"Invalid build_id {build_id!r}: escapes verify directory.",
            suggested_fix="Provide a build_id matching [A-Za-z0-9._-]+ (not '.' or '..').",
        )
    return extract_dir


def _resolve_verified_llama_binary(
    build_id: str,
    *,
    work_dir: Path,
    builds_dir: Path,
) -> Path:
    """Resolve `bin/llama-server` for a verified build, extracting safely if needed."""
    from localcolab.agent.build_llama import safe_extract_tar

    safe_id = _validate_build_id(build_id)
    extract_root = _resolve_verify_dir(work_dir, safe_id)
    binary_path = (extract_root / "bin" / "llama-server").resolve()
    if not binary_path.is_file():
        archive_path = builds_dir / f"{safe_id}.tar.gz"
        if not archive_path.is_file():
            raise ServerStartupError(
                summary=f"Verified llama.cpp build '{safe_id}' is not present on the Agent.",
                cause=f"Missing both {binary_path} and {archive_path}.",
                suggested_fix=(
                    "Ensure the cached or newly built llama.cpp archive is verified first."
                ),
            )
        safe_extract_tar(archive_path, extract_root)
        binary_path = (extract_root / "bin" / "llama-server").resolve()

    if extract_root not in binary_path.parents or not binary_path.is_file():
        raise ServerStartupError(
            summary=f"Verified llama-server binary for build '{safe_id}' could not be located.",
            cause=f"Invalid or missing binary at {binary_path}.",
        )
    return binary_path


def _validate_verified_binary_path(raw_binary_path: str, *, work_dir: Path) -> Path:
    """Ensure a caller-supplied `binary_path` resolves strictly inside `work_dir / 'verify'`."""
    verify_root = (work_dir / "verify").resolve()
    candidate = Path(raw_binary_path)
    if not candidate.is_absolute():
        raise InvalidInputError(
            summary="START_SERVER binary_path must be an absolute path inside work_dir/verify/.",
            suggested_fix="Omit binary_path and pass build_id, or pass a verified binary path.",
        )
    if candidate.is_symlink():
        raise InvalidInputError(
            summary=f"Refusing symlinked START_SERVER binary_path: {raw_binary_path}.",
            suggested_fix="Provide a verified non-symlink llama-server binary path.",
        )
    resolved = candidate.resolve()
    if verify_root not in resolved.parents:
        raise InvalidInputError(
            summary="START_SERVER binary_path must reside inside verified work_dir/verify/.",
            suggested_fix="Provide a verified build_id or binary inside work_dir/verify/.",
        )
    return resolved


def _build_server_config_from_payload(
    parsed: _StartServerPayload,
    *,
    work_dir: Path,
    builds_dir: Path,
) -> LlamaServerConfig:
    if parsed.config is not None:
        cfg = parsed.config
        if cfg.binary_path:
            verified = _validate_verified_binary_path(cfg.binary_path, work_dir=work_dir)
            return cfg.model_copy(update={"binary_path": str(verified)})
        if parsed.build_id:
            verified = _resolve_verified_llama_binary(
                parsed.build_id,
                work_dir=work_dir,
                builds_dir=builds_dir,
            )
            return cfg.model_copy(update={"binary_path": str(verified)})
        raise InvalidInputError(
            summary="START_SERVER config must specify a verified binary_path or build_id.",
            suggested_fix="Provide a verified build_id or binary inside work_dir/verify/.",
        )

    if parsed.build_id:
        binary_path = _resolve_verified_llama_binary(
            parsed.build_id,
            work_dir=work_dir,
            builds_dir=builds_dir,
        )
        return LlamaServerConfig(
            binary_path=str(binary_path),
            model_path=parsed.model_path or "",
            mmproj_path=parsed.mmproj_path,
            host=parsed.host,
            port=parsed.port,
            alias=parsed.alias or "",
            context_length=parsed.context_length if parsed.context_length is not None else 2048,
            total_ctx_size=parsed.total_ctx_size if parsed.total_ctx_size is not None else 2048,
            parallel_slots=parsed.parallel_slots,
            gpu_layers=parsed.gpu_layers,
            cache_type_k=parsed.cache_type_k,
            cache_type_v=parsed.cache_type_v,
            flash_attn=parsed.flash_attn,
            batch_size=parsed.batch_size,
            ubatch_size=parsed.ubatch_size,
            enable_jinja=parsed.enable_jinja,
            chat_template=parsed.chat_template,
            metrics_enabled=parsed.metrics_enabled,
        )

    raise InvalidInputError(
        summary="START_SERVER payload must include either 'config' or 'build_id'.",
        suggested_fix="Provide a valid LlamaServerConfig or build_id.",
    )


def build_control_handler(
    *,
    work_dir: Path,
    builds_dir: Path,
    shutdown_event: threading.Event,
    allow_non_colab_for_tests: bool = False,
    release_ssl_context: ssl.SSLContext | None = None,
) -> AgentControlHandler:
    """Create the Agent control request dispatcher with lazy runtime/build/drive/serving imports."""
    from localcolab.agent.download_model import DownloadJobManager
    from localcolab.agent.serving import LlamaServerManager

    job_manager = _BuildJobManager(work_dir=work_dir, builds_dir=builds_dir)
    download_manager = DownloadJobManager(models_root=work_dir / "models")
    server_manager = LlamaServerManager(log_dir=work_dir)
    replay_lock = threading.Lock()
    seen_request_ids: OrderedDict[str, None] = OrderedDict()

    def _handle(req: ControlRequest) -> ControlResponse:
        with replay_lock:
            if req.request_id in seen_request_ids:
                return ControlResponse(
                    request_id=req.request_id,
                    ok=False,
                    error_category=ErrorCategory.INVALID_INPUT.value,
                    error_message=f"Duplicate or replayed request_id '{req.request_id}' rejected.",
                )
            seen_request_ids[req.request_id] = None
            while len(seen_request_ids) > _MAX_SEEN_REQUEST_IDS:
                seen_request_ids.popitem(last=False)

        try:
            payload_model = _ACTION_PAYLOAD_MODELS.get(req.action)
            if payload_model is None:
                raise InvalidInputError(
                    summary=f"Unsupported control action '{req.action}'.",
                    suggested_fix="Ensure CLI and Agent versions match.",
                )
            try:
                parsed_payload = payload_model.model_validate(req.payload)
            except ValidationError as exc:
                raise InvalidInputError(
                    summary=f"Invalid payload for action '{req.action.value}'.",
                    cause=str(exc),
                    suggested_fix="Provide a payload matching the strict Agent control schema.",
                ) from exc

            if req.action == ControlAction.HEALTH:
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data={
                        "protocol_version": PROTOCOL_VERSION,
                        "agent_version": __version__,
                        "status": "ok",
                    },
                )

            if req.action == ControlAction.INSPECT_RUNTIME:
                from localcolab.agent.runtime_info import inspect_runtime

                info = inspect_runtime()
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=info.model_dump(mode="json"),
                )

            if req.action == ControlAction.BUILD_LLAMA:
                assert isinstance(parsed_payload, _BuildLlamaPayload)
                status = job_manager.start_build(requested_work_dir=parsed_payload.work_dir or None)
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=status.model_dump(mode="json"),
                )

            if req.action == ControlAction.BUILD_STATUS:
                assert isinstance(parsed_payload, _BuildStatusPayload)
                build_id = _validate_build_id(parsed_payload.build_id)
                status = job_manager.get_status(build_id, tail_lines=parsed_payload.tail_lines)
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=status.model_dump(mode="json"),
                )

            if req.action == ControlAction.BUILD_LOG:
                assert isinstance(parsed_payload, _BuildLogPayload)
                build_id = _validate_build_id(parsed_payload.build_id)
                log_slice = job_manager.get_log_slice(
                    build_id,
                    offset=parsed_payload.offset,
                    limit=parsed_payload.limit,
                )
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=log_slice,
                )

            if req.action == ControlAction.VERIFY_CACHED_BUILD:
                from localcolab.agent.build_llama import verify_and_smoke_test_archive

                assert isinstance(parsed_payload, _VerifyCachedBuildPayload)
                build_id = _validate_build_id(parsed_payload.build_id)
                archive_path = builds_dir / f"{build_id}.tar.gz"
                extract_dir = _resolve_verify_dir(work_dir, build_id)
                result = verify_and_smoke_test_archive(
                    archive_path,
                    extract_dir,
                    expected_archive_sha256=parsed_payload.expected_archive_sha256,
                    expected_binary_sha256=parsed_payload.expected_binary_sha256,
                )
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=result.model_dump(mode="json"),
                )

            if req.action == ControlAction.UPLOAD_DRIVE:
                from localcolab.agent.drive import copy_build_to_drive

                assert isinstance(parsed_payload, _UploadDrivePayload)
                build_id = _validate_build_id(parsed_payload.build_id)
                drive_mount_dir = Path(parsed_payload.drive_mount_dir)
                archive_path = builds_dir / f"{build_id}.tar.gz"
                metadata_path = builds_dir / f"{build_id}.metadata.json"
                if parsed_payload.metadata is not None:
                    metadata = parsed_payload.metadata
                elif metadata_path.is_file():
                    metadata = CacheEntryMetadata.model_validate_json(
                        metadata_path.read_text(encoding="utf-8")
                    )
                else:
                    raise InvalidInputError(
                        summary=f"Metadata for build '{build_id}' is not available on the Agent.",
                        suggested_fix="Upload or build the artifact before requesting Drive copy.",
                    )
                drive_result = copy_build_to_drive(
                    archive_path,
                    metadata,
                    drive_mount_dir=drive_mount_dir,
                )
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=drive_result.model_dump(mode="json"),
                )

            if req.action == ControlAction.DOWNLOAD_RELEASE_BUILD:
                from localcolab.agent.build_llama import download_pinned_release_archive

                assert isinstance(parsed_payload, _DownloadReleaseBuildPayload)
                build_id = _validate_build_id(parsed_payload.build_id)
                if not parsed_payload.url.strip():
                    raise InvalidInputError(
                        summary="DOWNLOAD_RELEASE_BUILD payload requires a non-empty 'url'.",
                        suggested_fix="Provide the pinned HTTPS release archive URL.",
                    )
                if not parsed_payload.expected_archive_sha256.strip():
                    raise InvalidInputError(
                        summary=(
                            "DOWNLOAD_RELEASE_BUILD payload requires 'expected_archive_sha256'."
                        ),
                        suggested_fix="Provide the pinned archive SHA-256 digest.",
                    )

                for candidate in (builds_dir, *builds_dir.parents):
                    if candidate.is_symlink():
                        raise InvalidInputError(
                            summary=f"Refusing symlinked builds directory: {candidate}.",
                            suggested_fix="Provide a non-symlink builds directory path.",
                        )
                builds_dir.mkdir(parents=True, exist_ok=True)
                dest_path = builds_dir / f"{build_id}.tar.gz"
                dl_result = download_pinned_release_archive(
                    parsed_payload.url,
                    dest_path,
                    build_id=build_id,
                    expected_archive_sha256=parsed_payload.expected_archive_sha256,
                    expected_size_bytes=parsed_payload.expected_size_bytes,
                    ssl_context=release_ssl_context,
                    allow_non_colab_for_tests=allow_non_colab_for_tests,
                )
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=dl_result.model_dump(mode="json"),
                )

            if req.action == ControlAction.COLLECT_METRICS:
                from localcolab.agent.metrics import collect_agent_metrics

                metrics_payload = collect_agent_metrics(server_manager)
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=metrics_payload.model_dump(mode="json"),
                )

            if req.action == ControlAction.GET_LOGS:
                from localcolab.agent.metrics import read_remote_logs

                assert isinstance(parsed_payload, _GetLogsPayload)
                entries = read_remote_logs(
                    work_dir,
                    server_manager.log_path,
                    max_lines=parsed_payload.max_lines,
                )
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data={"entries": [entry.model_dump(mode="json") for entry in entries]},
                )

            if req.action == ControlAction.DOWNLOAD_MODEL:
                assert isinstance(parsed_payload, _DownloadModelPayload)
                hf_token = parsed_payload.hf_token if parsed_payload.hf_token else None
                dl_status = download_manager.start_download(
                    parsed_payload.manifest,
                    hf_token=hf_token,
                    allow_non_colab_for_tests=allow_non_colab_for_tests,
                )
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=dl_status.model_dump(mode="json"),
                )

            if req.action == ControlAction.DOWNLOAD_STATUS:
                assert isinstance(parsed_payload, _DownloadStatusPayload)
                if not parsed_payload.download_id.strip():
                    raise InvalidInputError(
                        summary="DOWNLOAD_STATUS payload requires a non-empty 'download_id'.",
                        suggested_fix="Provide the download_id returned by DOWNLOAD_MODEL.",
                    )
                dl_status = download_manager.get_status(parsed_payload.download_id)
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=dl_status.model_dump(mode="json"),
                )

            if req.action == ControlAction.START_SERVER:
                assert isinstance(parsed_payload, _StartServerPayload)
                server_cfg = _build_server_config_from_payload(
                    parsed_payload,
                    work_dir=work_dir,
                    builds_dir=builds_dir,
                )
                srv_status = server_manager.start_server(
                    server_cfg,
                    max_oom_attempts=parsed_payload.max_oom_attempts,
                    readiness_timeout=float(parsed_payload.readiness_timeout),
                    poll_interval=float(parsed_payload.poll_interval),
                    verify_tool_calling=parsed_payload.verify_tool_calling,
                )
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=srv_status.model_dump(mode="json"),
                )

            if req.action == ControlAction.SERVER_STATUS:
                srv_status = server_manager.get_status()
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=srv_status.model_dump(mode="json"),
                )

            if req.action == ControlAction.STOP_SERVER:
                srv_status = server_manager.stop_server()
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data=srv_status.model_dump(mode="json"),
                )

            if req.action == ControlAction.SHUTDOWN:
                download_manager.cleanup_all()
                server_manager.stop_server()
                shutdown_event.set()
                return ControlResponse(
                    request_id=req.request_id,
                    ok=True,
                    data={"shutting_down": True},
                )

            raise InvalidInputError(
                summary=f"Unsupported control action '{req.action}'.",
                suggested_fix="Ensure CLI and Agent versions match.",
            )
        except LocalColabError as exc:
            return ControlResponse(
                request_id=req.request_id,
                ok=False,
                error_category=exc.category.value,
                error_message=exc.summary,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            from localcolab.agent.metrics import _redact_inline

            return ControlResponse(
                request_id=req.request_id,
                ok=False,
                error_category=ErrorCategory.INTERNAL_ERROR.value,
                error_message=_redact_inline(str(exc)),
            )

    return _handle


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localcolab-agent",
        description="LocalColab in-Colab Agent loopback HTTPS server.",
    )
    parser.add_argument(
        "--serve-loopback",
        action="store_true",
        help="Run the authenticated loopback HTTPS control/transfer server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback TCP port to bind on 127.0.0.1 (0 picks an ephemeral port).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/content/.localcolab/agent"),
        help="Working directory inside the Colab runtime.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the LocalColab Agent CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.serve_loopback:
        parser.print_help(sys.stderr)
        return 2

    control_secret = os.environ.pop(CONTROL_SECRET_ENV, "").strip()
    if not control_secret:
        print(
            f"Error: {CONTROL_SECRET_ENV} environment variable must be set.",
            file=sys.stderr,
        )
        return 2

    work_dir: Path = args.work_dir
    builds_dir = work_dir / "builds"
    cert_dir = work_dir / "certs"
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(cert_dir)

    shutdown_event = threading.Event()
    control_handler = build_control_handler(
        work_dir=work_dir,
        builds_dir=builds_dir,
        shutdown_event=shutdown_event,
    )

    server = AgentHttpsServer(
        control_secret=control_secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=control_handler,
        host="127.0.0.1",
        port=args.port,
    )

    def _on_signal(signum: int, _frame: Any) -> None:
        shutdown_event.set()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    server.start()
    try:
        ready_payload = {
            "status": "ready",
            "host": "127.0.0.1",
            "port": server.port,
            "cert_pem": cert_pem,
            "protocol_version": PROTOCOL_VERSION,
            "agent_version": __version__,
        }
        print(json.dumps(ready_payload), flush=True)
        shutdown_event.wait()
    finally:
        server.stop()
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
