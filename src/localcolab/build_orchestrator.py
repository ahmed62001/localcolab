"""Phase 2 orchestrator for verified `llama.cpp` build reuse, first-use builds, and Drive sync."""

from __future__ import annotations

import hmac
import inspect
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field

from localcolab.cache import _validate_archive_filename, validate_build_id
from localcolab.config import ensure_secure_dir
from localcolab.errors import BuildFailureError, CacheCorruptError, DriveUploadError
from localcolab.models import ColabAdapterProtocol
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_BUILD_RELEASES,
    PINNED_LLAMA_CPP_COMMIT,
    AgentArtifactManifest,
    AgentClientProtocol,
    AgentDeployerProtocol,
    BuildCacheStoreProtocol,
    BuildJobStatus,
    BuildProfile,
    BuildTransferMode,
    BuildTransferPath,
    CacheEntryMetadata,
    DriveTransferResult,
    PinnedBuildRelease,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
)


def _format_smoke_failure_reasons(
    smoke: RemoteSmokeTestResult,
    expected_binary_sha256: str,
) -> list[str]:
    parts: list[str] = []
    if smoke.error:
        parts.append(smoke.error)
    if smoke.missing_shared_libs:
        missing_list = ", ".join(smoke.missing_shared_libs)
        parts.append(f"missing shared libraries: {missing_list}")
    if smoke.binary_sha256 is not None and not hmac.compare_digest(
        smoke.binary_sha256.lower(),
        expected_binary_sha256.lower(),
    ):
        parts.append(
            f"binary SHA-256 mismatch (expected {expected_binary_sha256}, "
            f"got {smoke.binary_sha256})"
        )
    if not parts:
        parts.append("remote smoke test failed")
    return parts


def _smoke_passed_with_matching_binary(
    smoke: RemoteSmokeTestResult,
    expected_binary_sha256: str,
) -> bool:
    if not smoke.passed:
        return False
    if smoke.binary_sha256 is None:
        return True
    actual = smoke.binary_sha256.lower()
    expected = expected_binary_sha256.lower()
    if not actual.isascii() or not expected.isascii():
        return False
    return hmac.compare_digest(actual, expected)


class BuildPreparationResult(BaseModel):
    """Outcome of preparing a verified `llama.cpp` build for an active Colab session."""

    model_config = ConfigDict(extra="forbid")

    entry: CacheEntryMetadata
    reused_cache: bool
    transfer_path: BuildTransferPath = BuildTransferPath.SSH_LOOPBACK_UPLOAD
    runtime_info: RuntimeEnvironmentInfo
    agent_manifest: AgentArtifactManifest
    notes: list[str] = Field(default_factory=list)


def _is_profile_compatible(
    profile: BuildProfile,
    runtime_info: RuntimeEnvironmentInfo,
) -> bool:
    if profile.build_profile_version != BUILD_PROFILE_VERSION:
        return False
    if profile.llama_cpp_commit != PINNED_LLAMA_CPP_COMMIT:
        return False
    if profile.cuda_arch != runtime_info.cuda_arch:
        return False
    if profile.gpu_compute_capability != runtime_info.gpu_compute_capability:
        return False

    try:
        build_cuda = Version(profile.cuda_version)
        runtime_cuda = Version(runtime_info.cuda_version)
    except InvalidVersion:
        return False
    if runtime_cuda.major != build_cuda.major or runtime_cuda.minor < build_cuda.minor:
        return False

    if profile.glibc_version and runtime_info.glibc_version:
        try:
            build_glibc = Version(profile.glibc_version)
            runtime_glibc = Version(runtime_info.glibc_version)
        except InvalidVersion:
            return False
        if runtime_glibc < build_glibc:
            return False

    return True


def find_pinned_release(
    runtime_info: RuntimeEnvironmentInfo,
    *,
    releases: Sequence[PinnedBuildRelease] = PINNED_BUILD_RELEASES,
    cache_store: BuildCacheStoreProtocol | None = None,
) -> PinnedBuildRelease | None:
    """Return the first pinned prebuilt GitHub release compatible with `runtime_info`."""
    for release in releases:
        if cache_store is not None:
            compat = cache_store.check_compatibility(
                release.to_cache_metadata(),
                runtime_info,
            )
            if compat.compatible:
                return release
        elif _is_profile_compatible(release.profile, runtime_info):
            return release
    return None


class BuildCacheOrchestrator:
    """Coordinate Agent deploy, cache reuse/verification, rebuilds, and optional Drive sync."""

    def __init__(
        self,
        cache_store: BuildCacheStoreProtocol,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cache_store = cache_store
        self._logger = logger or logging.getLogger(__name__)

    def prepare_llama_build(
        self,
        session_name: str,
        *,
        adapter: ColabAdapterProtocol,
        deployer: AgentDeployerProtocol,
        agent_client: AgentClientProtocol,
        staging_dir: Path,
        allow_rebuild: bool = True,
        on_build_progress: Callable[[BuildJobStatus, list[str]], None] | None = None,
        build_log_path: Path | None = None,
        transfer_mode: BuildTransferMode = BuildTransferMode.AUTO,
        pinned_releases: Sequence[PinnedBuildRelease] | None = None,
    ) -> BuildPreparationResult:
        """Deploy/verify Agent, reuse a verified compatible build, or build inside Colab."""
        # 1. Deploy and verify the version-matched Agent artifact (AgentMismatchError stops here).
        agent_manifest = deployer.deploy_and_verify(adapter, session_name)

        # 2. Inspect target Colab runtime hardware/CUDA/glibc environment.
        runtime_info = agent_client.inspect_runtime()
        notes: list[str] = []

        # 3. Check pinned GitHub release path when transfer_mode is AUTO or GITHUB_RELEASE.
        if transfer_mode in (BuildTransferMode.AUTO, BuildTransferMode.GITHUB_RELEASE):
            releases = PINNED_BUILD_RELEASES if pinned_releases is None else pinned_releases
            pinned = find_pinned_release(
                runtime_info,
                releases=releases,
                cache_store=self.cache_store,
            )
            if pinned is None:
                if transfer_mode == BuildTransferMode.GITHUB_RELEASE:
                    raise BuildFailureError(
                        summary=(
                            f"No pinned GitHub release build matches runtime GPU "
                            f"{runtime_info.gpu_name} (sm_{runtime_info.cuda_arch}, "
                            f"CUDA {runtime_info.cuda_version})."
                        ),
                        cause=(
                            f"Runtime profile (compute_capability="
                            f"{runtime_info.gpu_compute_capability}, "
                            f"cuda_arch={runtime_info.cuda_arch}, "
                            f"cuda_version={runtime_info.cuda_version}, "
                            f"glibc={runtime_info.glibc_version}) has no matching pinned release."
                        ),
                        suggested_fix=(
                            "Retry with `--build-transfer ssh-upload` or `--build-transfer auto` "
                            "to use local cache upload or build inside Colab."
                        ),
                        runtime_may_be_active=True,
                    )
            else:
                download_fn = getattr(agent_client, "download_release_build", None)
                if not callable(download_fn):
                    raise BuildFailureError(
                        summary="Agent client does not support GitHub release build downloads.",
                        suggested_fix="Retry with `--build-transfer ssh-upload`.",
                        runtime_may_be_active=True,
                    )

                # Download directly inside Colab. Do NOT silently fall back on any failure.
                dl_result = download_fn(
                    pinned.build_id,
                    url=pinned.url,
                    expected_archive_sha256=pinned.archive_sha256,
                    expected_size_bytes=pinned.archive_size_bytes,
                )
                smoke = agent_client.verify_cached_build(
                    pinned.build_id,
                    expected_archive_sha256=pinned.archive_sha256,
                    expected_binary_sha256=pinned.binary_sha256,
                )
                if not _smoke_passed_with_matching_binary(smoke, pinned.binary_sha256):
                    failure_reasons = _format_smoke_failure_reasons(smoke, pinned.binary_sha256)
                    raise CacheCorruptError(
                        summary=(
                            f"Pinned GitHub release '{pinned.build_id}' failed remote "
                            f"verification: {'; '.join(failure_reasons)}"
                        ),
                        cause="; ".join(failure_reasons),
                        suggested_fix="Retry or explicitly use `--build-transfer ssh-upload`.",
                        runtime_may_be_active=True,
                    )

                elapsed_note = getattr(dl_result, "elapsed_seconds", 0.0)
                notes.append(
                    f"Downloaded and verified pinned GitHub release build '{pinned.build_id}' "
                    f"in {elapsed_note:.2f}s."
                )
                return BuildPreparationResult(
                    entry=pinned.to_cache_metadata(),
                    reused_cache=True,
                    transfer_path=BuildTransferPath.GITHUB_RELEASE,
                    runtime_info=runtime_info,
                    agent_manifest=agent_manifest,
                    notes=notes,
                )

        # 4. Evaluate local cached builds against the inspected runtime (SSH loopback upload).
        candidates = self.cache_store.find_compatible_builds(runtime_info)

        for entry, compat in candidates:
            if not compat.compatible:
                reason_text = "; ".join(compat.reasons)
                msg = f"Skipped incompatible cached build '{entry.build_id}': {reason_text}"
                self._logger.info(msg)
                notes.append(msg)
                continue

            verification = self.cache_store.verify_build(entry.build_id)
            if not verification.valid or verification.entry != entry:
                reason_text = (
                    "; ".join(verification.reasons)
                    if verification.reasons
                    else "Verified metadata does not match candidate entry."
                )
                msg = f"Skipped locally corrupted cached build '{entry.build_id}': {reason_text}"
                self._logger.warning(msg)
                notes.append(msg)
                continue

            archive_path = self.cache_store.archive_path_for(entry)
            if archive_path != self.cache_store.archive_path_for(verification.entry):
                msg = (
                    f"Skipped locally corrupted cached build '{entry.build_id}': "
                    "archive path does not match verified entry."
                )
                self._logger.warning(msg)
                notes.append(msg)
                continue
            try:
                agent_client.upload_build(
                    entry.build_id,
                    archive_path,
                    expected_sha256=entry.archive_sha256,
                )
                smoke = agent_client.verify_cached_build(
                    entry.build_id,
                    expected_archive_sha256=entry.archive_sha256,
                    expected_binary_sha256=entry.binary_sha256,
                )
            except CacheCorruptError as exc:
                msg = (
                    f"Cached build '{entry.build_id}' failed remote integrity check: {exc.summary}"
                )
                self._logger.warning(msg)
                notes.append(msg)
                continue

            if _smoke_passed_with_matching_binary(smoke, entry.binary_sha256):
                notes.append(f"Reused verified cached build '{entry.build_id}'.")
                return BuildPreparationResult(
                    entry=entry,
                    reused_cache=True,
                    transfer_path=BuildTransferPath.SSH_LOOPBACK_UPLOAD,
                    runtime_info=runtime_info,
                    agent_manifest=agent_manifest,
                    notes=notes,
                )

            failure_reasons = _format_smoke_failure_reasons(smoke, entry.binary_sha256)
            msg = (
                f"Cached build '{entry.build_id}' failed remote verification: "
                f"{'; '.join(failure_reasons)}"
            )
            self._logger.warning(msg)
            notes.append(msg)

        # 4. No verified compatible build succeeded — rebuild inside Colab if permitted.
        if not allow_rebuild:
            cause = "; ".join(notes) if notes else "No cached builds exist for this runtime."
            raise CacheCorruptError(
                summary=(
                    "No compatible verified cached llama.cpp build is available and "
                    "rebuilding is disabled."
                ),
                cause=cause,
                runtime_may_be_active=True,
            )

        build_kwargs: dict[str, object] = {}
        try:
            sig = inspect.signature(agent_client.build_llama)
            if "on_progress" in sig.parameters and on_build_progress is not None:
                build_kwargs["on_progress"] = on_build_progress
            if "log_save_path" in sig.parameters and build_log_path is not None:
                build_kwargs["log_save_path"] = build_log_path
        except (TypeError, ValueError):
            pass

        built_meta = agent_client.build_llama(**build_kwargs)  # type: ignore[arg-type]
        validate_build_id(built_meta.build_id)
        _validate_archive_filename(built_meta.archive_filename)
        ensure_secure_dir(staging_dir)
        staging_root = staging_dir.resolve()
        raw_staged_name = f"{built_meta.build_id}-{built_meta.archive_filename}"
        staged_path = (staging_dir / raw_staged_name).resolve()
        if staged_path.parent != staging_root:
            raise CacheCorruptError(
                summary=f"Refusing unsafe staging path for build '{built_meta.build_id}'.",
                cause=f"Resolved staging path {staged_path} escaped {staging_root}.",
                runtime_may_be_active=True,
            )
        try:
            agent_client.download_build(
                built_meta.build_id,
                staged_path,
                expected_sha256=built_meta.archive_sha256,
            )
            stored = self.cache_store.store_build(staged_path, built_meta)
        finally:
            staged_path.unlink(missing_ok=True)

        notes.append(f"Built and cached new llama.cpp build '{stored.build_id}'.")
        return BuildPreparationResult(
            entry=stored,
            reused_cache=False,
            transfer_path=BuildTransferPath.IN_COLAB_BUILD,
            runtime_info=runtime_info,
            agent_manifest=agent_manifest,
            notes=notes,
        )

    def upload_build_to_drive(
        self,
        build_id: str,
        *,
        skip: bool = False,
        confirmed: bool = False,
        session_name: str | None = None,
        adapter: ColabAdapterProtocol | None = None,
        agent_client: AgentClientProtocol | None = None,
        drive_mount_dir: str = "/content/drive",
    ) -> DriveTransferResult:
        """Optionally upload a locally verified build archive to Google Drive with SHA-256 check."""
        if skip:
            return DriveTransferResult(
                build_id=build_id,
                skipped=True,
                uploaded=False,
                verified=False,
                message="Skipped optional Google Drive upload; continuing with local cache.",
            )

        if not confirmed:
            raise DriveUploadError(
                summary="Google Drive upload requires explicit user confirmation.",
                cause=(
                    "Google Drive is strictly optional and upload was called without confirmation."
                ),
                suggested_fix=(
                    "Confirm the Google Drive upload explicitly or pass `--skip` to continue "
                    "using the local cache alone."
                ),
            )

        verification = self.cache_store.verify_build(build_id)
        if not verification.valid or verification.entry is None:
            raise CacheCorruptError(
                summary=(
                    f"Refusing to upload cached build '{build_id}' to Google Drive: "
                    "local verification failed."
                ),
                cause="; ".join(verification.reasons),
            )
        entry = verification.entry

        if not session_name or adapter is None or agent_client is None:
            raise DriveUploadError(
                summary="An active Colab session is required for optional Google Drive upload.",
                cause="Missing session_name, adapter, or agent_client.",
                suggested_fix=(
                    "Start an active Colab session before uploading to Drive, or skip Drive "
                    "upload (`--skip`)."
                ),
            )

        adapter.mount_drive(session_name, mount_path=drive_mount_dir)
        archive_path = self.cache_store.archive_path_for(entry)
        agent_client.upload_build(
            entry.build_id,
            archive_path,
            expected_sha256=entry.archive_sha256,
        )
        result = agent_client.upload_to_drive(
            entry.build_id,
            expected_sha256=entry.archive_sha256,
            drive_mount_dir=drive_mount_dir,
        )

        if not result.verified or result.sha256 != entry.archive_sha256 or not result.remote_path:
            raise DriveUploadError(
                summary=(
                    f"Google Drive post-transfer SHA-256 verification failed for build "
                    f"'{entry.build_id}'."
                ),
                cause=(
                    f"verified={result.verified}, expected_sha256={entry.archive_sha256}, "
                    f"actual_sha256={result.sha256}, remote_path={result.remote_path!r}"
                ),
                runtime_may_be_active=True,
            )

        self.cache_store.record_drive_upload(entry.build_id, result.remote_path, result.sha256)
        return result
