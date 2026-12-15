"""Unit tests for Agent protocol validation and deterministic Agent bundle deployment."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from localcolab import __version__
from localcolab.agent_bundle import (
    COLD_KERNEL_EXEC_TIMEOUT_SECONDS,
    MANIFEST_ENTRY_NAME,
    AgentDeployer,
    build_agent_bundle,
    verify_agent_manifest_match,
)
from localcolab.errors import AgentMismatchError, ColabProvisioningError, InvalidInputError
from localcolab.models import ExecResult, SessionRecord, SessionStatus, StopResult
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_BUILD_RELEASES,
    PINNED_LLAMA_CPP_COMMIT,
    PINNED_LLAMA_CPP_REPO,
    PINNED_LLAMA_CPP_TAG,
    PROTOCOL_VERSION,
    AgentMetricsPayload,
    BuildTransferMode,
    BuildTransferPath,
    ControlAction,
    ControlRequest,
    ControlResponse,
    GatewayMetricsSnapshot,
    IdleWarningEvent,
    MetricQuality,
    MetricValue,
    PinnedBuildRelease,
    ReleaseDownloadResult,
    RemoteLogEntry,
    RestartDiff,
    RuntimeTelemetrySnapshot,
    StatusSnapshot,
    parse_control_request,
    parse_control_response,
)


class _FakeColabAdapter:
    """Minimal fake adapter recording upload, exec_code, and remove_file calls."""

    def __init__(
        self,
        *,
        exec_stdout_override: str | None = None,
        exec_returncode: int = 0,
        exec_stderr: str = "",
        mutate_uploaded_bytes: bool = False,
        require_parent_dir: bool = False,
        upload_error: Exception | None = None,
        mkdir_returncode: int = 0,
        mkdir_stderr: str = "",
    ) -> None:
        self.uploads: list[tuple[str, Path, str]] = []
        self.exec_calls: list[tuple[str, str | None]] = []
        self.exec_timeouts: list[float] = []
        self.removals: list[tuple[str, str]] = []
        self.created_dirs: set[str] = set()
        self._remote_files: dict[str, bytes] = {}
        self._exec_stdout_override = exec_stdout_override
        self._exec_returncode = exec_returncode
        self._exec_stderr = exec_stderr
        self._mutate_uploaded_bytes = mutate_uploaded_bytes
        self._require_parent_dir = require_parent_dir
        self._upload_error = upload_error
        self._mkdir_returncode = mkdir_returncode
        self._mkdir_stderr = mkdir_stderr

    def upload_file(
        self,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout: float = 300.0,
    ) -> None:
        del timeout
        if self._upload_error is not None:
            raise self._upload_error
        parent_dir = remote_path.rsplit("/", 1)[0] if "/" in remote_path else "/"
        if self._require_parent_dir and parent_dir not in self.created_dirs:
            raise ColabProvisioningError(
                summary=f"`colab upload` failed: parent directory '{parent_dir}' does not exist.",
                cause="404 Not Found",
                runtime_may_be_active=True,
            )
        self.uploads.append((session_name, local_path, remote_path))
        data = local_path.read_bytes()
        if self._mutate_uploaded_bytes:
            data = data + b"corrupted"
        self._remote_files[remote_path] = data

    def exec_code(
        self,
        session_name: str,
        *,
        code: str | None = None,
        file_path: Path | None = None,
        timeout: float = 60.0,
        env: Any = None,
    ) -> ExecResult:
        del file_path, env
        self.exec_calls.append((session_name, code))
        self.exec_timeouts.append(timeout)
        if code is not None and ".mkdir(parents=True, exist_ok=True)" in code:
            if self._mkdir_returncode != 0:
                return ExecResult(
                    returncode=self._mkdir_returncode,
                    stdout="",
                    stderr=self._mkdir_stderr,
                )
            match = re.search(r"Path\((['\"])(.+?)\1\)\.mkdir", code)
            if match:
                self.created_dirs.add(match.group(2))
            return ExecResult(returncode=0, stdout="", stderr="")
        if self._exec_returncode != 0:
            return ExecResult(
                returncode=self._exec_returncode,
                stdout="",
                stderr=self._exec_stderr,
            )
        if self._exec_stdout_override is not None:
            return ExecResult(returncode=0, stdout=self._exec_stdout_override, stderr="")

        # Simulate executing the stdlib-only verification against the uploaded zip bytes
        assert self.uploads
        _, local_path, remote_path = self.uploads[-1]
        remote_bytes = self._remote_files[remote_path]
        digest = hashlib.sha256(remote_bytes).hexdigest()
        with zipfile.ZipFile(local_path, "r") as zf:
            manifest = json.loads(zf.read(MANIFEST_ENTRY_NAME).decode("utf-8"))
        out = json.dumps(
            {
                "sha256": digest,
                "agent_version": manifest["agent_version"],
                "protocol_version": manifest["protocol_version"],
            }
        )
        return ExecResult(returncode=0, stdout=out + "\n", stderr="")

    def remove_file(self, session_name: str, remote_path: str) -> None:
        self.removals.append((session_name, remote_path))
        self._remote_files.pop(remote_path, None)


def test_parse_control_request_roundtrip_and_fail_closed() -> None:
    req = ControlRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id="req-123",
        action=ControlAction.HEALTH,
        payload={"ping": True},
    )
    parsed = parse_control_request(req.model_dump_json())
    assert parsed == req

    # Unknown protocol version fails closed with AgentMismatchError
    with pytest.raises(AgentMismatchError):
        parse_control_request(
            {
                "protocol_version": "9.9",
                "request_id": "req-123",
                "action": "health",
            }
        )

    # Missing protocol version fails closed with AgentMismatchError
    with pytest.raises(AgentMismatchError):
        parse_control_request({"request_id": "req-123", "action": "health"})

    # Extra unknown field fails closed with InvalidInputError
    with pytest.raises(InvalidInputError):
        parse_control_request(
            {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": "req-123",
                "action": "health",
                "unexpected": 1,
            }
        )

    # Missing required field fails closed with InvalidInputError
    with pytest.raises(InvalidInputError):
        parse_control_request({"protocol_version": PROTOCOL_VERSION, "action": "health"})

    # Malformed JSON fails closed with InvalidInputError
    with pytest.raises(InvalidInputError):
        parse_control_request("{not valid json")


def test_parse_control_response_roundtrip_and_fail_closed() -> None:
    resp = ControlResponse(
        protocol_version=PROTOCOL_VERSION,
        request_id="req-456",
        ok=True,
        data={"status": "ok"},
    )
    parsed = parse_control_response(resp.model_dump_json().encode("utf-8"))
    assert parsed == resp

    # Unknown protocol version fails closed
    with pytest.raises(AgentMismatchError):
        parse_control_response(
            {
                "protocol_version": "0.1",
                "request_id": "req-456",
                "ok": True,
            }
        )

    # Extra field fails closed
    with pytest.raises(InvalidInputError):
        parse_control_response(
            {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": "req-456",
                "ok": True,
                "rogue": "value",
            }
        )

    # Missing required field fails closed
    with pytest.raises(InvalidInputError):
        parse_control_response({"protocol_version": PROTOCOL_VERSION, "request_id": "req-456"})


def test_build_agent_bundle_is_deterministic(tmp_path: Path) -> None:
    path_a, manifest_a = build_agent_bundle(tmp_path / "run_a")
    path_b, manifest_b = build_agent_bundle(tmp_path / "run_b")

    assert path_a.name == f"localcolab-agent-{__version__}.pyz"
    assert manifest_a.sha256 == manifest_b.sha256
    assert manifest_a.size_bytes == manifest_b.size_bytes
    assert manifest_a.files == manifest_b.files
    assert path_a.read_bytes() == path_b.read_bytes()

    with zipfile.ZipFile(path_a, "r") as zf:
        names = zf.namelist()
        assert names == sorted(names)
        assert "__main__.py" in names
        assert MANIFEST_ENTRY_NAME in names
        assert "localcolab/__init__.py" in names
        assert "localcolab/errors.py" in names
        assert "localcolab/models.py" in names
        assert "localcolab/protocol.py" in names
        assert "localcolab/agent/main.py" in names
        assert "localcolab/agent/transfer_server.py" in names
        manifest_json = json.loads(zf.read(MANIFEST_ENTRY_NAME).decode("utf-8"))
        assert manifest_json == {
            "agent_version": __version__,
            "protocol_version": PROTOCOL_VERSION,
        }


def test_verify_agent_manifest_match_rejects_mismatches(tmp_path: Path) -> None:
    _, manifest = build_agent_bundle(tmp_path)

    verify_agent_manifest_match(
        manifest,
        observed_version=manifest.agent_version,
        observed_protocol=manifest.protocol_version,
        observed_sha256=manifest.sha256,
    )

    with pytest.raises(AgentMismatchError):
        verify_agent_manifest_match(
            manifest,
            observed_version="9.9.9",
            observed_protocol=manifest.protocol_version,
            observed_sha256=manifest.sha256,
        )

    with pytest.raises(AgentMismatchError):
        verify_agent_manifest_match(
            manifest,
            observed_version=manifest.agent_version,
            observed_protocol="2.0",
            observed_sha256=manifest.sha256,
        )

    with pytest.raises(AgentMismatchError):
        verify_agent_manifest_match(
            manifest,
            observed_version=manifest.agent_version,
            observed_protocol=manifest.protocol_version,
            observed_sha256="0" * 64,
        )


def test_agent_deployer_success(tmp_path: Path) -> None:
    adapter = _FakeColabAdapter()
    deployer = AgentDeployer()

    manifest = deployer.deploy_and_verify(
        adapter,  # type: ignore[arg-type]
        "lc-session-1",
        work_dir=tmp_path,
    )

    assert manifest.agent_version == __version__
    assert manifest.protocol_version == PROTOCOL_VERSION
    assert len(adapter.uploads) == 1
    assert len(adapter.exec_calls) == 2
    assert adapter.exec_timeouts == [COLD_KERNEL_EXEC_TIMEOUT_SECONDS, 60.0]
    assert adapter.removals == []

    # Verification snippet must use only stdlib and never import/run localcolab
    mkdir_code = adapter.exec_calls[0][1] or ""
    assert ".mkdir(parents=True, exist_ok=True)" in mkdir_code
    verify_code = adapter.exec_calls[1][1] or ""
    assert "import hashlib, json, zipfile" in verify_code
    assert "import localcolab" not in verify_code


def test_agent_deployer_hash_mismatch_removes_remote_file(tmp_path: Path) -> None:
    adapter = _FakeColabAdapter(mutate_uploaded_bytes=True)
    deployer = AgentDeployer()

    with pytest.raises(AgentMismatchError) as exc_info:
        deployer.deploy_and_verify(
            adapter,  # type: ignore[arg-type]
            "lc-session-1",
            work_dir=tmp_path,
        )

    assert len(adapter.removals) == 1
    assert adapter.removals[0][0] == "lc-session-1"
    assert adapter.removals[0][1].endswith(f"localcolab-agent-{__version__}.pyz")
    assert "Removed unverified remote artifact" in (exc_info.value.recovery_attempted or "")


def test_agent_deployer_version_mismatch_removes_remote_file(tmp_path: Path) -> None:
    _, expected = build_agent_bundle(tmp_path / "expected")
    bad_stdout = json.dumps(
        {
            "sha256": expected.sha256,
            "agent_version": "0.0.1-stale",
            "protocol_version": PROTOCOL_VERSION,
        }
    )
    adapter = _FakeColabAdapter(exec_stdout_override=bad_stdout)
    deployer = AgentDeployer()

    with pytest.raises(AgentMismatchError):
        deployer.deploy_and_verify(
            adapter,  # type: ignore[arg-type]
            "lc-session-2",
            work_dir=tmp_path / "deploy",
        )

    assert len(adapter.removals) == 1
    assert adapter.removals[0][0] == "lc-session-2"


def test_agent_deployer_exec_failure_removes_remote_file(tmp_path: Path) -> None:
    adapter = _FakeColabAdapter(exec_returncode=1, exec_stderr="zipfile.BadZipFile")
    deployer = AgentDeployer()

    with pytest.raises(AgentMismatchError):
        deployer.deploy_and_verify(
            adapter,  # type: ignore[arg-type]
            "lc-session-3",
            work_dir=tmp_path,
        )

    assert len(adapter.removals) == 1


def test_agent_deployer_creates_missing_remote_parent_dir_on_fresh_runtime(tmp_path: Path) -> None:
    adapter = _FakeColabAdapter(require_parent_dir=True)
    deployer = AgentDeployer()

    manifest = deployer.deploy_and_verify(
        adapter,  # type: ignore[arg-type]
        "lc-session-fresh",
        work_dir=tmp_path,
    )

    assert manifest.agent_version == __version__
    assert "/content/.localcolab/agent" in adapter.created_dirs
    assert len(adapter.uploads) == 1
    assert len(adapter.exec_calls) == 2


def test_agent_deployer_upload_failure_is_reported_diagnosably(tmp_path: Path) -> None:
    adapter = _FakeColabAdapter(
        upload_error=ColabProvisioningError(
            summary="`colab upload` failed with exit code 1.",
            cause="HTTP 500 from Jupyter contents API",
            suggested_fix="Retry upload or inspect runtime health.",
            runtime_may_be_active=True,
        )
    )
    deployer = AgentDeployer()

    with pytest.raises(ColabProvisioningError) as exc_info:
        deployer.deploy_and_verify(
            adapter,  # type: ignore[arg-type]
            "lc-session-upload-err",
            work_dir=tmp_path,
        )

    assert "`colab upload` failed with exit code 1." in exc_info.value.summary
    assert "HTTP 500" in (exc_info.value.cause or "")
    assert len(adapter.exec_calls) == 1
    assert adapter.uploads == []


def test_pinned_build_releases_and_transfer_enums() -> None:
    assert BuildTransferPath.GITHUB_RELEASE.value == "github_release"
    assert BuildTransferPath.SSH_LOOPBACK_UPLOAD.value == "ssh_loopback_upload"
    assert BuildTransferPath.IN_COLAB_BUILD.value == "in_colab_build"
    assert BuildTransferMode.AUTO.value == "auto"
    assert BuildTransferMode.GITHUB_RELEASE.value == "github_release"
    assert BuildTransferMode.SSH_UPLOAD.value == "ssh_upload"

    assert len(PINNED_BUILD_RELEASES) == 2
    rel = PINNED_BUILD_RELEASES[0]
    assert isinstance(rel, PinnedBuildRelease)
    assert rel.build_id == "llama-v1.1.1-sm75-cuda13.0-1579b025"
    assert rel.archive_filename == "llama-v1.1.1-sm75-cuda13.0-1579b025.tar.gz"
    assert rel.archive_size_bytes == 188585240
    assert rel.archive_sha256 == "c93c58b8a8f2c0efd3b2f06e331c57546daaf303860741a6ebf483775b6a35d5"
    assert rel.binary_sha256 == "c7897f950e0f671159928b0ccf849b750d93b30e017cfe1fdcf7d9d82d5d1ede"
    assert rel.profile.gpu_name == "Tesla T4"
    assert rel.profile.gpu_compute_capability == "7.5"
    assert rel.profile.cuda_arch == "75"
    assert rel.profile.cuda_version == "13.0"
    assert rel.profile.driver_version == "580.82.07"
    assert rel.profile.glibc_version == "2.39"
    assert rel.profile.llama_cpp_repo == PINNED_LLAMA_CPP_REPO
    assert rel.profile.llama_cpp_tag == PINNED_LLAMA_CPP_TAG
    assert rel.profile.llama_cpp_commit == PINNED_LLAMA_CPP_COMMIT

    l4_rel = PINNED_BUILD_RELEASES[1]
    assert isinstance(l4_rel, PinnedBuildRelease)
    assert l4_rel.build_id == "llama-v1.1.1-sm89-cuda13.0-1579b025"
    assert l4_rel.url == (
        "https://github.com/ahmed62001/localcolab-builds/releases/download/"
        "llama-v1.1.1-sm89-cuda13.0-1579b025/"
        "llama-v1.1.1-sm89-cuda13.0-1579b025.tar.gz"
    )
    assert l4_rel.archive_filename == "llama-v1.1.1-sm89-cuda13.0-1579b025.tar.gz"
    assert l4_rel.archive_size_bytes == 179289957
    assert (
        l4_rel.archive_sha256 == "d04e28a9d6d08e5fa3b1ed1e727273c91d18d5608621b1cbb339009f90f61bef"
    )
    assert (
        l4_rel.binary_sha256 == "c7897f950e0f671159928b0ccf849b750d93b30e017cfe1fdcf7d9d82d5d1ede"
    )
    assert l4_rel.profile.build_profile_version == BUILD_PROFILE_VERSION
    assert l4_rel.profile.gpu_name == "Tesla L4"
    assert l4_rel.profile.gpu_compute_capability == "8.9"
    assert l4_rel.profile.cuda_arch == "89"
    assert l4_rel.profile.cuda_version == "13.0"
    assert l4_rel.profile.driver_version == "none-cpu-cross-compile"
    assert l4_rel.profile.glibc_version == "2.39"
    assert l4_rel.profile.llama_cpp_repo == PINNED_LLAMA_CPP_REPO
    assert l4_rel.profile.llama_cpp_tag == PINNED_LLAMA_CPP_TAG
    assert l4_rel.profile.llama_cpp_commit == PINNED_LLAMA_CPP_COMMIT

    l4_meta = l4_rel.to_cache_metadata()
    assert l4_meta.build_id == l4_rel.build_id
    assert l4_meta.archive_filename == l4_rel.archive_filename
    assert l4_meta.archive_size_bytes == l4_rel.archive_size_bytes
    assert l4_meta.archive_sha256 == l4_rel.archive_sha256
    assert l4_meta.binary_sha256 == l4_rel.binary_sha256
    assert l4_meta.profile == l4_rel.profile
    assert l4_meta.smoke_test_passed is True
    assert l4_meta.created_at == datetime(2026, 12, 12, 1, 30, 32, tzinfo=UTC)
    assert l4_meta.verified_at == datetime(2026, 12, 12, 1, 30, 32, tzinfo=UTC)

    meta = rel.to_cache_metadata()
    assert meta.build_id == rel.build_id
    assert meta.smoke_test_passed is True
    assert meta.created_at == datetime(2026, 12, 12, 1, 30, 32, tzinfo=UTC)

    custom_ts = datetime(2026, 12, 13, 0, 0, 0, tzinfo=UTC)
    meta_custom = rel.to_cache_metadata(created_at=custom_ts)
    assert meta_custom.created_at == custom_ts

    dl_res = ReleaseDownloadResult(
        build_id=rel.build_id,
        url=rel.url,
        archive_sha256=rel.archive_sha256,
        archive_size_bytes=rel.archive_size_bytes,
    )
    assert dl_res.verified is True
    assert dl_res.elapsed_seconds == 0.0


def test_phase5_control_actions_gateway_and_monitoring_schemas() -> None:
    assert ControlAction.DOWNLOAD_RELEASE_BUILD.value == "download_release_build"
    assert ControlAction.COLLECT_METRICS.value == "collect_metrics"
    assert ControlAction.GET_LOGS.value == "get_logs"

    gw = GatewayMetricsSnapshot(generation_tokens_per_sec=42.5)
    assert gw.generation_tokens_per_sec == 42.5

    mv_unavail = MetricValue()
    assert mv_unavail.format_display() == "unavailable"
    mv_unavail_detail = MetricValue(quality=MetricQuality.UNAVAILABLE, detail="agent offline")
    assert mv_unavail_detail.format_display() == "unavailable (agent offline)"

    mv_measured = MetricValue(value=15360, unit="MiB", quality=MetricQuality.MEASURED)
    assert mv_measured.format_display() == "15360 MiB (measured)"

    mv_est = MetricValue(
        value=38.456,
        unit="tok/s",
        quality=MetricQuality.ESTIMATED,
        detail="from gateway",
    )
    assert mv_est.format_display() == "38.46 tok/s (estimated; from gateway)"

    now = datetime(2026, 12, 13, 2, 0, 0, tzinfo=UTC)
    agent_payload = AgentMetricsPayload(
        gpu_name="Tesla T4",
        vram_total_mib=15360,
        vram_used_mib=4096,
        vram_free_mib=11264,
        vram_quality=MetricQuality.MEASURED,
        llama_server_state="ready",
        llama_server_pid=1234,
        llama_server_healthy=True,
        llama_slots_active=1,
        llama_slots_idle=3,
        captured_at=now,
    )
    assert agent_payload.vram_quality is MetricQuality.MEASURED

    log_entry = RemoteLogEntry(timestamp="2026-12-13T02:00:00Z", source="agent", message="ok")
    assert log_entry.source == "agent"

    telemetry = RuntimeTelemetrySnapshot(
        session_id="sess-1",
        captured_at=now,
        build_transfer_path=BuildTransferPath.GITHUB_RELEASE,
        generation_tokens_per_sec=25.0,
        generation_speed_quality=MetricQuality.MEASURED,
    )
    assert telemetry.idle_warning_active is False

    status = StatusSnapshot(has_active_session=True, session_state="ready", session_id="sess-1")
    assert status.vram_total.quality is MetricQuality.UNAVAILABLE
    assert status.build_transfer_path == "unavailable"

    diff = RestartDiff(
        previous_session_id="sess-0",
        previous_status="disconnected",
        was_disconnected=True,
        build_reused_cache=True,
        build_transfer_path=BuildTransferPath.SSH_LOOPBACK_UPLOAD,
    )
    assert diff.was_disconnected is True

    warn = IdleWarningEvent(
        idle_seconds=905.0,
        warning_count=1,
        warned_at=now,
        message="Session idle for 15m.",
    )
    assert warn.warning_count == 1


def test_phase5_models_forbid_extra_and_secret_fields() -> None:
    now = datetime(2026, 12, 13, 2, 0, 0, tzinfo=UTC)
    for model_cls, base_kwargs in [
        (
            PinnedBuildRelease,
            {
                "build_id": "b1",
                "url": "https://example.com/b1.tar.gz",
                "archive_filename": "b1.tar.gz",
                "archive_sha256": "a" * 64,
                "archive_size_bytes": 100,
                "binary_sha256": "b" * 64,
                "profile": PINNED_BUILD_RELEASES[0].profile,
            },
        ),
        (
            ReleaseDownloadResult,
            {
                "build_id": "b1",
                "url": "https://example.com/b1.tar.gz",
                "archive_sha256": "a" * 64,
                "archive_size_bytes": 100,
            },
        ),
        (MetricValue, {}),
        (AgentMetricsPayload, {"captured_at": now}),
        (RemoteLogEntry, {"source": "agent", "message": "hi"}),
        (RuntimeTelemetrySnapshot, {"session_id": "s1", "captured_at": now}),
        (StatusSnapshot, {"has_active_session": False, "session_state": "idle"}),
        (RestartDiff, {"previous_session_id": "s0", "previous_status": "stopped"}),
        (
            IdleWarningEvent,
            {"idle_seconds": 900.0, "warning_count": 1, "warned_at": now, "message": "idle"},
        ),
        (
            StopResult,
            {"session_name": "lc-1", "confirmed": True, "message": "Stopped"},
        ),
    ]:
        with pytest.raises(ValidationError):
            model_cls.model_validate({**base_kwargs, "api_key": "lc_sk_forbidden"})

    # SessionRecord & StopResult Phase 5 optional fields
    rec = SessionRecord(
        session_id="s1",
        colab_session_name="lc-1",
        model_input="org/model",
        status=SessionStatus.READY,
        created_at=now,
        updated_at=now,
        build_id="b1",
        build_transfer_path="github_release",
        build_transfer_mode="auto",
        vram_total_mib=15360,
        local_process_pid=1001,
        tunnel_pids=[1002, 1003],
        readiness_speed_tok_s=31.4,
        readiness_latency_ms=120.5,
    )
    assert rec.tunnel_pids == [1002, 1003]

    stop_res = StopResult(
        session_name="lc-1",
        confirmed=True,
        message="Stopped",
        local_access_closed=True,
        terminated_local_pids=[1001, 1002],
        remote_server_stopped=True,
        orphan_check_performed=True,
        orphaned_pids=[],
        next_action=None,
    )
    assert stop_res.terminated_local_pids == [1001, 1002]
