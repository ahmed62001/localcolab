"""Unit tests for the loopback HTTPS Agent transfer/control server and pinned-TLS client."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import ssl
import stat
import threading
from pathlib import Path

import pytest

from localcolab import __version__
from localcolab.agent.main import build_control_handler
from localcolab.agent.main import main as agent_main
from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.errors import (
    AgentMismatchError,
    BuildFailureError,
    CacheCorruptError,
    InvalidInputError,
    SshForwardError,
)
from localcolab.protocol import (
    CONTROL_SECRET_HEADER,
    DEFAULT_BUILD_DEADLINE_SECONDS,
    PROTOCOL_VERSION,
    BuildJobState,
    BuildJobStatus,
    BuildProfile,
    CacheEntryMetadata,
    ControlAction,
    ControlRequest,
    ControlResponse,
    RuntimeEnvironmentInfo,
    generate_control_secret,
)
from localcolab.ssh_forward import AgentHttpsClient


def _sample_runtime_info() -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        vram_total_mib=15360,
        vram_free_mib=14800,
        driver_version="550.54.15",
        cuda_version="12.4",
        compiler_version="g++ 11.4.0",
        cmake_version="3.28.3",
        cpu_count=2,
        ram_total_mib=12985,
        ram_available_mib=11200,
        disk_total_mib=78000,
        disk_free_mib=52000,
    )


def test_generate_ephemeral_loopback_cert_permissions(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    assert cert_path.is_file()
    assert key_path.is_file()
    assert "BEGIN CERTIFICATE" in cert_pem
    assert stat.S_IMODE(cert_path.stat().st_mode) == 0o644
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600


def test_non_loopback_host_rejected_by_server_and_client(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()

    with pytest.raises(InvalidInputError):
        AgentHttpsServer(
            control_secret=secret,
            builds_dir=tmp_path / "builds",
            cert_path=cert_path,
            key_path=key_path,
            host="0.0.0.0",
            port=0,
        )

    with pytest.raises(InvalidInputError):
        AgentHttpsClient(
            port=8443,
            control_secret=secret,
            server_cert_pem=cert_pem,
            host="0.0.0.0",
        )


def test_real_https_server_and_client_health_and_streaming_transfer(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    builds_dir = tmp_path / "builds"
    secret = generate_control_secret()
    runtime_info = _sample_runtime_info()

    def _handler(req: ControlRequest) -> ControlResponse:
        if req.action == ControlAction.INSPECT_RUNTIME:
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data=runtime_info.model_dump(mode="json"),
            )
        if req.action == ControlAction.SHUTDOWN:
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data={"shutting_down": True},
            )
        return ControlResponse(
            request_id=req.request_id,
            ok=False,
            error_category="invalid_input",
            error_message="unsupported",
        )

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=_handler,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
        )

        # 1. Health check
        health = client.health()
        assert health["status"] == "ok"
        assert health["protocol_version"] == PROTOCOL_VERSION
        assert health["agent_version"] == __version__

        # 2. Control round-trip
        observed_runtime = client.inspect_runtime()
        assert observed_runtime == runtime_info

        # 3. Streaming multi-chunk (>200 KiB) upload + download round-trip
        payload = os.urandom(220_000)
        expected_sha = hashlib.sha256(payload).hexdigest()
        src_archive = tmp_path / "upload.tar.gz"
        src_archive.write_bytes(payload)

        build_id = "llama-v1.1.1-sm75-cuda12.4-1579b025"
        client.upload_build(build_id, src_archive, expected_sha256=expected_sha)
        assert (builds_dir / f"{build_id}.tar.gz").is_file()
        assert not (builds_dir / f"{build_id}.tar.gz.tmp").exists()

        dest_archive = tmp_path / "downloaded.tar.gz"
        result_path = client.download_build(build_id, dest_archive, expected_sha256=expected_sha)
        assert result_path == dest_archive
        assert dest_archive.read_bytes() == payload
        assert not (tmp_path / f".{dest_archive.name}.tmp").exists()

        # 4. Shutdown control action
        client.shutdown()


def test_wrong_secret_and_untrusted_tls_cert_rejected(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs_server")
    _, _, other_cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs_other")
    secret = generate_control_secret()

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=tmp_path / "builds",
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
    ) as server:
        # Wrong control secret -> HTTP 401 -> AgentMismatchError
        bad_secret_client = AgentHttpsClient(
            port=server.port,
            control_secret="wrong-secret-value",
            server_cert_pem=cert_pem,
        )
        with pytest.raises(AgentMismatchError):
            bad_secret_client.health()

        # Wrong pinned TLS cert -> SSL verification error -> SshForwardError
        bad_tls_client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=other_cert_pem,
        )
        with pytest.raises(SshForwardError):
            bad_tls_client.health()


def test_tampered_upload_returns_422_and_leaves_no_partial_file(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    builds_dir = tmp_path / "builds"
    secret = generate_control_secret()

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
        )
        src_archive = tmp_path / "tampered.tar.gz"
        src_archive.write_bytes(b"actual archive bytes" * 5000)

        build_id = "tampered-build-1"
        with pytest.raises(CacheCorruptError):
            client.upload_build(build_id, src_archive, expected_sha256="0" * 64)

        assert not (builds_dir / f"{build_id}.tar.gz").exists()
        assert not (builds_dir / f"{build_id}.tar.gz.tmp").exists()


def test_tampered_download_raises_cache_corrupt_and_leaves_no_partial_file(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    builds_dir = tmp_path / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)
    secret = generate_control_secret()

    build_id = "tampered-download-1"
    (builds_dir / f"{build_id}.tar.gz").write_bytes(b"corrupted server bytes" * 4000)

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
        )
        dest_path = tmp_path / "out.tar.gz"
        with pytest.raises(CacheCorruptError):
            client.download_build(build_id, dest_path, expected_sha256="f" * 64)

        assert not dest_path.exists()
        assert not (tmp_path / f".{dest_path.name}.tmp").exists()


def test_control_endpoint_fails_closed_on_unknown_protocol_version(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=tmp_path / "builds",
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
    ) as server:
        ssl_ctx = ssl.create_default_context(cadata=cert_pem)
        conn = http.client.HTTPSConnection("127.0.0.1", server.port, context=ssl_ctx)
        try:
            body = json.dumps(
                {
                    "protocol_version": "99.0",
                    "request_id": "bad-ver",
                    "action": "health",
                }
            ).encode("utf-8")
            conn.request(
                "POST",
                "/v1/control",
                body=body,
                headers={
                    CONTROL_SECRET_HEADER: secret,
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                },
            )
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

        assert resp.status == 400
        assert data["error_category"] == "agent_mismatch"


def test_agent_main_control_handler_and_secret_env_requirement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Missing LOCALCOLAB_CONTROL_SECRET must fail with exit code 2
    monkeypatch.delenv("LOCALCOLAB_CONTROL_SECRET", raising=False)
    rc = agent_main(["--serve-loopback", "--port", "0", "--work-dir", str(tmp_path)])
    assert rc == 2
    assert "LOCALCOLAB_CONTROL_SECRET" in capsys.readouterr().err

    # Control handler handles HEALTH and SHUTDOWN cleanly
    shutdown_event = threading.Event()
    handler = build_control_handler(
        work_dir=tmp_path,
        builds_dir=tmp_path / "builds",
        shutdown_event=shutdown_event,
    )
    health_resp = handler(
        ControlRequest(request_id="r1", action=ControlAction.HEALTH),
    )
    assert health_resp.ok is True
    assert health_resp.data["status"] == "ok"

    assert not shutdown_event.is_set()
    shutdown_resp = handler(
        ControlRequest(request_id="r2", action=ControlAction.SHUTDOWN),
    )
    assert shutdown_resp.ok is True
    assert shutdown_event.is_set()


def test_async_build_polling_long_duration_and_log_streaming(tmp_path: Path) -> None:
    """Simulated >900s build completes via polling and streams live progress + build.log tail."""
    from datetime import UTC, datetime

    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()
    builds_dir = tmp_path / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)
    build_id = "llama-v1.1.1-sm75-cuda13.0-1579b025"

    (builds_dir / f"{build_id}.build.log").write_text(
        "=== cmake configure ===\n"
        "[1/100] Building CUDA object a.cu.o\n"
        "[50/100] Building CUDA object b.cu.o\n"
        "[100/100] Linking CXX executable bin/llama-server\n",
        encoding="utf-8",
    )

    sample_meta = CacheEntryMetadata(
        build_id=build_id,
        created_at=datetime.now(UTC),
        archive_sha256="a" * 64,
        archive_size_bytes=1234,
        binary_sha256="b" * 64,
        profile=BuildProfile(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="13.0",
            driver_version="580.82.07",
            cmake_flags=["-DGGML_CUDA=ON"],
        ),
        smoke_test_passed=True,
    )

    poll_count = 0

    def handler(req: ControlRequest) -> ControlResponse:
        nonlocal poll_count
        if req.action == ControlAction.BUILD_LLAMA:
            status = BuildJobStatus(
                build_id=build_id,
                state=BuildJobState.RUNNING,
                stage="starting",
                progress="Starting build...",
                elapsed_seconds=0.1,
                log_tail=["=== cmake configure ==="],
                log_total_lines=1,
            )
            return ControlResponse(request_id=req.request_id, ok=True, data=status.model_dump())
        if req.action == ControlAction.BUILD_STATUS:
            poll_count += 1
            if poll_count == 1:
                status = BuildJobStatus(
                    build_id=build_id,
                    state=BuildJobState.RUNNING,
                    stage="cmake build llama-server",
                    progress="[50/100] Building CUDA object b.cu.o",
                    elapsed_seconds=600.0,
                    log_tail=[
                        "=== cmake configure ===",
                        "[1/100] Building CUDA object a.cu.o",
                        "[50/100] Building CUDA object b.cu.o",
                    ],
                    log_total_lines=3,
                )
            else:
                status = BuildJobStatus(
                    build_id=build_id,
                    state=BuildJobState.DONE,
                    stage="completed",
                    progress=f"Packaged {build_id}",
                    elapsed_seconds=1200.0,
                    log_tail=[
                        "[50/100] Building CUDA object b.cu.o",
                        "[100/100] Linking CXX executable bin/llama-server",
                    ],
                    log_total_lines=4,
                    metadata=sample_meta,
                )
            return ControlResponse(
                request_id=req.request_id, ok=True, data=status.model_dump(mode="json")
            )
        return ControlResponse(request_id=req.request_id, ok=False, error_message="unexpected")

    progress_events: list[tuple[str, list[str]]] = []
    now = 0.0

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += 600.0  # Simulate 10 minutes per poll -> >900s total build time!

    saved_log = tmp_path / "downloaded_build.log"
    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=handler,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
            timeout=5.0,
        )
        assert DEFAULT_BUILD_DEADLINE_SECONDS == 7200.0
        meta = client.build_llama(
            poll_interval=5.0,
            overall_deadline_seconds=DEFAULT_BUILD_DEADLINE_SECONDS,
            on_progress=lambda st, lines: progress_events.append((st.stage, lines)),
            log_save_path=saved_log,
            clock=fake_clock,
            sleeper=fake_sleep,
        )

    assert meta.build_id == build_id
    assert poll_count == 2
    assert now == 1200.0  # >900s simulated build completed cleanly
    assert [stage for stage, _ in progress_events] == [
        "starting",
        "cmake build llama-server",
        "completed",
    ]
    assert progress_events[1][1] == [
        "[1/100] Building CUDA object a.cu.o",
        "[50/100] Building CUDA object b.cu.o",
    ]
    assert progress_events[2][1] == ["[100/100] Linking CXX executable bin/llama-server"]
    assert "Linking CXX executable bin/llama-server" in saved_log.read_text(encoding="utf-8")


def test_async_build_failure_preserves_log_and_raises_diagnosable_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-build failure cleans partial archive, saves log, and raises BuildFailureError."""
    monkeypatch.setattr(
        "localcolab.agent.runtime_info.inspect_runtime",
        lambda: RuntimeEnvironmentInfo(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            vram_total_mib=15360,
            vram_free_mib=14900,
            driver_version="580.82.07",
            cuda_version="13.0",
        ),
    )

    def fake_failing_build(
        runtime_info: RuntimeEnvironmentInfo,
        work_dir: Path,
        *,
        on_stage: object = None,
    ) -> tuple[Path, CacheEntryMetadata]:
        log_path = work_dir / "build.log"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write("=== cmake build llama-server ===\nfatal error: nvcc crashed\n")
        builds_dir = tmp_path / "builds"
        # Simulate a stale partial archive that MUST be cleaned up on failure
        (builds_dir / "llama-v1.1.1-sm75-cuda13.0-1579b025.tar.gz").write_bytes(b"partial")
        raise BuildFailureError(
            summary="llama.cpp build step failed: cmake build llama-server.",
            cause="fatal error: nvcc crashed",
            build_log_path=str(log_path),
        )

    monkeypatch.setattr("localcolab.agent.build_llama.build_and_package_llama", fake_failing_build)

    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()
    builds_dir = tmp_path / "builds"
    shutdown_event = threading.Event()
    handler = build_control_handler(
        work_dir=tmp_path / "work",
        builds_dir=builds_dir,
        shutdown_event=shutdown_event,
    )

    saved_log = tmp_path / "preserved_failure.log"
    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=handler,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
            timeout=5.0,
        )
        with pytest.raises(BuildFailureError, match="cmake build llama-server") as exc_info:
            client.build_llama(
                poll_interval=0.05,
                overall_deadline_seconds=30.0,
                log_save_path=saved_log,
            )

    assert exc_info.value.build_log_path == str(saved_log)
    assert "nvcc crashed" in saved_log.read_text(encoding="utf-8")
    assert not (builds_dir / "llama-v1.1.1-sm75-cuda13.0-1579b025.tar.gz").exists()


def test_async_build_deadline_and_lost_agent_fail_cleanly(tmp_path: Path) -> None:
    """Overall build deadline and lost Agent (consecutive poll errors) raise BuildFailureError."""
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()
    build_id = "llama-v1.1.1-sm75-cuda13.0-1579b025"

    def always_running_handler(req: ControlRequest) -> ControlResponse:
        status = BuildJobStatus(
            build_id=build_id,
            state=BuildJobState.RUNNING,
            stage="cmake build llama-server",
            progress="[10/100] Compiling...",
            elapsed_seconds=50.0,
        )
        return ControlResponse(request_id=req.request_id, ok=True, data=status.model_dump())

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=tmp_path / "builds",
        cert_path=cert_path,
        key_path=key_path,
        control_handler=always_running_handler,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
            timeout=5.0,
        )

        # 1. Overall deadline exceeded
        t = 0.0

        def clock() -> float:
            return t

        def sleep_past_deadline(_: float) -> None:
            nonlocal t
            t += 2000.0

        with pytest.raises(BuildFailureError, match="overall deadline"):
            client.build_llama(
                poll_interval=5.0,
                overall_deadline_seconds=1000.0,
                clock=clock,
                sleeper=sleep_past_deadline,
            )

        # 2. Lost Agent mid-poll (server stops after BUILD_LLAMA starts)
        initial = client.start_build_llama()
        assert isinstance(initial, BuildJobStatus)

    # Server is now closed -> polling should fail diagnosably after max_consecutive_poll_errors
    with pytest.raises(BuildFailureError, match="Lost communication"):
        # Monkeypatch start_build_llama for this closed-server check
        client.start_build_llama = lambda **_: BuildJobStatus(  # type: ignore[method-assign]
            build_id=build_id,
            state=BuildJobState.RUNNING,
            stage="cmake build llama-server",
        )
        client.build_llama(
            poll_interval=0.0,
            overall_deadline_seconds=60.0,
            max_consecutive_poll_errors=2,
            sleeper=lambda _: None,
        )
