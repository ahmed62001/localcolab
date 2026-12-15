"""Unit tests for Phase 5 immediate stop, remote log persistence, and quick restart."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import platform
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from localcolab.agent.build_llama import package_llama_build
from localcolab.cache import BuildCacheStore
from localcolab.errors import ColabCleanupError, InvalidStateError
from localcolab.huggingface import HfHttpClient
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry, configure_logging
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ExecResult,
    SessionRecord,
    SessionStatus,
    StopResult,
)
from localcolab.protocol import (
    AgentArtifactManifest,
    BuildProfile,
    BuildTransferMode,
    BuildTransferPath,
    DownloadJobState,
    LlamaServerConfig,
    LlamaServerState,
    LlamaServerStatus,
    ModelDownloadManifest,
    ModelDownloadStatus,
    RemoteLogEntry,
    RuntimeEnvironmentInfo,
    ToolCallingCheckResult,
)
from localcolab.serve_orchestrator import AgentSessionHandle, ServeOrchestrator
from localcolab.state import SessionStore


def _assert_module_security_invariants(file_path: Path) -> None:
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert "subprocess" not in imported
    lowered = source.lower()
    for forbidden in (
        ".".join(["0", "0", "0", "0"]),
        "pkill",
        "ngrok",
        "cloudflared",
        "password",
        "cookie",
        "getpass",
    ):
        assert forbidden not in lowered


def test_lifecycle_and_orchestrator_security_invariants() -> None:
    src_dir = Path(__file__).resolve().parents[2] / "src" / "localcolab"
    _assert_module_security_invariants(src_dir / "lifecycle.py")
    _assert_module_security_invariants(src_dir / "serve_orchestrator.py")


class _FakeAdapter:
    def __init__(self) -> None:
        self.active: dict[str, ColabSessionInfo] = {}
        self.provision_gpus: list[str] = ["T4", "T4"]
        self.stop_results: list[StopResult] = []
        self.stop_calls: list[str] = []
        self._counter = 0

    def detect_and_verify(self) -> str:
        return "0.8.1"

    def check_auth(self, *, timeout: float = 15.0) -> None:
        _ = timeout

    def check_version(self) -> str:
        return "0.8.1"

    def get_auth_guidance(self) -> str:
        return "colab auth"

    def normalize_gpu(self, gpu: str) -> str:
        return gpu.strip().upper()

    def provision(
        self,
        session_name: str,
        gpu: str | None = None,
        *,
        high_mem: bool = False,
        timeout: float = 180.0,
    ) -> ColabSessionInfo:
        _ = (high_mem, timeout)
        self._counter += 1
        hw = self.provision_gpus.pop(0) if self.provision_gpus else (gpu or "T4")
        info = ColabSessionInfo(
            name=session_name,
            endpoint=f"m-s-{self._counter}",
            hardware=hw,
            shape="standard",
            variant="GPU",
            status="RUNNING",
        )
        self.active[session_name] = info
        return info

    def list_sessions(self) -> list[ColabSessionInfo]:
        return list(self.active.values())

    def get_status(self, session_name: str) -> ColabSessionInfo | None:
        return self.active.get(session_name)

    def exec_code(self, *args: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(returncode=0, stdout="", stderr="")

    def exec_ssh_command(self, *args: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(returncode=0, stdout="", stderr="")

    def upload_file(self, *args: Any, **kwargs: Any) -> None:
        return None

    def download_file(self, *args: Any, **kwargs: Any) -> None:
        return None

    def list_files(self, *args: Any, **kwargs: Any) -> list[str]:
        return []

    def remove_file(self, *args: Any, **kwargs: Any) -> None:
        return None

    def build_ssh_proxy_command(self, *args: Any, **kwargs: Any) -> list[str]:
        return ["colab", "proxy"]

    def stop_session(
        self,
        session_name: str,
        *,
        endpoint: str | None = None,
    ) -> StopResult:
        _ = endpoint
        self.stop_calls.append(session_name)
        if self.stop_results:
            res = self.stop_results.pop(0)
            if res.confirmed:
                self.active.pop(session_name, None)
            return res.model_copy(update={"session_name": session_name})
        self.active.pop(session_name, None)
        return StopResult(
            session_name=session_name,
            confirmed=True,
            message="Stopped.",
        )

    def mount_drive(self, *args: Any, **kwargs: Any) -> None:
        return None


def test_stop_session_closes_local_terminates_tracked_pids_and_clears_telemetry(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    # Spawn two harmless real subprocesses to verify exact-PID termination & orphan check.
    proc_local = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    proc_tunnel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        now = datetime.now(UTC)
        rec = SessionRecord(
            session_id="sess-stop-1",
            colab_session_name="localcolab-stop1",
            colab_endpoint="m-s-stop1",
            model_input="org/model",
            auth_mode=AuthMode.OAUTH2,
            status=SessionStatus.READY,
            created_at=now,
            updated_at=now,
            local_process_pid=proc_local.pid,
            tunnel_pids=[proc_tunnel.pid],
        )
        store.begin_provisioning(rec)
        from localcolab.protocol import RuntimeTelemetrySnapshot

        store.save_telemetry(RuntimeTelemetrySnapshot(session_id="sess-stop-1", captured_at=now))
        assert store.telemetry_file.exists()

        events: list[str] = []

        def _close_local() -> None:
            events.append("close_local")

        def _stop_remote() -> bool:
            events.append("stop_remote")
            return True

        res = lifecycle.stop_session(
            close_local_callback=_close_local,
            stop_remote_server_callback=_stop_remote,
        )
        proc_local.wait(timeout=3.0)
        proc_tunnel.wait(timeout=3.0)

        assert events == ["close_local", "stop_remote"]
        assert res.confirmed is True
        assert res.local_access_closed is True
        assert res.remote_server_stopped is True
        assert res.orphan_check_performed is True
        assert res.orphaned_pids == []
        assert set(res.terminated_local_pids) == {proc_local.pid, proc_tunnel.pid}
        assert store.get_active() is None
        assert not store.telemetry_file.exists()
    finally:
        for proc in (proc_local, proc_tunnel):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)


def test_stop_session_never_kills_self_pid_and_tolerates_remote_callback_error(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    now = datetime.now(UTC)
    rec = SessionRecord(
        session_id="sess-stop-self",
        colab_session_name="localcolab-self",
        colab_endpoint="m-s-self",
        model_input="org/model",
        auth_mode=AuthMode.OAUTH2,
        status=SessionStatus.READY,
        created_at=now,
        updated_at=now,
        local_process_pid=os.getpid(),
        tunnel_pids=[],
    )
    store.begin_provisioning(rec)

    def _failing_remote() -> bool:
        raise RuntimeError("control tunnel closed")

    res = lifecycle.stop_session(stop_remote_server_callback=_failing_remote)
    assert res.confirmed is True
    assert res.remote_server_stopped is False
    assert os.getpid() not in res.terminated_local_pids
    assert res.orphaned_pids == []
    assert adapter.stop_calls == ["localcolab-self"]


def test_stop_session_unconfirmed_marks_cleanup_unknown_with_next_action(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeAdapter()
    adapter.stop_results.append(
        StopResult(
            session_name="localcolab-unconf",
            confirmed=False,
            message="Still running on Colab backend.",
            still_active_on_backend=True,
        )
    )
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    now = datetime.now(UTC)
    store.begin_provisioning(
        SessionRecord(
            session_id="sess-unconf",
            colab_session_name="localcolab-unconf",
            colab_endpoint="m-s-unconf",
            model_input="org/model",
            auth_mode=AuthMode.OAUTH2,
            status=SessionStatus.READY,
            created_at=now,
            updated_at=now,
        )
    )

    with pytest.raises(ColabCleanupError) as exc_info:
        lifecycle.stop_session()

    active = store.get_active()
    assert active is not None
    assert active.status == SessionStatus.CLEANUP_UNKNOWN
    assert "colab stop -s localcolab-unconf" in exc_info.value.suggested_fix
    assert "colab sessions" in exc_info.value.suggested_fix


class _FakeHfClient(HfHttpClient):
    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        _ = token
        if "/tree/" in url:
            return (
                200,
                [
                    {
                        "type": "file",
                        "path": "model-Q4_K_M.gguf",
                        "size": 1_000_000_000,
                        "lfs": {"size": 1_000_000_000, "oid": "a" * 64},
                    },
                    {"type": "file", "path": "config.json", "size": 128},
                ],
                {},
            )
        if url.endswith("/resolve/main/config.json"):
            return (
                200,
                {
                    "architectures": ["LlamaForCausalLM"],
                    "max_position_embeddings": 8192,
                    "num_hidden_layers": 24,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "hidden_size": 2048,
                },
                {},
            )
        return (
            200,
            {"id": "org/model", "sha": "b" * 40, "private": False, "gated": False},
            {},
        )


class _FakeTunnel:
    def __init__(self, *, upstream_port: int, pid: int = 55551) -> None:
        self.upstream_host = "127.0.0.1"
        self.upstream_port = upstream_port
        self.pid = pid
        self.running = True
        self.stop_calls = 0

    def is_running(self) -> bool:
        return self.running

    def stop(self, timeout: float = 5.0) -> None:
        _ = timeout
        self.stop_calls += 1
        self.running = False

    def describe_disconnect(self) -> str:
        return "Disconnected"


class _FakeDeployer:
    def deploy_and_verify(self, adapter: Any, session_name: str) -> AgentArtifactManifest:
        _ = (adapter, session_name)
        return AgentArtifactManifest(
            agent_version="0.1.0",
            filename="agent.pyz",
            sha256="c" * 64,
            size_bytes=128,
        )


class _FakeAgentClient:
    def __init__(self, *, vram_mib: int = 15360, remote_port: int = 8081) -> None:
        self._vram_mib = vram_mib
        self._remote_port = remote_port

    def inspect_runtime(self) -> RuntimeEnvironmentInfo:
        libc_name, libc_ver = platform.libc_ver()
        glibc_version = libc_ver if libc_name.lower() == "glibc" and libc_ver else None
        return RuntimeEnvironmentInfo(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            vram_total_mib=self._vram_mib,
            vram_free_mib=self._vram_mib - 500,
            driver_version="550.54.15",
            cuda_version="12.4",
            glibc_version=glibc_version,
            cpu_count=2,
            ram_total_mib=13000,
            ram_available_mib=12000,
            disk_total_mib=100000,
            disk_free_mib=80000,
        )

    def verify_cached_build(
        self,
        build_id: str,
        *,
        expected_archive_sha256: str,
        expected_binary_sha256: str,
    ) -> Any:
        from localcolab.protocol import RemoteSmokeTestResult

        _ = (build_id, expected_archive_sha256)
        return RemoteSmokeTestResult(passed=True, binary_sha256=expected_binary_sha256)

    def upload_build(self, build_id: str, archive_path: Path, *, expected_sha256: str) -> None:
        _ = (build_id, archive_path, expected_sha256)

    def download_model(
        self,
        manifest: ModelDownloadManifest,
        *,
        hf_token: str | None = None,
        on_progress: Any = None,
    ) -> ModelDownloadStatus:
        _ = (hf_token, on_progress)
        return ModelDownloadStatus(
            download_id=manifest.download_id,
            state=DownloadJobState.DONE,
            completed_files=1,
            total_files=1,
            downloaded_bytes=manifest.total_size_bytes,
            total_bytes=manifest.total_size_bytes,
            model_dir="/content/models/test",
            primary_model_path="/content/models/test/model-Q4_K_M.gguf",
        )

    def start_server(self, **kwargs: Any) -> LlamaServerStatus:
        cfg = LlamaServerConfig(
            binary_path="/content/llama-server",
            model_path=kwargs["model_path"],
            alias=kwargs["alias"],
            context_length=kwargs["context_length"],
            total_ctx_size=kwargs["total_ctx_size"],
            parallel_slots=kwargs["parallel_slots"],
            cache_type_k=kwargs["cache_type_k"],
            cache_type_v=kwargs["cache_type_v"],
            port=self._remote_port,
        )
        return LlamaServerStatus(
            state=LlamaServerState.READY,
            pid=4321,
            host="127.0.0.1",
            port=self._remote_port,
            active_config=cfg,
            recent_logs=[
                "llama-server ready with token hf_secretShouldBeRedacted12345",
            ],
            tool_calling=ToolCallingCheckResult(attempted=True, supported=True),
        )

    def get_logs(self) -> list[RemoteLogEntry]:
        return [
            RemoteLogEntry(
                timestamp="2026-12-13T12:00:00Z",
                source="agent",
                message="Agent started with X-LocalColab-Control-Secret: secret_ctrl_xyz",
            )
        ]


@contextlib.contextmanager
def _fake_llama_upstream() -> Iterator[int]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {"object": "list", "data": [{"id": "org/model", "object": "model"}]},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if req.get("stream"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunk = {"choices": [{"index": 0, "delta": {"content": "OK"}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": "chatcmpl-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    "timings": {"predicted_per_second": 38.5},
                },
            )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(httpd.server_address[1])
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)


def _seed_build(cache_store: BuildCacheStore, tmp_path: Path) -> str:
    bin_dir = tmp_path / "seed_build" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / "llama-server"
    binary.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    binary.chmod(0o755)
    libc_name, libc_ver = platform.libc_ver()
    glibc_version = libc_ver if libc_name.lower() == "glibc" and libc_ver else None
    profile = BuildProfile(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        cuda_version="12.4",
        driver_version="550.54.15",
        glibc_version=glibc_version,
    )
    archive_path, meta = package_llama_build(
        bin_dir,
        tmp_path / "seed_build" / "build-t4.tar.gz",
        build_id="build-t4-seed",
        profile=profile,
        smoke_test_passed=True,
        created_at=datetime.now(UTC),
    )
    cache_store.store_build(archive_path, meta)
    return meta.build_id


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_phase4_persists_telemetry_remote_logs_and_restart_diff(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeAdapter()
    adapter.provision_gpus = ["T4", "L4"]
    registry = SecretRegistry()
    logger = configure_logging(tmp_path / "logs", registry=registry, logger_name="test.p5.restart")
    lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)
    cache_store = BuildCacheStore(tmp_path / "cache", logger=logger)
    build_id = _seed_build(cache_store, tmp_path)
    remote_log_file = tmp_path / "logs" / "remote.log"

    try:
        with _fake_llama_upstream() as upstream_port:
            client_vram = [15360, 24576]

            def _agent_factory(rec: SessionRecord, info: ColabSessionInfo) -> AgentSessionHandle:
                _ = (rec, info)
                vram = client_vram.pop(0) if client_vram else 15360
                return AgentSessionHandle(
                    deployer=_FakeDeployer(),
                    client=_FakeAgentClient(vram_mib=vram),
                )

            def _tunnel_factory(
                rec: SessionRecord,
                info: ColabSessionInfo,
                remote_port: int,
            ) -> _FakeTunnel:
                _ = (rec, info, remote_port)
                return _FakeTunnel(upstream_port=upstream_port, pid=999991)

            orchestrator = ServeOrchestrator(
                store=store,
                adapter=adapter,
                lifecycle=lifecycle,
                cache_store=cache_store,
                registry=registry,
                logger=logger,
                staging_dir=tmp_path / "staging",
                hf_client=_FakeHfClient(),
                agent_session_factory=_agent_factory,
                inference_tunnel_factory=_tunnel_factory,
                remote_log_file=remote_log_file,
            )

            # Restart with no active/last session fails cleanly
            with pytest.raises(InvalidStateError):
                orchestrator.restart_phase4()

            port = _pick_free_port()
            session1 = orchestrator.run_phase4(
                "org/model",
                port=port,
                transfer_mode=BuildTransferMode.SSH_UPLOAD,
            )
            try:
                rec1 = store.get_active()
                assert rec1 is not None
                assert rec1.build_id == build_id
                assert rec1.build_transfer_path == BuildTransferPath.SSH_LOOPBACK_UPLOAD.value
                assert rec1.build_transfer_mode == BuildTransferMode.SSH_UPLOAD.value
                assert rec1.vram_total_mib == 15360
                assert rec1.local_process_pid == os.getpid()
                assert rec1.tunnel_pids == [999991]
                assert rec1.readiness_speed_tok_s == 38.5
                assert rec1.readiness_latency_ms is not None

                telemetry = store.load_telemetry()
                assert telemetry is not None
                assert telemetry.session_id == rec1.session_id
                assert telemetry.generation_tokens_per_sec is not None
                assert telemetry.generation_tokens_per_sec > 0
                assert (store.telemetry_file.stat().st_mode & 0o777) == 0o600

                assert remote_log_file.exists()
                assert (remote_log_file.stat().st_mode & 0o777) == 0o600
                remote_text = remote_log_file.read_text(encoding="utf-8")
                assert "[llama-server]" in remote_text
                assert "[agent]" in remote_text
                assert "hf_secretShouldBeRedacted12345" not in remote_text
                assert "secret_ctrl_xyz" not in remote_text

                # Simulate disconnect before restart
                session1.gateway.mark_disconnected("tunnel dropped")
                session1.check_connection()
                disconnected_rec = store.get_active()
                assert disconnected_rec is not None
                assert disconnected_rec.status == SessionStatus.DISCONNECTED

                session2, diff = orchestrator.restart_phase4(active_session=session1)
                try:
                    assert session2.api_key != session1.api_key
                    assert session2.api_key.startswith("lc_sk_")
                    assert diff.previous_session_id == rec1.session_id
                    assert diff.was_disconnected is True
                    assert diff.gpu_changed is True
                    assert diff.previous_gpu == "T4"
                    assert diff.new_gpu == "L4"
                    assert diff.build_reused_cache is True
                    assert any("disconnected" in n.lower() for n in diff.notes)
                    assert any("T4" in n and "L4" in n for n in diff.notes)
                finally:
                    session2.close()
            finally:
                session1.close()
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
