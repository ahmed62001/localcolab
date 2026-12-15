"""Batch 2 security regression tests for LC-H4 and LC-M12."""

from __future__ import annotations

import json
import platform
import socket
import threading
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab.agent.build_llama import package_llama_build
from localcolab.cache import BuildCacheStore
from localcolab.cli import CliRuntime, app
from localcolab.config import LocalColabConfig
from localcolab.errors import ColabCleanupError
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry, configure_logging
from localcolab.models import (
    ColabSessionInfo,
    ExecResult,
    SessionRecord,
    SessionStatus,
    StopResult,
)
from localcolab.protocol import (
    AgentArtifactManifest,
    BuildProfile,
    DownloadJobState,
    LlamaServerConfig,
    LlamaServerState,
    LlamaServerStatus,
    ModelDownloadManifest,
    ModelDownloadStatus,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
    ToolCallingCheckResult,
)
from localcolab.serve_orchestrator import AgentSessionHandle, ServeOrchestrator
from localcolab.state import SessionStore
from tests.unit.test_cli_phase4 import _make_active_session


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeColabAdapter:
    def __init__(self) -> None:
        self.active_sessions: dict[str, ColabSessionInfo] = {}
        self.stop_calls: list[str] = []

    def detect_and_verify(self) -> str:
        return "0.8.1"

    def check_auth(self, *, timeout: float = 15.0) -> None:
        _ = timeout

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
        info = ColabSessionInfo(
            name=session_name,
            endpoint=f"m-s-{session_name}",
            hardware=f"Tesla {gpu or 'T4'}",
            shape="standard",
            variant="GPU",
            status="RUNNING",
        )
        self.active_sessions[session_name] = info
        return info

    def list_sessions(self) -> list[ColabSessionInfo]:
        return list(self.active_sessions.values())

    def get_status(self, session_name: str) -> ColabSessionInfo | None:
        return self.active_sessions.get(session_name)

    def exec_code(self, *args: Any, **kwargs: Any) -> ExecResult:
        _ = (args, kwargs)
        return ExecResult(returncode=0, stdout="", stderr="")

    def exec_ssh_command(self, *args: Any, **kwargs: Any) -> ExecResult:
        _ = (args, kwargs)
        return ExecResult(returncode=0, stdout="", stderr="")

    def upload_file(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)

    def download_file(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)

    def list_files(self, *args: Any, **kwargs: Any) -> list[str]:
        _ = (args, kwargs)
        return []

    def remove_file(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)

    def mount_drive(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)

    def build_ssh_proxy_command(self, session_name: str, **kwargs: Any) -> list[str]:
        _ = kwargs
        return ["colab", "ssh", "--proxy-mode", "-s", session_name]

    def stop_session(self, session_name: str, *, endpoint: str | None = None) -> StopResult:
        _ = endpoint
        self.stop_calls.append(session_name)
        self.active_sessions.pop(session_name, None)
        return StopResult(
            session_name=session_name,
            confirmed=True,
            message=f"Stopped {session_name}",
            still_active_on_backend=False,
        )


class _FakeHfClient:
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
    def __init__(self, *, build_id: str, remote_port: int) -> None:
        self._build_id = build_id
        self._remote_port = remote_port

    def inspect_runtime(self) -> RuntimeEnvironmentInfo:
        libc_name, libc_ver = platform.libc_ver()
        glibc_version = libc_ver if libc_name.lower() == "glibc" and libc_ver else None
        return RuntimeEnvironmentInfo(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            vram_total_mib=15109,
            vram_free_mib=14800,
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
    ) -> RemoteSmokeTestResult:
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
            total_ctx_size=kwargs["context_length"] * kwargs["parallel_slots"],
            parallel_slots=kwargs["parallel_slots"],
            cache_type_k=kwargs["cache_type_k"],
            cache_type_v=kwargs["cache_type_v"],
            port=self._remote_port,
        )
        return LlamaServerStatus(
            state=LlamaServerState.READY,
            port=self._remote_port,
            active_config=cfg,
            tool_calling=ToolCallingCheckResult(attempted=True, supported=True),
        )


class _FakeTunnel:
    def __init__(self, *, upstream_port: int) -> None:
        self.upstream_host = "127.0.0.1"
        self.upstream_port = upstream_port
        self.pid = 43210
        self.stop_calls = 0

    def is_running(self) -> bool:
        return True

    def stop(self, timeout: float = 5.0) -> None:
        _ = timeout
        self.stop_calls += 1

    def describe_disconnect(self) -> str:
        return "SSH tunnel disconnected."


class _UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        _ = (format, args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send_json(
                HTTPStatus.OK,
                {"object": "list", "data": [{"id": "org/model", "object": "model"}]},
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if req.get("stream"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            chunk = {"id": "chatcmpl-stream", "choices": [{"index": 0, "delta": {"content": "OK"}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "id": "cmpl-1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                "timings": {"predicted_per_second": 42.5},
            },
        )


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
        tmp_path / "seed_build" / "build-t4-sec2.tar.gz",
        build_id="build-t4-sec2",
        profile=profile,
        smoke_test_passed=True,
        created_at=datetime.now(UTC),
    )
    cache_store.store_build(archive_path, meta)
    return meta.build_id


def test_run_phase4_save_telemetry_failure_stops_runtime_or_continues_safely(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeColabAdapter()
    registry = SecretRegistry()
    logger = configure_logging(tmp_path / "logs", registry=registry, logger_name="test.sec.b2.h4")
    lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)
    cache_store = BuildCacheStore(tmp_path / "cache", logger=logger)
    build_id = _seed_build(cache_store, tmp_path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    upstream_port = int(server.server_address[1])

    tunnels: list[_FakeTunnel] = []

    def _agent_factory(rec: SessionRecord, info: ColabSessionInfo) -> AgentSessionHandle:
        _ = (rec, info)
        return AgentSessionHandle(
            deployer=_FakeDeployer(),
            client=_FakeAgentClient(build_id=build_id, remote_port=8081),
            close=lambda: None,
        )

    def _tunnel_factory(
        rec: SessionRecord,
        info: ColabSessionInfo,
        remote_port: int,
    ) -> _FakeTunnel:
        _ = (rec, info, remote_port)
        tunnel = _FakeTunnel(upstream_port=upstream_port)
        tunnels.append(tunnel)
        return tunnel

    try:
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
        )

        # Case 1: save_telemetry raising OSError is non-fatal (warns and returns active session).
        monkeypatch.setattr(
            store,
            "save_telemetry",
            lambda _snapshot: (_ for _ in ()).throw(OSError("disk full")),
        )
        session = orchestrator.run_phase4("org/model", port=_pick_free_port())
        try:
            assert session.outcome.readiness.ready is True
            assert len(adapter.active_sessions) == 1
            log_text = (tmp_path / "logs" / "localcolab.log").read_text(encoding="utf-8")
            assert "Ignoring error saving initial telemetry" in log_text
        finally:
            session.close()
            lifecycle.stop_session()
            assert adapter.active_sessions == {}
            assert store.get_active() is None

        # Case 2: any post-start_session failure in run_phase4 stops local & remote runtime.
        monkeypatch.setattr(
            "localcolab.serve_orchestrator.IdleMonitor",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("post-start boom")),
        )
        stop_calls_before = len(adapter.stop_calls)
        with pytest.raises(RuntimeError, match="post-start boom"):
            orchestrator.run_phase4("org/model", port=_pick_free_port())

        assert len(adapter.stop_calls) == stop_calls_before + 1
        assert adapter.active_sessions == {}
        assert store.get_active() is None
        assert tunnels[-1].stop_calls >= 1
    finally:
        server.shutdown()
        server.server_close()
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


def test_run_gateway_lifecycle_abnormal_exception_stops_remote_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cli_runner = CliRunner()

    # Case 1: wait_for_shutdown raises unhandled exception and stop_session succeeds.
    state_dir_1 = tmp_path / "state1"
    store1 = SessionStore(state_dir_1)
    session1 = _make_active_session()
    record1 = session1.outcome.phase3.provision.record
    store1.begin_provisioning(record1)
    adapter1 = _FakeColabAdapter()
    adapter1.active_sessions[record1.colab_session_name] = (
        session1.outcome.phase3.provision.colab_info
    )
    logger1 = configure_logging(tmp_path / "logs1", logger_name="test.sec.b2.m12.ok")
    lifecycle1 = SessionLifecycle(store=store1, adapter=adapter1, logger=logger1)

    class _FakeOrch1:
        def run_phase4(self, model_input: str, **kwargs: Any) -> Any:
            _ = (model_input, kwargs)
            return session1

    def _boom_wait(_sess: Any, _stop_event: threading.Event) -> None:
        raise RuntimeError("wait_for_shutdown exploded")

    config1 = LocalColabConfig(
        config_dir=tmp_path / "cfg1",
        state_dir=state_dir_1,
        cache_dir=tmp_path / "cache1",
        log_dir=tmp_path / "logs1",
    )
    runtime1 = CliRuntime(
        config=config1,
        registry=SecretRegistry(),
        logger=logger1,
        store=store1,
        adapter=adapter1,  # type: ignore[arg-type]
        lifecycle=lifecycle1,
        serve_orchestrator=_FakeOrch1(),  # type: ignore[arg-type]
        gateway_enabled=True,
        wait_for_shutdown=_boom_wait,
    )
    monkeypatch.setattr("localcolab.cli.build_runtime", lambda **kwargs: runtime1)

    try:
        res1 = cli_runner.invoke(app, ["run", "org/model"])
        assert res1.exit_code != 0
        assert adapter1.stop_calls == [record1.colab_session_name]
        assert adapter1.active_sessions == {}
        assert store1.get_active() is None
        assert session1.gateway.stop_calls == 1
        assert session1.inference_tunnel.stop_calls == 1
        assert "No — no active Colab runtime is expected from this error." in res1.output
    finally:
        for h in list(logger1.handlers):
            logger1.removeHandler(h)
            h.close()

    # Case 2: wait_for_shutdown raises and cleanup fails/unconfirmed -> runtime_may_be_active=True
    # and active_session.json is preserved with CLEANUP_UNKNOWN (not wiped).
    state_dir_2 = tmp_path / "state2"
    store2 = SessionStore(state_dir_2)
    session2 = _make_active_session()
    record2 = session2.outcome.phase3.provision.record
    store2.begin_provisioning(record2)
    adapter2 = _FakeColabAdapter()
    adapter2.active_sessions[record2.colab_session_name] = (
        session2.outcome.phase3.provision.colab_info
    )
    logger2 = configure_logging(tmp_path / "logs2", logger_name="test.sec.b2.m12.fail")

    class _UnconfirmedLifecycle(SessionLifecycle):
        def stop_session(self, **kwargs: Any) -> StopResult:
            _ = kwargs
            unknown = record2.model_copy(
                update={
                    "status": SessionStatus.CLEANUP_UNKNOWN,
                    "last_error": "stop unconfirmed",
                }
            )
            store2.update_active(unknown)
            raise ColabCleanupError(
                summary="Could not confirm runtime stop.",
                suggested_fix=f"Run `colab stop -s {record2.colab_session_name}`.",
            )

    lifecycle2 = _UnconfirmedLifecycle(store=store2, adapter=adapter2, logger=logger2)

    class _FakeOrch2:
        def run_phase4(self, model_input: str, **kwargs: Any) -> Any:
            _ = (model_input, kwargs)
            return session2

    config2 = LocalColabConfig(
        config_dir=tmp_path / "cfg2",
        state_dir=state_dir_2,
        cache_dir=tmp_path / "cache2",
        log_dir=tmp_path / "logs2",
    )
    runtime2 = CliRuntime(
        config=config2,
        registry=SecretRegistry(),
        logger=logger2,
        store=store2,
        adapter=adapter2,  # type: ignore[arg-type]
        lifecycle=lifecycle2,
        serve_orchestrator=_FakeOrch2(),  # type: ignore[arg-type]
        gateway_enabled=True,
        wait_for_shutdown=_boom_wait,
    )
    monkeypatch.setattr("localcolab.cli.build_runtime", lambda **kwargs: runtime2)

    try:
        res2 = cli_runner.invoke(app, ["run", "org/model"])
        assert res2.exit_code != 0
        assert session2.gateway.stop_calls == 1
        assert session2.inference_tunnel.stop_calls == 1
        preserved = store2.get_active()
        assert preserved is not None
        assert preserved.status == SessionStatus.CLEANUP_UNKNOWN
        assert "YES — a Colab runtime may still be active" in res2.output
    finally:
        for h in list(logger2.handlers):
            logger2.removeHandler(h)
            h.close()
