"""Unit tests for Phase 4 ServeOrchestrator, ActiveGatewaySession, and Phase4ServeOutcome."""

from __future__ import annotations

import contextlib
import json
import platform
import socket
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from localcolab.agent.build_llama import package_llama_build
from localcolab.cache import BuildCacheStore
from localcolab.errors import ApiReadinessError, InvalidInputError, PortUnavailableError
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
    DownloadJobState,
    LlamaServerConfig,
    LlamaServerState,
    LlamaServerStatus,
    ModelDownloadManifest,
    ModelDownloadStatus,
    ReadinessCheckItem,
    ReadinessReport,
    RuntimeEnvironmentInfo,
    ToolCallingCheckResult,
)
from localcolab.serve_orchestrator import (
    ActiveGatewaySession,
    AgentSessionHandle,
    Phase3ServeOutcome,
    Phase4ServeOutcome,
    ServeOrchestrator,
)
from localcolab.state import SessionStore


def _make_record(*, status: SessionStatus = SessionStatus.READY) -> SessionRecord:
    now = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
    return SessionRecord(
        session_id="sess-p4-1",
        colab_session_name="localcolab-p4test",
        colab_endpoint="m-s-p4test",
        model_input="org/model",
        requested_gpu="T4",
        actual_gpu="T4",
        machine_shape="standard",
        local_port=8080,
        auth_mode=AuthMode.OAUTH2,
        status=status,
        created_at=now,
        updated_at=now,
    )


class _FakeTunnel:
    def __init__(
        self,
        *,
        upstream_host: str = "127.0.0.1",
        upstream_port: int = 18081,
        running: bool = True,
        disconnect_reason: str = "SSH tunnel exited unexpectedly with code 255.",
    ) -> None:
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.running = running
        self.disconnect_reason = disconnect_reason
        self.stop_calls = 0

    def is_running(self) -> bool:
        return self.running

    def stop(self, timeout: float = 5.0) -> None:
        _ = timeout
        self.stop_calls += 1
        self.running = False

    def describe_disconnect(self) -> str:
        return self.disconnect_reason


class _FakeGateway:
    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        port_fallback_used: bool = False,
        upstream_available: bool = True,
        disconnect_reason: str | None = None,
        stop_error: Exception | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}/v1"
        self.port_fallback_used = port_fallback_used
        self.is_upstream_available = upstream_available
        self.disconnect_reason = disconnect_reason
        self.stop_error = stop_error
        self.marked_reasons: list[str] = []
        self.stop_calls = 0

    def start(self) -> None:
        return None

    def stop(self) -> None:
        self.stop_calls += 1
        if self.stop_error is not None:
            raise self.stop_error

    def get_metrics(self) -> Any:
        from localcolab.protocol import GatewayMetricsSnapshot

        return GatewayMetricsSnapshot(
            upstream_available=self.is_upstream_available,
            disconnect_reason=self.disconnect_reason,
        )

    def mark_disconnected(self, reason: str) -> None:
        self.marked_reasons.append(reason)
        self.is_upstream_available = False
        self.disconnect_reason = reason


class _FakeHfClient(HfHttpClient):
    def __init__(self, *, size_bytes: int = 1_000_000_000) -> None:
        self._size_bytes = size_bytes

    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        _ = token
        if "/tree/" in url:
            return (
                200,
                [
                    {
                        "type": "file",
                        "path": "model-Q4_K_M.gguf",
                        "size": self._size_bytes,
                        "lfs": {"size": self._size_bytes, "oid": "a" * 64},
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


class _FakeColabAdapter:
    def __init__(self) -> None:
        self.active_sessions: dict[str, ColabSessionInfo] = {}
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
        info = ColabSessionInfo(
            name=session_name,
            endpoint=f"m-s-fake-{self._counter}",
            hardware=(gpu or "T4").upper(),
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

    def build_ssh_proxy_command(self, *args: Any, **kwargs: Any) -> list[str]:
        _ = (args, kwargs)
        return ["colab", "proxy"]

    def stop_session(
        self,
        session_name: str,
        *,
        endpoint: str | None = None,
    ) -> StopResult:
        _ = endpoint
        self.stop_calls.append(session_name)
        self.active_sessions.pop(session_name, None)
        return StopResult(
            session_name=session_name,
            confirmed=True,
            message="Confirmed stopped.",
        )

    def mount_drive(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)


class _FakeDeployer:
    def deploy_and_verify(
        self,
        adapter: Any,
        session_name: str,
    ) -> AgentArtifactManifest:
        _ = (adapter, session_name)
        return AgentArtifactManifest(
            agent_version="0.1.0",
            filename="agent.pyz",
            sha256="c" * 64,
            size_bytes=128,
        )


class _FakeAgentClient:
    def __init__(self, *, build_id: str, remote_port: int, events: list[str]) -> None:
        self._build_id = build_id
        self._remote_port = remote_port
        self._events = events

    def inspect_runtime(self) -> RuntimeEnvironmentInfo:
        self._events.append("inspect_runtime")
        libc_name, libc_ver = platform.libc_ver()
        glibc_version = libc_ver if libc_name.lower() == "glibc" and libc_ver else None
        return RuntimeEnvironmentInfo(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            vram_total_mib=15360,
            vram_free_mib=15000,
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
        _ = (build_id, expected_archive_sha256, expected_binary_sha256)
        from localcolab.protocol import RemoteSmokeTestResult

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
        self._events.append("download_model")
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
        self._events.append("start_server")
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
            tool_calling=ToolCallingCheckResult(attempted=True, supported=True),
        )


@contextlib.contextmanager
def _fake_llama_upstream(*, mode: str = "ok") -> Iterator[int]:
    """Spin up a minimal loopback HTTP server mimicking `llama-server`."""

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
            if mode == "fail_models" and self.path == "/v1/models":
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "boom"})
                return
            if self.path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {"object": "list", "data": [{"id": "org/model", "object": "model"}]},
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            if req.get("stream"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunk = {
                    "id": "chatcmpl-stream",
                    "choices": [{"index": 0, "delta": {"content": "OK"}}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                return

            has_tools = bool(req.get("tools"))
            if mode == "tool_unsupported" and has_tools:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": "tools unsupported"}},
                )
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "id": "chatcmpl-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    "timings": {"predicted_per_second": 42.5},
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


def _seed_compatible_build(cache_store: BuildCacheStore, tmp_path: Path) -> str:
    bin_dir = tmp_path / "seed_build" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / "llama-server"
    binary.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    binary.chmod(0o755)
    import platform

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
        tmp_path / "seed_build" / "build-t4-seed.tar.gz",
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


def _make_dummy_phase4_outcome() -> Phase4ServeOutcome:
    from localcolab.models import ProvisionOutcome
    from localcolab.protocol import (
        GgufFileEntry,
        GgufQuantVariant,
        GpuSelectionPlan,
        HfModelDescriptor,
        KvCacheType,
        ParsedHfInput,
        ServingSelectionResult,
    )

    rec = _make_record()
    info = ColabSessionInfo(
        name="localcolab-p4test",
        endpoint="m-s-p4test",
        hardware="T4",
        shape="standard",
        variant="GPU",
        status="RUNNING",
    )
    variant = GgufQuantVariant(
        quant_name="Q4_K_M",
        group_key="Q4_K_M",
        files=[
            GgufFileEntry(
                path="model-Q4_K_M.gguf",
                size_bytes=1_000_000,
                download_url="https://huggingface.co/org/model/resolve/main/model-Q4_K_M.gguf",
            )
        ],
        total_size_bytes=1_000_000,
        primary_file_path="model-Q4_K_M.gguf",
    )
    descriptor = HfModelDescriptor(
        parsed_input=ParsedHfInput(raw_input="org/model", kind="repo_id", repo_id="org/model"),
        repo_id="org/model",
        revision="main",
        variants=[variant],
    )
    build_res = Any
    from localcolab.build_orchestrator import BuildPreparationResult

    build_res = BuildPreparationResult(
        entry=BuildCacheEntryHelper(),
        reused_cache=True,
        runtime_info=RuntimeEnvironmentInfo(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            vram_total_mib=15360,
            vram_free_mib=15000,
            driver_version="550.54.15",
            cuda_version="12.4",
        ),
        agent_manifest=AgentArtifactManifest(
            agent_version="0.1.0",
            filename="agent.pyz",
            sha256="c" * 64,
            size_bytes=128,
        ),
    )
    p3 = Phase3ServeOutcome(
        provision=ProvisionOutcome(record=rec, colab_info=info),
        descriptor=descriptor,
        gpu_plan=GpuSelectionPlan(
            candidate_order=["T4"],
            preferred_gpu="T4",
            estimated_min_vram_mib=2048,
        ),
        build_result=build_res,
        selection=ServingSelectionResult(
            variant=variant,
            context_length=4096,
            total_ctx_size=16384,
            parallel_slots=4,
            cache_type_k=KvCacheType.F16,
            cache_type_v=KvCacheType.F16,
            estimated_weights_mib=1024,
            estimated_kv_cache_mib=1024,
            estimated_overhead_mib=512,
            estimated_total_vram_mib=2560,
            available_vram_mib=15360,
            model_max_context=8192,
        ),
        download_status=ModelDownloadStatus(download_id="dl-1", state=DownloadJobState.DONE),
        server_status=LlamaServerStatus(state=LlamaServerState.READY, port=8081),
    )
    return Phase4ServeOutcome(
        phase3=p3,
        base_url="http://127.0.0.1:8080/v1",
        local_host="127.0.0.1",
        local_port=8080,
        preferred_port=8080,
        parallel_limit=4,
        readiness=ReadinessReport(
            base_url="http://127.0.0.1:8080/v1",
            ready=True,
            checks=[
                ReadinessCheckItem(name="wrong_api_key_rejected", passed=True),
                ReadinessCheckItem(name="list_models", passed=True),
                ReadinessCheckItem(name="chat_completion", passed=True),
                ReadinessCheckItem(name="tool_calling", passed=True, blocking=False),
                ReadinessCheckItem(name="response_speed", passed=True, blocking=False),
                ReadinessCheckItem(name="streaming", passed=True, blocking=False),
            ],
        ),
    )


def BuildCacheEntryHelper() -> Any:
    from localcolab.protocol import CacheEntryMetadata

    return CacheEntryMetadata(
        build_id="build-t4-seed",
        created_at=datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC),
        archive_sha256="a" * 64,
        archive_size_bytes=1024,
        binary_sha256="b" * 64,
        profile=BuildProfile(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="12.4",
            driver_version="550.54.15",
        ),
    )


def test_phase4_outcome_forbids_api_key_and_extra_fields() -> None:
    outcome = _make_dummy_phase4_outcome()
    dumped = outcome.model_dump()
    assert "api_key" not in dumped
    with pytest.raises(ValidationError):
        Phase4ServeOutcome.model_validate({**dumped, "api_key": "lc_sk_secret"})


def test_active_gateway_session_disconnect_and_idempotent_close(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    store.begin_provisioning(_make_record(status=SessionStatus.READY))
    registry = SecretRegistry()
    secret = "lc_sk_secret_should_never_be_logged_12345"
    registry.register(secret)
    logger = configure_logging(tmp_path / "logs", registry=registry, logger_name="test.p4.active")
    try:
        tunnel = _FakeTunnel(running=True)
        gateway = _FakeGateway(stop_error=RuntimeError("boom on stop"))
        session = ActiveGatewaySession(
            outcome=_make_dummy_phase4_outcome(),
            api_key=secret,
            gateway=gateway,
            inference_tunnel=tunnel,
            store=store,
            logger=logger,
        )

        assert session.check_connection() is True

        tunnel.running = False
        assert session.check_connection() is False
        assert gateway.marked_reasons == [tunnel.disconnect_reason]
        active = store.get_active()
        assert active is not None
        assert active.status == SessionStatus.DISCONNECTED
        assert active.last_error == tunnel.disconnect_reason

        # Second check does not duplicate mark_disconnected or store writes.
        assert session.check_connection() is False
        assert len(gateway.marked_reasons) == 1

        # Close suppresses secondary gateway error and still stops tunnel; second close is no-op.
        with session:
            pass
        session.close()
        assert gateway.stop_calls == 1
        assert tunnel.stop_calls == 1
        assert secret not in (tmp_path / "logs" / "localcolab.log").read_text(encoding="utf-8")
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


def test_active_gateway_session_detects_gateway_upstream_unavailable(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    store.begin_provisioning(_make_record(status=SessionStatus.READY))
    tunnel = _FakeTunnel(running=True)
    gateway = _FakeGateway(upstream_available=False, disconnect_reason="Upstream probe failed")
    session = ActiveGatewaySession(
        outcome=_make_dummy_phase4_outcome(),
        api_key="lc_sk_test_12345",
        gateway=gateway,
        inference_tunnel=tunnel,
        store=store,
    )

    assert session.check_connection() is False
    active = store.get_active()
    assert active is not None
    assert active.status == SessionStatus.DISCONNECTED
    assert active.last_error == "Upstream probe failed"


def test_run_phase4_rejects_non_loopback_host(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeColabAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)
    cache_store = BuildCacheStore(tmp_path / "cache")
    orchestrator = ServeOrchestrator(
        store=store,
        adapter=adapter,
        lifecycle=lifecycle,
        cache_store=cache_store,
        registry=SecretRegistry(),
        hf_client=_FakeHfClient(),
    )

    with pytest.raises(InvalidInputError):
        orchestrator.run_phase4("org/model", local_host="0.0.0.0")
    assert adapter.active_sessions == {}


def test_run_phase4_end_to_end_separates_tunnels_and_registers_key(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeColabAdapter()
    registry = SecretRegistry()
    logger = configure_logging(tmp_path / "logs", registry=registry, logger_name="test.p4.e2e")
    lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)
    cache_store = BuildCacheStore(tmp_path / "cache", logger=logger)
    build_id = _seed_compatible_build(cache_store, tmp_path)

    events: list[str] = []
    tunnels: list[_FakeTunnel] = []

    try:
        with _fake_llama_upstream(mode="ok") as upstream_port:

            def _agent_factory(rec: SessionRecord, info: ColabSessionInfo) -> AgentSessionHandle:
                _ = (rec, info)
                events.append("agent_open")
                return AgentSessionHandle(
                    deployer=_FakeDeployer(),
                    client=_FakeAgentClient(
                        build_id=build_id,
                        remote_port=8081,
                        events=events,
                    ),
                    close=lambda: events.append("agent_close"),
                )

            def _tunnel_factory(
                rec: SessionRecord,
                info: ColabSessionInfo,
                remote_port: int,
            ) -> _FakeTunnel:
                _ = (rec, info)
                assert remote_port == 8081
                events.append("inference_tunnel_open")
                tunnel = _FakeTunnel(upstream_port=upstream_port)
                tunnels.append(tunnel)
                return tunnel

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

            preferred_port = _pick_free_port()
            session = orchestrator.run_phase4("org/model", port=preferred_port)
            try:
                # Control tunnel closed right after llama-server started, before inference tunnel.
                assert events.index("agent_close") < events.index("inference_tunnel_open")
                assert session.api_key.startswith("lc_sk_")
                assert session.api_key in registry.values()
                assert session.outcome.readiness.ready is True
                assert session.outcome.readiness.tool_calling_supported is True
                assert session.outcome.local_port == preferred_port
                assert session.outcome.port_fallback_used is False

                active = store.get_active()
                assert active is not None
                assert active.status == SessionStatus.READY
                assert active.local_port == preferred_port
                assert active.tool_calling_supported is True
                active_json = (tmp_path / "state" / "active_session.json").read_text(
                    encoding="utf-8"
                )
                assert session.api_key not in active_json
                log_text = (tmp_path / "logs" / "localcolab.log").read_text(encoding="utf-8")
                assert session.api_key not in log_text
            finally:
                session.close()
                assert tunnels[0].stop_calls == 1
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()


def test_run_phase4_port_fallback_and_strict_port_failure(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeColabAdapter()
    registry = SecretRegistry()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)
    cache_store = BuildCacheStore(tmp_path / "cache")
    build_id = _seed_compatible_build(cache_store, tmp_path)

    with (
        _fake_llama_upstream(mode="ok") as upstream_port,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker,
    ):
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        occupied_port = int(blocker.getsockname()[1])

        tunnels: list[_FakeTunnel] = []

        def _agent_factory(rec: SessionRecord, info: ColabSessionInfo) -> AgentSessionHandle:
            _ = (rec, info)
            return AgentSessionHandle(
                deployer=_FakeDeployer(),
                client=_FakeAgentClient(build_id=build_id, remote_port=8081, events=[]),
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

        orchestrator = ServeOrchestrator(
            store=store,
            adapter=adapter,
            lifecycle=lifecycle,
            cache_store=cache_store,
            registry=registry,
            staging_dir=tmp_path / "staging",
            hf_client=_FakeHfClient(),
            agent_session_factory=_agent_factory,
            inference_tunnel_factory=_tunnel_factory,
        )

        # Fallback disabled -> raises PortUnavailableError, stops tunnel & Colab runtime.
        with pytest.raises(PortUnavailableError):
            orchestrator.run_phase4(
                "org/model",
                port=occupied_port,
                allow_port_fallback=False,
            )
        assert len(tunnels) == 1
        assert tunnels[0].stop_calls == 1
        assert len(adapter.stop_calls) == 1
        assert store.get_active() is None

        # Fallback enabled -> picks ephemeral port and records it.
        session = orchestrator.run_phase4(
            "org/model",
            port=occupied_port,
            allow_port_fallback=True,
        )
        try:
            assert session.outcome.port_fallback_used is True
            assert session.outcome.preferred_port == occupied_port
            assert session.outcome.local_port != occupied_port
            active = store.get_active()
            assert active is not None
            assert active.local_port == session.outcome.local_port
        finally:
            session.close()


def test_run_phase4_rolls_back_tunnel_gateway_and_colab_on_readiness_failure(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _FakeColabAdapter()
    registry = SecretRegistry()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)
    cache_store = BuildCacheStore(tmp_path / "cache")
    build_id = _seed_compatible_build(cache_store, tmp_path)
    tunnels: list[_FakeTunnel] = []

    with _fake_llama_upstream(mode="fail_models") as upstream_port:

        def _agent_factory(rec: SessionRecord, info: ColabSessionInfo) -> AgentSessionHandle:
            _ = (rec, info)
            return AgentSessionHandle(
                deployer=_FakeDeployer(),
                client=_FakeAgentClient(build_id=build_id, remote_port=8081, events=[]),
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

        orchestrator = ServeOrchestrator(
            store=store,
            adapter=adapter,
            lifecycle=lifecycle,
            cache_store=cache_store,
            registry=registry,
            staging_dir=tmp_path / "staging",
            hf_client=_FakeHfClient(),
            agent_session_factory=_agent_factory,
            inference_tunnel_factory=_tunnel_factory,
        )

        with pytest.raises(ApiReadinessError) as exc_info:
            orchestrator.run_phase4("org/model", port=_pick_free_port())

        assert exc_info.value.runtime_may_be_active is False
        assert len(tunnels) == 1
        assert tunnels[0].stop_calls == 1
        assert len(adapter.stop_calls) == 1
        assert store.get_active() is None
