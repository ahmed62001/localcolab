"""Unit tests for Phase 4 CLI gateway summary, signal handling, and shutdown loop."""

from __future__ import annotations

import logging
import os
import signal
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab.build_orchestrator import BuildPreparationResult
from localcolab.cli import CliRuntime, _default_wait_for_shutdown, app, build_runtime
from localcolab.config import LocalColabConfig
from localcolab.errors import ColabCleanupError, ErrorCategory
from localcolab.logging import SecretRegistry, configure_logging
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
    StopResult,
)
from localcolab.protocol import (
    AgentArtifactManifest,
    BuildProfile,
    CacheEntryMetadata,
    DownloadJobState,
    GatewayMetricsSnapshot,
    GgufFileEntry,
    GgufQuantVariant,
    GpuSelectionPlan,
    HfModelDescriptor,
    KvCacheType,
    LlamaServerConfig,
    LlamaServerState,
    LlamaServerStatus,
    ModelDownloadStatus,
    ParsedHfInput,
    ReadinessCheckItem,
    ReadinessReport,
    RuntimeEnvironmentInfo,
    ServingSelectionResult,
    ToolCallingCheckResult,
)
from localcolab.serve_orchestrator import (
    ActiveGatewaySession,
    Phase3ServeOutcome,
    Phase4ServeOutcome,
)

runner = CliRunner()


class _FakeGateway:
    def __init__(self, *, disconnect_reason: str | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = 8080
        self.base_url = "http://127.0.0.1:8080/v1"
        self.port_fallback_used = False
        self.is_upstream_available = disconnect_reason is None
        self._disconnect_reason = disconnect_reason
        self.stop_calls = 0

    def start(self) -> None:
        return None

    def stop(self) -> None:
        self.stop_calls += 1

    def get_metrics(self) -> GatewayMetricsSnapshot:
        return GatewayMetricsSnapshot(
            upstream_available=self.is_upstream_available,
            disconnect_reason=self._disconnect_reason,
        )

    def mark_disconnected(self, reason: str) -> None:
        self.is_upstream_available = False
        self._disconnect_reason = reason


class _FakeTunnel:
    def __init__(self, *, running: bool = True, reason: str = "SSH tunnel exited (255).") -> None:
        self.upstream_host = "127.0.0.1"
        self.upstream_port = 18081
        self._running = running
        self._reason = reason
        self.stop_calls = 0

    def is_running(self) -> bool:
        return self._running

    def stop(self, timeout: float = 5.0) -> None:
        _ = timeout
        self.stop_calls += 1
        self._running = False

    def describe_disconnect(self) -> str:
        return self._reason


class _FakeStore:
    def __init__(self, active: SessionRecord | None = None) -> None:
        self._active = active

    def get_active(self) -> SessionRecord | None:
        return self._active

    def get_last(self) -> SessionRecord | None:
        return self._active

    def update_active(self, record: SessionRecord) -> SessionRecord:
        self._active = record
        return record


class _FakeLifecycle:
    def __init__(self, store: _FakeStore, *, stop_error: Exception | None = None) -> None:
        self._store = store
        self.stop_error = stop_error
        self.stop_calls = 0

    def stop_session(self) -> StopResult:
        self.stop_calls += 1
        if self.stop_error is not None:
            raise self.stop_error
        active = self._store.get_active()
        name = active.colab_session_name if active is not None else "localcolab-none"
        self._store._active = None
        return StopResult(session_name=name, confirmed=True, message="Stopped cleanly.")


def _make_active_session(
    *,
    store: _FakeStore | None = None,
    logger: logging.Logger | None = None,
    port_fallback_used: bool = False,
    tool_calling_supported: bool = True,
    tokens_per_second: float | None = 38.4,
    tokens_per_second_label: str = "measured",
    warnings: list[str] | None = None,
    notes: list[str] | None = None,
    api_key: str = "lc_sk_test_phase4_secret_key_123456",
) -> ActiveGatewaySession:
    now = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
    local_port = 41234 if port_fallback_used else 8080
    rec = SessionRecord(
        session_id="sess-p4-cli",
        colab_session_name="localcolab-clip4",
        colab_endpoint="m-s-clip4",
        model_input="org/model",
        requested_gpu="T4",
        actual_gpu="L4",
        machine_shape="highmem",
        local_port=local_port,
        auth_mode=AuthMode.OAUTH2,
        status=SessionStatus.READY,
        created_at=now,
        updated_at=now,
    )
    info = ColabSessionInfo(
        name="localcolab-clip4",
        endpoint="m-s-clip4",
        hardware="L4",
        shape="highmem",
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
    build_res = BuildPreparationResult(
        entry=CacheEntryMetadata(
            build_id="build-l4-001",
            created_at=now,
            archive_sha256="a" * 64,
            archive_size_bytes=1024,
            binary_sha256="b" * 64,
            profile=BuildProfile(
                gpu_name="NVIDIA L4",
                gpu_compute_capability="8.9",
                cuda_arch="89",
                cuda_version="12.4",
                driver_version="550.54.15",
            ),
        ),
        reused_cache=True,
        agent_manifest=AgentArtifactManifest(
            agent_version="0.1.0",
            filename="agent.pyz",
            sha256="c" * 64,
            size_bytes=128,
        ),
        runtime_info=RuntimeEnvironmentInfo(
            gpu_name="NVIDIA L4",
            gpu_compute_capability="8.9",
            cuda_arch="89",
            vram_total_mib=23034,
            vram_free_mib=22500,
            driver_version="550.54.15",
            cuda_version="12.4",
        ),
    )
    p3 = Phase3ServeOutcome(
        provision=ProvisionOutcome(record=rec, colab_info=info),
        descriptor=HfModelDescriptor(
            parsed_input=ParsedHfInput(raw_input="org/model", kind="repo_id", repo_id="org/model"),
            repo_id="org/model",
            revision="main",
            variants=[variant],
        ),
        gpu_plan=GpuSelectionPlan(
            candidate_order=["T4", "L4"],
            preferred_gpu="T4",
            estimated_min_vram_mib=2048,
        ),
        build_result=build_res,
        selection=ServingSelectionResult(
            variant=variant,
            context_length=8192,
            total_ctx_size=32768,
            parallel_slots=4,
            cache_type_k=KvCacheType.Q8_0,
            cache_type_v=KvCacheType.Q8_0,
            estimated_weights_mib=1024,
            estimated_kv_cache_mib=1024,
            estimated_overhead_mib=512,
            estimated_total_vram_mib=2560,
            available_vram_mib=23034,
            model_max_context=16384,
        ),
        download_status=ModelDownloadStatus(download_id="dl-1", state=DownloadJobState.DONE),
        server_status=LlamaServerStatus(
            state=LlamaServerState.READY,
            port=8081,
            active_config=LlamaServerConfig(
                binary_path="/content/llama-server",
                model_path="/content/model.gguf",
                alias="org/model",
                context_length=8192,
                total_ctx_size=32768,
                parallel_slots=4,
                cache_type_k=KvCacheType.Q8_0,
                cache_type_v=KvCacheType.Q8_0,
            ),
            tool_calling=ToolCallingCheckResult(attempted=True, supported=tool_calling_supported),
        ),
    )
    base_url = f"http://127.0.0.1:{local_port}/v1"
    checks = [
        ReadinessCheckItem(name="wrong_api_key_rejected", passed=True, detail="HTTP 401"),
        ReadinessCheckItem(name="list_models", passed=True, detail="Listed 1 model"),
        ReadinessCheckItem(name="chat_completion", passed=True, detail="OK in 12.0ms"),
        ReadinessCheckItem(
            name="tool_calling",
            passed=tool_calling_supported,
            blocking=False,
            detail="OK" if tool_calling_supported else "Unsupported",
        ),
        ReadinessCheckItem(
            name="response_speed",
            passed=tokens_per_second is not None,
            blocking=False,
            detail="38.4 tok/s",
        ),
        ReadinessCheckItem(name="streaming", passed=True, blocking=False, detail="SSE verified"),
    ]
    outcome = Phase4ServeOutcome(
        phase3=p3,
        base_url=base_url,
        local_host="127.0.0.1",
        local_port=local_port,
        preferred_port=8080,
        port_fallback_used=port_fallback_used,
        parallel_limit=4,
        max_queue_size=16,
        admission_rate_per_sec=4.0,
        readiness=ReadinessReport(
            base_url=base_url,
            ready=True,
            checks=checks,
            models_listed=["org/model"],
            chat_latency_ms=12.3,
            tokens_per_second=tokens_per_second,
            tokens_per_second_label=tokens_per_second_label,
            tool_calling_supported=tool_calling_supported,
            streaming_verified=True,
            warnings=warnings or [],
        ),
        notes=notes or [],
    )
    return ActiveGatewaySession(
        outcome=outcome,
        api_key=api_key,
        gateway=_FakeGateway(),
        inference_tunnel=_FakeTunnel(),
        store=store,
        logger=logger,
    )


class _FakeOrchestrator:
    def __init__(
        self,
        session: ActiveGatewaySession | None = None,
        *,
        run_fn: Any = None,
    ) -> None:
        self._session = session
        self._run_fn = run_fn
        self.phase4_calls: list[dict[str, Any]] = []

    def run_phase4(self, model_input: str, **kwargs: Any) -> ActiveGatewaySession:
        self.phase4_calls.append({"model_input": model_input, **kwargs})
        if self._run_fn is not None:
            return self._run_fn()
        assert self._session is not None
        return self._session


def _install_phase4_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    orchestrator: _FakeOrchestrator,
    store: _FakeStore,
    lifecycle: _FakeLifecycle,
    wait_for_shutdown: Any = None,
    logger_name: str = "test.cli.p4",
) -> CliRuntime:
    config = LocalColabConfig(
        config_dir=tmp_path / "config",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
    )
    registry = SecretRegistry()
    logger = configure_logging(config.log_dir, registry=registry, logger_name=logger_name)
    runtime = CliRuntime(
        config=config,
        registry=registry,
        logger=logger,
        store=store,  # type: ignore[arg-type]
        adapter=object(),  # type: ignore[arg-type]
        lifecycle=lifecycle,  # type: ignore[arg-type]
        serve_orchestrator=orchestrator,  # type: ignore[arg-type]
        gateway_enabled=True,
        wait_for_shutdown=wait_for_shutdown,
    )

    def _fake_build_runtime(
        auth_mode: AuthMode = AuthMode.OAUTH2,
        colab_config: Path | None = None,
        verbose: bool = False,
    ) -> CliRuntime:
        runtime.config = config.model_copy(
            update={"auth_mode": auth_mode, "colab_config_path": colab_config}
        )
        runtime.verbose = verbose
        return runtime

    monkeypatch.setattr("localcolab.cli.build_runtime", _fake_build_runtime)
    return runtime


def test_build_runtime_enables_gateway_and_cli_runtime_defaults_false(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCALCOLAB_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(tmp_path / "logs"))

    live_runtime = build_runtime()
    try:
        assert live_runtime.gateway_enabled is True
        assert live_runtime.wait_for_shutdown is None
    finally:
        for h in list(live_runtime.logger.handlers):
            live_runtime.logger.removeHandler(h)
            h.close()

    direct_runtime = CliRuntime(
        config=LocalColabConfig(
            config_dir=tmp_path / "cfg",
            state_dir=tmp_path / "state",
            cache_dir=tmp_path / "cache",
            log_dir=tmp_path / "logs",
        ),
        registry=SecretRegistry(),
        logger=logging.getLogger("test.direct"),
        store=_FakeStore(),  # type: ignore[arg-type]
        adapter=object(),  # type: ignore[arg-type]
        lifecycle=object(),  # type: ignore[arg-type]
    )
    assert direct_runtime.gateway_enabled is False
    assert direct_runtime.wait_for_shutdown is None


def test_run_phase4_summary_output_and_no_stop_when_wait_returns_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = _FakeStore()
    session = _make_active_session(
        store=store,
        port_fallback_used=True,
        tool_calling_supported=False,
        tokens_per_second=None,
        tokens_per_second_label="unavailable",
        warnings=["Tool calling unsupported; basic chat active."],
        notes=["OOM recovery #1 (reduce_parallel): 4 -> 2"],
    )
    store._active = session.outcome.phase3.provision.record
    lifecycle = _FakeLifecycle(store)
    orchestrator = _FakeOrchestrator(session)

    runtime = _install_phase4_runtime(
        monkeypatch,
        tmp_path,
        orchestrator=orchestrator,
        store=store,
        lifecycle=lifecycle,
        wait_for_shutdown=lambda _sess, _ev: None,
        logger_name="test.cli.p4.summary",
    )
    try:
        result = runner.invoke(app, ["run", "org/model"])
        assert result.exit_code == 0
        out = result.output
        assert "Base URL:          http://127.0.0.1:41234/v1" in out
        assert f"API key:           {session.api_key}" in out
        assert "never logged or saved" in out
        assert "Model:             org/model" in out
        assert "Quantization:      Q4_K_M" in out
        assert "GPU:               L4 (requested: T4)" in out
        assert "Context:           8192" in out
        assert "Parallel target:   4" in out
        assert "KV cache:          q8_0" in out
        assert "Queue / admission: max queue 16, cap 4 req/s" in out
        assert "llama.cpp build:   build-l4-001 (cached)" in out
        assert "Tool calling:      warning (basic chat active)" in out
        assert "8080" in out and "41234" in out
        assert "Readiness checks:" in out
        assert "[PASS] wrong_api_key_rejected:" in out
        assert "[WARN] tool_calling:" in out
        assert "Response speed:    unavailable" in out
        assert "Chat latency:      12.3 ms" in out
        assert "Streaming:         verified" in out
        assert "Tool calling unsupported; basic chat active." in out
        assert "OOM recovery #1" in out

        # Local resources closed, but lifecycle.stop_session() NOT called when stop_event unset.
        assert session.gateway.stop_calls == 1
        assert session.inference_tunnel.stop_calls == 1
        assert lifecycle.stop_calls == 0
        assert store.get_active() is not None

        log_text = runtime.config.log_file.read_text(encoding="utf-8")
        assert session.api_key not in log_text
    finally:
        for h in list(runtime.logger.handlers):
            runtime.logger.removeHandler(h)
            h.close()


def test_run_phase4_signal_after_startup_triggers_stop_session_and_restores_handlers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = _FakeStore()
    session = _make_active_session(store=store)
    store._active = session.outcome.phase3.provision.record
    lifecycle = _FakeLifecycle(store)
    orchestrator = _FakeOrchestrator(session)

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    def _send_sigint(_sess: ActiveGatewaySession, stop_event: threading.Event) -> None:
        os.kill(os.getpid(), signal.SIGINT)
        assert stop_event.is_set()

    runtime = _install_phase4_runtime(
        monkeypatch,
        tmp_path,
        orchestrator=orchestrator,
        store=store,
        lifecycle=lifecycle,
        wait_for_shutdown=_send_sigint,
        logger_name="test.cli.p4.sigint_after",
    )
    try:
        result = runner.invoke(app, ["run", "org/model"])
        assert result.exit_code == 0
        assert session.gateway.stop_calls == 1
        assert session.inference_tunnel.stop_calls == 1
        assert lifecycle.stop_calls == 1
        assert "Stopped LocalColab session `localcolab-clip4`" in result.output
        assert store.get_active() is None
        assert signal.getsignal(signal.SIGINT) is orig_sigint
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    finally:
        for h in list(runtime.logger.handlers):
            runtime.logger.removeHandler(h)
            h.close()


def test_run_phase4_signal_before_setup_complete_raises_structured_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = _FakeStore()
    lifecycle = _FakeLifecycle(store)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    def _interrupt_during_startup() -> ActiveGatewaySession:
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("Expected signal handler to interrupt startup")

    orchestrator = _FakeOrchestrator(run_fn=_interrupt_during_startup)
    runtime = _install_phase4_runtime(
        monkeypatch,
        tmp_path,
        orchestrator=orchestrator,
        store=store,
        lifecycle=lifecycle,
        logger_name="test.cli.p4.sigterm_before",
    )
    try:
        result = runner.invoke(app, ["run", "org/model"])
        assert result.exit_code != 0
        assert ErrorCategory.RUNTIME_DISCONNECT.value in result.output
        assert "interrupted by signal" in result.output
        assert "Traceback" not in result.output
        assert lifecycle.stop_calls == 0
        assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    finally:
        for h in list(runtime.logger.handlers):
            runtime.logger.removeHandler(h)
            h.close()


def test_run_phase4_cleanup_error_on_shutdown_formatted_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = _FakeStore()
    session = _make_active_session(store=store)
    store._active = session.outcome.phase3.provision.record
    lifecycle = _FakeLifecycle(
        store,
        stop_error=ColabCleanupError(
            summary="Could not confirm runtime stop.",
            suggested_fix="Run `colab stop -s localcolab-clip4`.",
        ),
    )
    orchestrator = _FakeOrchestrator(session)

    def _set_stop(_sess: ActiveGatewaySession, stop_event: threading.Event) -> None:
        stop_event.set()

    runtime = _install_phase4_runtime(
        monkeypatch,
        tmp_path,
        orchestrator=orchestrator,
        store=store,
        lifecycle=lifecycle,
        wait_for_shutdown=_set_stop,
        logger_name="test.cli.p4.stop_err",
    )
    try:
        result = runner.invoke(app, ["run", "org/model"])
        assert result.exit_code != 0
        assert ErrorCategory.CLEANUP_FAILURE.value in result.output
        assert "Traceback" not in result.output
        assert session.gateway.stop_calls == 1
        assert session.inference_tunnel.stop_calls == 1
        assert lifecycle.stop_calls == 1
    finally:
        for h in list(runtime.logger.handlers):
            runtime.logger.removeHandler(h)
            h.close()


def test_default_wait_for_shutdown_announces_disconnect_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    session = _make_active_session()
    session.inference_tunnel._running = False  # type: ignore[attr-defined]
    stop_event = threading.Event()

    def _stop_soon() -> None:
        threading.Timer(0.15, stop_event.set).start()

    _stop_soon()
    _default_wait_for_shutdown(session, stop_event)
    captured = capsys.readouterr()
    assert captured.err.count("Local API unavailable:") == 1
    assert "localcolab restart" in captured.err
    assert "localcolab stop" in captured.err
