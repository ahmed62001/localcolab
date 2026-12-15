"""Unit tests for Phase 5 CLI wiring: status, logs, restart, stop, transfer mode, idle warn."""

from __future__ import annotations

import ast
import logging
import os
import signal
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab.build_orchestrator import BuildPreparationResult
from localcolab.cli import CliRuntime, _default_wait_for_shutdown, app, build_runtime
from localcolab.config import LocalColabConfig
from localcolab.logging import SecretRegistry, append_remote_logs, configure_logging
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
    StopResult,
)
from localcolab.monitoring import IdleMonitor
from localcolab.protocol import (
    AgentArtifactManifest,
    BuildProfile,
    BuildTransferMode,
    BuildTransferPath,
    CacheEntryMetadata,
    DownloadJobState,
    GatewayMetricsSnapshot,
    GgufFileEntry,
    GgufQuantVariant,
    GpuSelectionPlan,
    HfModelDescriptor,
    IdleWarningEvent,
    KvCacheType,
    LlamaServerConfig,
    LlamaServerState,
    LlamaServerStatus,
    MetricQuality,
    ModelDownloadStatus,
    ParsedHfInput,
    ReadinessCheckItem,
    ReadinessReport,
    RestartDiff,
    RuntimeEnvironmentInfo,
    RuntimeTelemetrySnapshot,
    ServingSelectionResult,
    ToolCallingCheckResult,
)
from localcolab.serve_orchestrator import (
    ActiveGatewaySession,
    Phase3ServeOutcome,
    Phase4ServeOutcome,
)
from localcolab.state import SessionStore

runner = CliRunner()


def test_cli_module_security_invariants() -> None:
    cli_path = Path(__file__).resolve().parents[2] / "src" / "localcolab" / "cli.py"
    source = cli_path.read_text(encoding="utf-8")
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
        "shell=true",
        ".".join(["0", "0", "0", "0"]),
        "pkill",
        "ngrok",
        "cloudflared",
        "password",
        "cookie",
        "getpass",
    ):
        assert forbidden not in lowered


class _FakeGateway:
    def __init__(self, metrics: GatewayMetricsSnapshot | None = None) -> None:
        self.host = "127.0.0.1"
        self.port = 8080
        self.base_url = "http://127.0.0.1:8080/v1"
        self.port_fallback_used = False
        self.is_upstream_available = True
        self._metrics = metrics or GatewayMetricsSnapshot()
        self.stop_calls = 0

    def start(self) -> None:
        return None

    def stop(self) -> None:
        self.stop_calls += 1

    def get_metrics(self) -> GatewayMetricsSnapshot:
        return self._metrics

    def mark_disconnected(self, reason: str) -> None:
        self.is_upstream_available = False
        self._metrics = self._metrics.model_copy(
            update={"upstream_available": False, "disconnect_reason": reason}
        )


class _FakeTunnel:
    def __init__(self, *, pid: int = 44556) -> None:
        self.upstream_host = "127.0.0.1"
        self.upstream_port = 18081
        self.pid = pid
        self._running = True
        self.stop_calls = 0

    def is_running(self) -> bool:
        return self._running

    def stop(self, timeout: float = 5.0) -> None:
        _ = timeout
        self.stop_calls += 1
        self._running = False

    def describe_disconnect(self) -> str:
        return "SSH tunnel exited."


class _FakeLifecycle:
    def __init__(
        self,
        store: SessionStore,
        *,
        status_result: tuple[SessionRecord | None, ColabSessionInfo | None] = (None, None),
        stop_result: StopResult | None = None,
    ) -> None:
        self._store = store
        self.status_result = status_result
        self.stop_result = stop_result
        self.stop_calls = 0

    def get_status(self) -> tuple[SessionRecord | None, ColabSessionInfo | None]:
        return self.status_result

    def stop_session(self) -> StopResult:
        self.stop_calls += 1
        if self.stop_result is not None:
            if self.stop_result.confirmed:
                self._store.clear_active(SessionStatus.STOPPED)
            return self.stop_result
        active = self._store.get_active()
        name = active.colab_session_name if active is not None else "localcolab-p5"
        self._store.clear_active(SessionStatus.STOPPED)
        return StopResult(
            session_name=name,
            confirmed=True,
            message="Colab backend confirmed session removal.",
            local_access_closed=True,
            terminated_local_pids=[44556],
            orphan_check_performed=True,
            orphaned_pids=[],
        )


def _make_record(
    *,
    session_id: str = "sess-p5-001",
    colab_name: str = "localcolab-p5001",
    status: SessionStatus = SessionStatus.READY,
    actual_gpu: str = "L4",
    transfer_path: BuildTransferPath = BuildTransferPath.GITHUB_RELEASE,
    last_error: str | None = None,
) -> SessionRecord:
    now = datetime.now(UTC)
    return SessionRecord(
        session_id=session_id,
        colab_session_name=colab_name,
        colab_endpoint="m-s-p5",
        model_input="org/model",
        repo_id="org/model",
        requested_gpu="T4",
        actual_gpu=actual_gpu,
        machine_shape="highmem",
        local_port=8080,
        auth_mode=AuthMode.OAUTH2,
        status=status,
        created_at=now,
        updated_at=now,
        selected_quant="Q4_K_M",
        selected_context=8192,
        parallel_slots=4,
        kv_cache_type="q8_0",
        build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
        build_transfer_path=transfer_path.value,
        build_transfer_mode=BuildTransferMode.AUTO.value,
        vram_total_mib=23034,
        local_process_pid=os.getpid(),
        tunnel_pids=[44556],
        last_error=last_error,
    )


def _make_phase3_outcome(
    *,
    record: SessionRecord | None = None,
    transfer_path: BuildTransferPath = BuildTransferPath.GITHUB_RELEASE,
    reused_cache: bool = True,
) -> Phase3ServeOutcome:
    rec = record or _make_record(transfer_path=transfer_path)
    now = datetime.now(UTC)
    info = ColabSessionInfo(
        name=rec.colab_session_name,
        endpoint=rec.colab_endpoint or "m-s-p5",
        hardware=rec.actual_gpu or "L4",
        shape=rec.machine_shape or "highmem",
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
            build_id=rec.build_id or "llama-v1.1.1-sm75-cuda13.0-1579b025",
            created_at=now,
            archive_sha256="a" * 64,
            archive_size_bytes=1024,
            binary_sha256="b" * 64,
            profile=BuildProfile(
                gpu_name="NVIDIA L4",
                gpu_compute_capability="8.9",
                cuda_arch="89",
                cuda_version="13.0",
                driver_version="580.82.07",
            ),
        ),
        reused_cache=reused_cache,
        transfer_path=transfer_path,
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
            driver_version="580.82.07",
            cuda_version="13.0",
        ),
    )
    return Phase3ServeOutcome(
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
            tool_calling=ToolCallingCheckResult(attempted=True, supported=True),
        ),
    )


def _make_active_session(
    *,
    store: SessionStore | None = None,
    logger: logging.Logger | None = None,
    transfer_path: BuildTransferPath = BuildTransferPath.GITHUB_RELEASE,
    api_key: str = "lc_sk_phase5_test_api_key_999999",
    gateway: _FakeGateway | None = None,
) -> ActiveGatewaySession:
    p3 = _make_phase3_outcome(transfer_path=transfer_path)
    outcome = Phase4ServeOutcome(
        phase3=p3,
        base_url="http://127.0.0.1:8080/v1",
        local_host="127.0.0.1",
        local_port=8080,
        preferred_port=8080,
        port_fallback_used=False,
        parallel_limit=4,
        readiness=ReadinessReport(
            base_url="http://127.0.0.1:8080/v1",
            ready=True,
            checks=[ReadinessCheckItem(name="models", passed=True, detail="OK")],
            models_listed=["org/model"],
            chat_latency_ms=11.5,
            tokens_per_second=42.7,
            tokens_per_second_label="measured",
            tool_calling_supported=True,
            streaming_verified=True,
        ),
    )
    return ActiveGatewaySession(
        outcome=outcome,
        api_key=api_key,
        gateway=gateway or _FakeGateway(),
        inference_tunnel=_FakeTunnel(),
        store=store,
        logger=logger,
    )


class _FakePhase5Orchestrator:
    def __init__(
        self,
        *,
        phase4_session: ActiveGatewaySession | None = None,
        phase3_outcome: Phase3ServeOutcome | None = None,
        restart_result: tuple[ActiveGatewaySession, RestartDiff] | None = None,
    ) -> None:
        self._phase4_session = phase4_session
        self._phase3_outcome = phase3_outcome
        self._restart_result = restart_result
        self.phase4_calls: list[dict[str, Any]] = []
        self.phase3_calls: list[dict[str, Any]] = []
        self.restart_calls = 0

    def run_phase4(self, model_input: str, **kwargs: Any) -> ActiveGatewaySession:
        self.phase4_calls.append({"model_input": model_input, **kwargs})
        assert self._phase4_session is not None
        return self._phase4_session

    def run_phase3(self, model_input: str, **kwargs: Any) -> Phase3ServeOutcome:
        self.phase3_calls.append({"model_input": model_input, **kwargs})
        assert self._phase3_outcome is not None
        return self._phase3_outcome

    def restart_phase4(self, **kwargs: Any) -> tuple[ActiveGatewaySession, RestartDiff]:
        _ = kwargs
        self.restart_calls += 1
        assert self._restart_result is not None
        return self._restart_result


def _install_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    store: SessionStore | None = None,
    lifecycle: _FakeLifecycle | None = None,
    orchestrator: _FakePhase5Orchestrator | None = None,
    gateway_enabled: bool = True,
    wait_for_shutdown: Any = None,
    follow_max_polls: int | None = None,
    logger_name: str = "test.cli.p5",
) -> tuple[CliRuntime, SessionStore, _FakeLifecycle]:
    config = LocalColabConfig(
        config_dir=tmp_path / "config",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
    )
    registry = SecretRegistry()
    logger = configure_logging(config.log_dir, registry=registry, logger_name=logger_name)
    resolved_store = store or SessionStore(config.state_dir)
    resolved_lifecycle = lifecycle or _FakeLifecycle(resolved_store)
    runtime = CliRuntime(
        config=config,
        registry=registry,
        logger=logger,
        store=resolved_store,  # type: ignore[arg-type]
        adapter=object(),  # type: ignore[arg-type]
        lifecycle=resolved_lifecycle,  # type: ignore[arg-type]
        serve_orchestrator=orchestrator,  # type: ignore[arg-type]
        gateway_enabled=gateway_enabled,
        wait_for_shutdown=wait_for_shutdown,
        follow_max_polls=follow_max_polls,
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
    return runtime, resolved_store, resolved_lifecycle


def _close_logger(runtime: CliRuntime) -> None:
    for h in list(runtime.logger.handlers):
        runtime.logger.removeHandler(h)
        h.close()


def test_build_runtime_wires_remote_log_file_and_follow_max_polls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCALCOLAB_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("LOCALCOLAB_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALCOLAB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALCOLAB_LOG_DIR", str(tmp_path / "logs"))

    runtime = build_runtime()
    try:
        assert runtime.serve_orchestrator is not None
        assert runtime.serve_orchestrator._remote_log_file == runtime.config.remote_log_file
        assert runtime.follow_max_polls is None
    finally:
        _close_logger(runtime)


def test_status_displays_measured_telemetry_build_transfer_and_unavailable_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    record = _make_record(transfer_path=BuildTransferPath.GITHUB_RELEASE)
    store.begin_provisioning(record)
    colab_info = ColabSessionInfo(
        name=record.colab_session_name,
        endpoint="m-s-p5",
        hardware="L4",
        shape="highmem",
        variant="GPU",
        status="RUNNING",
    )
    now = datetime.now(UTC)
    telemetry = RuntimeTelemetrySnapshot(
        session_id=record.session_id,
        captured_at=now,
        local_base_url="http://127.0.0.1:8080/v1",
        connection_healthy=True,
        connection_detail="Loopback gateway active.",
        agent_healthy=True,
        llama_server_state="ready",
        gpu_name="NVIDIA L4",
        vram_total_mib=23034,
        vram_used_mib=11200,
        vram_quality=MetricQuality.MEASURED,
        build_id=record.build_id,
        build_transfer_path=BuildTransferPath.GITHUB_RELEASE,
        in_flight_requests=1,
        queued_requests=2,
        total_requests=12,
        prompt_tokens=1500,
        completion_tokens=450,
        total_tokens=1950,
        generation_tokens_per_sec=44.2,
        generation_speed_quality=MetricQuality.MEASURED,
        avg_latency_ms=120.5,
        last_latency_ms=98.0,
        last_activity_at=now - timedelta(seconds=30),
        idle_seconds=30.0,
    )
    store.save_telemetry(telemetry)

    lifecycle = _FakeLifecycle(store, status_result=(record, colab_info))
    runtime, _, _ = _install_runtime(
        monkeypatch,
        tmp_path,
        store=store,
        lifecycle=lifecycle,
        logger_name="test.cli.p5.status_measured",
    )
    try:
        res = runner.invoke(app, ["status"])
        assert res.exit_code == 0
        out = res.output
        assert "Active LocalColab session:" in out
        assert f"Build transfer:    {BuildTransferPath.GITHUB_RELEASE.value}" in out
        assert "11200 MiB (measured)" in out
        assert "Q4_K_M (measured)" in out
        assert "8192 tokens (measured)" in out
        assert "4 slots (measured)" in out
        assert "Running requests:  1 (measured)" in out
        assert "Queued requests:   2 (measured)" in out
        assert "prompt=1500, generated=450 (measured)" in out
        assert "44.2 tok/s (measured)" in out
        assert "avg=120.5 ms (measured), last=98.0 ms (measured)" in out
        assert "Idle duration:     30s (measured)" in out
    finally:
        _close_logger(runtime)


def test_status_marks_unavailable_fields_and_redacts_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    secret_val = "dyn_secret_value_should_not_appear"
    record = _make_record(
        transfer_path=BuildTransferPath.SSH_LOOPBACK_UPLOAD,
        last_error=f"failed with {secret_val}",
    )
    store.begin_provisioning(record)
    lifecycle = _FakeLifecycle(store, status_result=(record, None))
    runtime, _, _ = _install_runtime(
        monkeypatch,
        tmp_path,
        store=store,
        lifecycle=lifecycle,
        logger_name="test.cli.p5.status_unavail",
    )
    runtime.registry.register(secret_val)
    try:
        res = runner.invoke(app, ["status"])
        assert res.exit_code == 0
        out = res.output
        assert "Build transfer:    ssh_loopback_upload" in out
        assert "VRAM used:         unavailable" in out
        assert "Running requests:  unavailable" in out
        assert "Generation speed:  unavailable" in out
        assert "Idle duration:     unavailable" in out
        assert secret_val not in out
        assert "[REDACTED]" in out
    finally:
        _close_logger(runtime)


def test_logs_multi_source_filtering_redaction_and_follow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime, _, _ = _install_runtime(
        monkeypatch,
        tmp_path,
        follow_max_polls=2,
        logger_name="test.cli.p5.logs",
    )
    api_key = "lc_sk_live_secret_token_abc123456"
    hf_tok = "hf_secretTokenValue987654321"
    ctrl_secret = "ctrl_secret_xyz_998877"
    runtime.registry.register(ctrl_secret)
    try:
        runtime.config.log_dir.mkdir(parents=True, exist_ok=True)
        runtime.config.log_file.write_text(
            "2026-12-13T10:00:00Z [cli] INFO cli: starting session\n"
            f"2026-12-13T10:00:03Z [cli] INFO cli: Authorization: Bearer {api_key}\n",
            encoding="utf-8",
        )
        append_remote_logs(
            runtime.config.remote_log_file,
            [
                (
                    "agent",
                    f"X-LocalColab-Control-Secret: {ctrl_secret} token={hf_tok}",
                    "2026-12-13T10:00:01Z",
                ),
                ("llama-server", "listening on 127.0.0.1:8081", "2026-12-13T10:00:02Z"),
            ],
            extra_secrets=runtime.registry.values(),
        )

        all_res = runner.invoke(app, ["logs", "--lines", "20"])
        assert all_res.exit_code == 0
        lines = all_res.output.strip().splitlines()
        assert len(lines) == 4
        assert "[cli] INFO cli: starting session" in lines[0]
        assert "[agent]" in lines[1]
        assert "[llama-server] listening on 127.0.0.1:8081" in lines[2]
        assert "[cli] INFO cli: Authorization: Bearer [REDACTED]" in lines[3]
        for secret in (api_key, hf_tok, ctrl_secret):
            assert secret not in all_res.output

        agent_res = runner.invoke(app, ["logs", "--source", "AGENT"])
        assert agent_res.exit_code == 0
        assert "[agent]" in agent_res.output
        assert "[llama-server]" not in agent_res.output
        assert "[cli]" not in agent_res.output

        llama_res = runner.invoke(app, ["logs", "--source", "llama-server"])
        assert llama_res.exit_code == 0
        assert "[llama-server] listening on 127.0.0.1:8081" in llama_res.output
        assert "[agent]" not in llama_res.output

        bad_res = runner.invoke(app, ["logs", "--source", "invalid-src"])
        assert bad_res.exit_code != 0
        assert "invalid_input" in bad_res.output
        assert "Traceback" not in bad_res.output

        # Verify --follow tails newly appended lines from remote.log and redacts secrets.
        def _append_soon() -> None:
            append_remote_logs(
                runtime.config.remote_log_file,
                [("llama-server", f"streamed secret {api_key}", "2026-12-13T10:00:05Z")],
            )

        timer = threading.Timer(0.05, _append_soon)
        timer.start()
        follow_res = runner.invoke(app, ["logs", "--source", "llama-server", "--follow"])
        timer.join()
        assert follow_res.exit_code == 0
        assert "listening on 127.0.0.1:8081" in follow_res.output
        assert "streamed secret [REDACTED]" in follow_res.output
        assert api_key not in follow_res.output
    finally:
        _close_logger(runtime)


def test_restart_phase4_prints_diff_new_api_key_disconnected_notice_and_handles_sigint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    new_session = _make_active_session(
        store=store,
        transfer_path=BuildTransferPath.GITHUB_RELEASE,
        api_key="lc_sk_new_restarted_api_key_777",
    )
    store.begin_provisioning(new_session.outcome.phase3.provision.record)
    diff = RestartDiff(
        previous_session_id="sess-old-999",
        previous_status="disconnected",
        was_disconnected=True,
        gpu_changed=True,
        previous_gpu="T4",
        new_gpu="L4",
        quant_changed=True,
        previous_quant="Q4_0",
        new_quant="Q4_K_M",
        context_changed=True,
        previous_context=4096,
        new_context=8192,
        parallel_changed=True,
        previous_parallel=2,
        new_parallel=4,
        build_reused_cache=True,
        build_transfer_path=BuildTransferPath.GITHUB_RELEASE,
        notes=["Reused verified build via github_release."],
    )
    orchestrator = _FakePhase5Orchestrator(restart_result=(new_session, diff))
    lifecycle = _FakeLifecycle(store)
    orig_sigint = signal.getsignal(signal.SIGINT)

    def _send_sigint(_sess: ActiveGatewaySession, stop_ev: threading.Event) -> None:
        os.kill(os.getpid(), signal.SIGINT)
        assert stop_ev.is_set()

    runtime, _, _ = _install_runtime(
        monkeypatch,
        tmp_path,
        store=store,
        lifecycle=lifecycle,
        orchestrator=orchestrator,
        gateway_enabled=True,
        wait_for_shutdown=_send_sigint,
        logger_name="test.cli.p5.restart",
    )
    try:
        res = runner.invoke(app, ["restart"])
        assert res.exit_code == 0
        out = res.output
        assert orchestrator.restart_calls == 1
        assert f"API key:           {new_session.api_key}" in out
        assert "Build transfer:    github_release" in out
        assert "Restart summary:" in out
        assert "Previous session:  sess-old-999 (status: disconnected)" in out
        assert "fresh Colab runtime" in out
        assert "GPU change:        T4 -> L4" in out
        assert "Quantization:      Q4_0 -> Q4_K_M" in out
        assert "Context length:    4096 -> 8192" in out
        assert "Parallel target:   2 -> 4" in out
        assert "Build cache:       reused cached build" in out
        assert "Reused verified build via github_release." in out
        assert "Stopped LocalColab session" in out
        assert lifecycle.stop_calls == 1
        assert new_session.gateway.stop_calls == 1
        assert new_session.inference_tunnel.stop_calls == 1
        assert signal.getsignal(signal.SIGINT) is orig_sigint
    finally:
        _close_logger(runtime)


def test_stop_prints_structured_cleanup_report_confirmed_and_unconfirmed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "state")
    lifecycle = _FakeLifecycle(
        store,
        stop_result=StopResult(
            session_name="localcolab-clean1",
            confirmed=True,
            message="Colab backend confirmed runtime termination.",
            local_access_closed=True,
            terminated_local_pids=[12345, 12346],
            orphan_check_performed=True,
            orphaned_pids=[],
        ),
    )
    runtime, _, _ = _install_runtime(
        monkeypatch,
        tmp_path,
        store=store,
        lifecycle=lifecycle,
        logger_name="test.cli.p5.stop_ok",
    )
    try:
        res = runner.invoke(app, ["stop"])
        assert res.exit_code == 0
        out = res.output
        assert "Stopped LocalColab session `localcolab-clean1`:" in out
        assert "Local access closed: yes (terminated PIDs: 12345, 12346)" in out
        assert "Remote release:      confirmed" in out
        assert "Orphan check:        0 orphaned local processes" in out
        assert "State cleared:       yes" in out
        assert "Colab backend confirmed runtime termination." in out
    finally:
        _close_logger(runtime)

    lifecycle_warn = _FakeLifecycle(
        store,
        stop_result=StopResult(
            session_name="localcolab-warn1",
            confirmed=False,
            message="Marked session cleanup_unknown.",
            still_active_on_backend=True,
            local_access_closed=True,
            terminated_local_pids=[99999],
            orphan_check_performed=True,
            orphaned_pids=[99999],
            next_action="Run `colab stop -s localcolab-warn1`.",
        ),
    )
    runtime2, _, _ = _install_runtime(
        monkeypatch,
        tmp_path / "warn_case",
        lifecycle=lifecycle_warn,
        logger_name="test.cli.p5.stop_warn",
    )
    try:
        warn_res = runner.invoke(app, ["stop"])
        assert warn_res.exit_code == 0
        wout = warn_res.output
        assert "Remote release:      not confirmed" in wout
        assert "Orphan check:        warning: remaining PID(s) [99999]" in wout
        assert "State cleared:       no (marked cleanup_unknown)" in wout
        assert "Run `colab stop -s localcolab-warn1`." in wout
    finally:
        _close_logger(runtime2)


@pytest.mark.parametrize(
    ("cli_value", "expected_mode", "transfer_path"),
    [
        ("github-release", BuildTransferMode.GITHUB_RELEASE, BuildTransferPath.GITHUB_RELEASE),
        ("github_release", BuildTransferMode.GITHUB_RELEASE, BuildTransferPath.GITHUB_RELEASE),
        ("ssh-upload", BuildTransferMode.SSH_UPLOAD, BuildTransferPath.SSH_LOOPBACK_UPLOAD),
        ("ssh_upload", BuildTransferMode.SSH_UPLOAD, BuildTransferPath.SSH_LOOPBACK_UPLOAD),
        ("auto", BuildTransferMode.AUTO, BuildTransferPath.GITHUB_RELEASE),
    ],
)
def test_run_build_transfer_option_passed_to_phase4_and_phase3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_value: str,
    expected_mode: BuildTransferMode,
    transfer_path: BuildTransferPath,
) -> None:
    store = SessionStore(tmp_path / "state")
    session = _make_active_session(store=store, transfer_path=transfer_path)
    p3 = _make_phase3_outcome(transfer_path=transfer_path)
    orchestrator = _FakePhase5Orchestrator(phase4_session=session, phase3_outcome=p3)

    runtime_p4, _, _ = _install_runtime(
        monkeypatch,
        tmp_path,
        store=store,
        orchestrator=orchestrator,
        gateway_enabled=True,
        wait_for_shutdown=lambda _s, _ev: None,
        logger_name=f"test.cli.p5.bt4.{cli_value}",
    )
    try:
        res4 = runner.invoke(app, ["run", "org/model", "--build-transfer", cli_value])
        assert res4.exit_code == 0
        assert orchestrator.phase4_calls[0]["transfer_mode"] == expected_mode
        assert f"Build transfer:    {transfer_path.value}" in res4.output
    finally:
        _close_logger(runtime_p4)

    runtime_p3, _, _ = _install_runtime(
        monkeypatch,
        tmp_path / "p3",
        orchestrator=orchestrator,
        gateway_enabled=False,
        logger_name=f"test.cli.p5.bt3.{cli_value}",
    )
    try:
        res3 = runner.invoke(app, ["run", "org/model", "--build-transfer", cli_value])
        assert res3.exit_code == 0
        assert orchestrator.phase3_calls[0]["transfer_mode"] == expected_mode
        assert f"Build transfer:    {transfer_path.value}" in res3.output
    finally:
        _close_logger(runtime_p3)


def test_default_wait_for_shutdown_emits_idle_warnings_persists_telemetry_and_never_stops(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = SessionStore(tmp_path / "state")
    log_dir = tmp_path / "logs"
    logger = configure_logging(log_dir, logger_name="test.cli.p5.idle_wait")
    try:
        old_activity = datetime.now(UTC) - timedelta(seconds=10)
        gateway = _FakeGateway(
            metrics=GatewayMetricsSnapshot(
                total_requests=3,
                completed_requests=3,
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                generation_tokens_per_sec=35.5,
                last_activity_at=old_activity,
            )
        )
        session = _make_active_session(store=store, logger=logger, gateway=gateway)
        store.begin_provisioning(session.outcome.phase3.provision.record)
        idle_monitor = IdleMonitor(
            started_at=old_activity,
            warn_after_seconds=0.05,
            repeat_interval_seconds=0.08,
        )
        emitted: list[IdleWarningEvent] = []
        stop_event = threading.Event()

        def _on_warning(event: IdleWarningEvent) -> None:
            emitted.append(event)
            if len(emitted) >= 2:
                stop_event.set()

        safety_timer = threading.Timer(2.0, stop_event.set)
        safety_timer.start()
        try:
            _default_wait_for_shutdown(
                session,
                stop_event,
                idle_monitor=idle_monitor,
                store=store,
                logger=logger,
                telemetry_interval=0.05,
                on_warning=_on_warning,
            )
        finally:
            safety_timer.cancel()

        assert len(emitted) >= 2
        assert emitted[0].warning_count == 1
        assert emitted[1].warning_count == 2
        assert "will NOT automatically stop" in emitted[0].message
        # Session and gateway were NEVER auto-stopped by idle warnings.
        assert gateway.stop_calls == 0
        assert session.inference_tunnel.stop_calls == 0
        assert store.get_active() is not None

        # Telemetry was persisted with measured gateway metrics.
        saved = store.load_telemetry()
        assert saved is not None
        assert saved.session_id == session.outcome.phase3.provision.record.session_id
        assert saved.generation_tokens_per_sec == 35.5
        assert saved.generation_speed_quality == MetricQuality.MEASURED
        assert saved.total_tokens == 150
        assert saved.idle_warning_active is True

        # Also verify default stderr + logger warning path when on_warning is None.
        stop_event2 = threading.Event()
        idle_monitor2 = IdleMonitor(
            started_at=old_activity,
            warn_after_seconds=0.05,
            repeat_interval_seconds=10.0,
        )
        timer2 = threading.Timer(0.15, stop_event2.set)
        timer2.start()
        try:
            _default_wait_for_shutdown(
                session,
                stop_event2,
                idle_monitor=idle_monitor2,
                store=store,
                logger=logger,
                telemetry_interval=0.05,
            )
        finally:
            timer2.cancel()
        captured = capsys.readouterr()
        assert "Warning:" in captured.err
        assert "will NOT automatically stop" in captured.err
        log_text = (log_dir / "localcolab.log").read_text(encoding="utf-8")
        assert "will NOT automatically stop" in log_text
    finally:
        _close_logger(
            CliRuntime(
                config=LocalColabConfig(
                    config_dir=tmp_path / "c",
                    state_dir=tmp_path / "s",
                    cache_dir=tmp_path / "ca",
                    log_dir=log_dir,
                ),
                registry=SecretRegistry(),
                logger=logger,
                store=store,  # type: ignore[arg-type]
                adapter=object(),  # type: ignore[arg-type]
                lifecycle=object(),  # type: ignore[arg-type]
            )
        )
