"""Unit tests for Phase 5 monitoring, gateway generation speed, and status formatting."""

from __future__ import annotations

import ast
import http.client
import json
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from localcolab.errors import InvalidInputError
from localcolab.gateway import LocalApiGateway
from localcolab.models import AuthMode, ColabSessionInfo, SessionRecord, SessionStatus
from localcolab.monitoring import (
    IdleMonitor,
    build_live_telemetry,
    build_status_snapshot,
    format_duration,
    format_status_snapshot,
)
from localcolab.protocol import (
    AgentArtifactManifest,
    AgentMetricsPayload,
    BuildProfile,
    BuildTransferPath,
    CacheEntryMetadata,
    DownloadJobState,
    GatewayConfig,
    GgufFileEntry,
    GgufQuantVariant,
    GpuSelectionPlan,
    HfModelDescriptor,
    KvCacheType,
    LlamaServerState,
    LlamaServerStatus,
    MetricQuality,
    ModelDownloadStatus,
    ParsedHfInput,
    ReadinessCheckItem,
    ReadinessReport,
    RuntimeEnvironmentInfo,
    RuntimeTelemetrySnapshot,
    ServingSelectionResult,
    generate_api_key,
)
from localcolab.serve_orchestrator import (
    ActiveGatewaySession,
    Phase3ServeOutcome,
    Phase4ServeOutcome,
)


def _assert_security_invariants(file_path: Path, *, forbid_colab_cli: bool = False) -> None:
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
    if forbid_colab_cli:
        assert "colab_cli" not in source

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


def test_monitoring_and_gateway_security_invariants() -> None:
    src_dir = Path(__file__).resolve().parents[2] / "src" / "localcolab"
    _assert_security_invariants(src_dir / "monitoring.py", forbid_colab_cli=True)
    _assert_security_invariants(src_dir / "gateway.py", forbid_colab_cli=True)


def test_format_duration_variants() -> None:
    assert format_duration(-5.0) == "0s"
    assert format_duration(0.0) == "0s"
    assert format_duration(45.9) == "45s"
    assert format_duration(900.0) == "15m"
    assert format_duration(920.0) == "15m 20s"
    assert format_duration(3600.0) == "1h"
    assert format_duration(3900.0) == "1h 5m"
    assert format_duration(3605.0) == "1h 5s"


def test_idle_monitor_warns_repeats_resets_and_never_stops() -> None:
    with pytest.raises(InvalidInputError):
        IdleMonitor(warn_after_seconds=0.0)
    with pytest.raises(InvalidInputError):
        IdleMonitor(repeat_interval_seconds=-1.0)

    t0 = datetime(2026, 12, 13, 10, 0, 0, tzinfo=UTC)
    monitor = IdleMonitor(
        started_at=t0,
        warn_after_seconds=900.0,
        repeat_interval_seconds=900.0,
    )

    assert monitor.idle_seconds(now=t0 + timedelta(seconds=120)) == 120.0
    assert monitor.check(now=t0 + timedelta(seconds=899)) is None
    assert monitor.warning_count == 0

    first_warn = monitor.check(now=t0 + timedelta(seconds=900))
    assert first_warn is not None
    assert first_warn.warning_count == 1
    assert first_warn.idle_seconds == 900.0
    assert "NOT automatically stop" in first_warn.message
    assert "localcolab stop" in first_warn.message
    assert "compute units" in first_warn.message

    # Within repeat interval -> suppressed
    assert monitor.check(now=t0 + timedelta(seconds=1799)) is None
    assert monitor.warning_count == 1

    # At repeat interval -> emits second warning
    second_warn = monitor.check(now=t0 + timedelta(seconds=1800))
    assert second_warn is not None
    assert second_warn.warning_count == 2
    assert monitor.last_warned_at == t0 + timedelta(seconds=1800)

    # Older activity timestamp does not reset
    monitor.record_activity(t0 - timedelta(seconds=10))
    assert monitor.warning_count == 2

    # Newer activity resets warning state
    t_active = t0 + timedelta(seconds=1850)
    monitor.record_activity(t_active)
    assert monitor.last_activity_at == t_active
    assert monitor.warning_count == 0
    assert monitor.last_warned_at is None
    assert monitor.check(now=t_active + timedelta(seconds=100)) is None


class _MockGatewayClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_gateway_generation_tokens_per_sec_measured_and_none_when_empty() -> None:
    clock = _MockGatewayClock(10.0)

    class _UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({"object": "list", "data": [{"id": "m"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                clock.advance(0.5)
                ev = {
                    "choices": [{"delta": {"content": "hi"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 20, "total_tokens": 24},
                }
                self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
                return

            clock.advance(0.25)
            payload = json.dumps(
                {
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        upstream_port = int(httpd.server_address[1])
        api_key = generate_api_key()
        cfg = GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_port=upstream_port,
            admission_rate_per_sec=100.0,
            admission_burst=100,
        )
        with LocalApiGateway(cfg, api_key=api_key, clock=clock) as gw:
            # Initial state: None (never fabricated)
            assert gw.get_metrics().generation_tokens_per_sec is None

            conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5.0)
            try:
                # /v1/models has 0 completion tokens -> still None
                conn.request("GET", "/v1/models", headers={"Authorization": f"Bearer {api_key}"})
                r0 = conn.getresponse()
                r0.read()
                assert r0.status == 200
                assert gw.get_metrics().generation_tokens_per_sec is None

                # Non-streaming completion: 10 tokens in 0.25s = 40.0 tok/s
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"model": "m", "messages": []}).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                )
                r1 = conn.getresponse()
                r1.read()
                assert r1.status == 200
                m1 = gw.get_metrics()
                assert m1.generation_tokens_per_sec == pytest.approx(40.0, rel=1e-6)

                # Streaming completion: +20 tokens in +0.5s -> total 30 tokens / 0.75s = 40.0 tok/s
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"model": "m", "messages": [], "stream": True}).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                )
                r2 = conn.getresponse()
                r2.read()
                assert r2.status == 200
                m2 = gw.get_metrics()
                assert m2.generation_tokens_per_sec == pytest.approx(40.0, rel=1e-6)
            finally:
                conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5.0)


class _StubTunnel:
    def __init__(self, *, running: bool = True, pid: int | None = 4444) -> None:
        self.upstream_host = "127.0.0.1"
        self.upstream_port = 18081
        self._running = running
        self.pid = pid

    def is_running(self) -> bool:
        return self._running

    def stop(self, timeout: float = 5.0) -> None:
        _ = timeout
        self._running = False

    def describe_disconnect(self) -> str:
        return "SSH tunnel exited with code 255."


class _StubGateway:
    def __init__(self, metrics: Any, *, upstream_available: bool = True) -> None:
        self.host = "127.0.0.1"
        self.port = 8080
        self.base_url = "http://127.0.0.1:8080/v1"
        self.port_fallback_used = False
        self.is_upstream_available = upstream_available
        self._metrics = metrics

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def get_metrics(self) -> Any:
        return self._metrics

    def mark_disconnected(self, reason: str) -> None:
        self.is_upstream_available = False


def _make_active_session(
    *,
    gateway_metrics: Any,
    tunnel_running: bool = True,
    upstream_available: bool = True,
    readiness_tps: float | None = 33.3,
    readiness_label: str = "measured",
) -> ActiveGatewaySession:
    now = datetime(2026, 12, 13, 11, 0, 0, tzinfo=UTC)
    rec = SessionRecord(
        session_id="sess-mon-1",
        colab_session_name="localcolab-mon1",
        colab_endpoint="m-s-mon1",
        model_input="org/model",
        requested_gpu="T4",
        actual_gpu="T4",
        machine_shape="standard",
        local_port=8080,
        auth_mode=AuthMode.OAUTH2,
        status=SessionStatus.READY,
        created_at=now,
        updated_at=now,
        repo_id="org/model",
        selected_quant="Q4_K_M",
        selected_context=4096,
        parallel_slots=4,
        build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
        build_transfer_path=BuildTransferPath.GITHUB_RELEASE.value,
        vram_total_mib=15360,
    )
    info = ColabSessionInfo(
        name="localcolab-mon1",
        endpoint="m-s-mon1",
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
                path="m.gguf",
                size_bytes=1024,
                download_url="https://huggingface.co/org/model/resolve/main/m.gguf",
            )
        ],
        total_size_bytes=1024,
        primary_file_path="m.gguf",
    )
    from localcolab.build_orchestrator import BuildPreparationResult

    build_kwargs: dict[str, Any] = {
        "entry": CacheEntryMetadata(
            build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
            created_at=now,
            archive_sha256="a" * 64,
            archive_size_bytes=100,
            binary_sha256="b" * 64,
            profile=BuildProfile(
                gpu_name="Tesla T4",
                gpu_compute_capability="7.5",
                cuda_arch="75",
                cuda_version="13.0",
                driver_version="580.82.07",
            ),
        ),
        "reused_cache": True,
        "runtime_info": RuntimeEnvironmentInfo(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            vram_total_mib=15360,
            vram_free_mib=14000,
            driver_version="580.82.07",
            cuda_version="13.0",
        ),
        "agent_manifest": AgentArtifactManifest(
            agent_version="0.1.0",
            filename="agent.pyz",
            sha256="c" * 64,
            size_bytes=128,
        ),
    }
    if "transfer_path" in BuildPreparationResult.model_fields:
        build_kwargs["transfer_path"] = BuildTransferPath.GITHUB_RELEASE
    build_res = BuildPreparationResult(**build_kwargs)

    p3 = Phase3ServeOutcome(
        provision={"record": rec, "colab_info": info},  # type: ignore[arg-type]
        descriptor=HfModelDescriptor(
            parsed_input=ParsedHfInput(raw_input="org/model", kind="repo_id", repo_id="org/model"),
            repo_id="org/model",
            revision="main",
            variants=[variant],
        ),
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
    outcome = Phase4ServeOutcome(
        phase3=p3,
        base_url="http://127.0.0.1:8080/v1",
        local_host="127.0.0.1",
        local_port=8080,
        preferred_port=8080,
        parallel_limit=4,
        readiness=ReadinessReport(
            base_url="http://127.0.0.1:8080/v1",
            ready=True,
            checks=[ReadinessCheckItem(name="list_models", passed=True)],
            chat_latency_ms=48.5,
            tokens_per_second=readiness_tps,
            tokens_per_second_label=readiness_label,
        ),
    )
    return ActiveGatewaySession(
        outcome=outcome,
        api_key="lc_sk_secret_value_for_test",
        gateway=_StubGateway(gateway_metrics, upstream_available=upstream_available),
        inference_tunnel=_StubTunnel(running=tunnel_running),
    )


def test_build_live_telemetry_with_and_without_agent_metrics() -> None:
    from localcolab.protocol import GatewayMetricsSnapshot

    t0 = datetime(2026, 12, 13, 11, 0, 0, tzinfo=UTC)
    t_act = t0 + timedelta(minutes=2)
    t_now = t0 + timedelta(minutes=20)
    gw_metrics = GatewayMetricsSnapshot(
        total_requests=10,
        completed_requests=9,
        failed_requests=1,
        in_flight_requests=2,
        queued_requests=1,
        prompt_tokens=100,
        completion_tokens=200,
        total_tokens=300,
        generation_tokens_per_sec=42.5,
        avg_latency_ms=110.2,
        last_latency_ms=95.0,
        last_activity_at=t_act,
    )
    session = _make_active_session(gateway_metrics=gw_metrics)
    monitor = IdleMonitor(started_at=t0, warn_after_seconds=900.0)
    # Trigger warning after activity synced
    monitor.record_activity(t_act)
    warn = monitor.check(now=t_now)
    assert warn is not None

    agent_metrics = AgentMetricsPayload(
        gpu_name="Tesla T4",
        vram_total_mib=15360,
        vram_used_mib=6144,
        vram_free_mib=9216,
        vram_quality=MetricQuality.MEASURED,
        agent_healthy=True,
        llama_server_state="ready",
        llama_server_pid=999,
        llama_server_healthy=True,
        captured_at=t_now,
    )
    snap = build_live_telemetry(
        session,
        idle_monitor=monitor,
        agent_metrics=agent_metrics,
        local_pid=1234,
        warnings=["warn lc_sk_secret_value_for_test"],
        errors=[],
        now=t_now,
    )
    assert snap.gateway_pid == 1234
    assert snap.inference_tunnel_pid == 4444
    assert snap.connection_healthy is True
    assert snap.agent_healthy is True
    assert snap.llama_server_state == "ready"
    assert snap.vram_used_mib == 6144
    assert snap.vram_quality == MetricQuality.MEASURED
    assert snap.generation_tokens_per_sec == 42.5
    assert snap.generation_speed_quality == MetricQuality.MEASURED
    assert snap.idle_seconds == 1080.0
    assert snap.idle_warning_active is True
    assert snap.idle_warning_count == 1
    assert "lc_sk_secret_value_for_test" not in snap.recent_warnings[0]

    # Without agent_metrics or gateway speed -> readiness fallback, VRAM used UNAVAILABLE
    gw_no_speed = GatewayMetricsSnapshot(
        total_requests=1,
        completed_requests=1,
        generation_tokens_per_sec=None,
    )
    session2 = _make_active_session(
        gateway_metrics=gw_no_speed,
        tunnel_running=False,
        readiness_tps=31.0,
        readiness_label="estimated",
    )
    snap2 = build_live_telemetry(session2, idle_monitor=IdleMonitor(started_at=t0), now=t0)
    assert snap2.connection_healthy is False
    assert snap2.vram_total_mib == 15360
    assert snap2.vram_used_mib is None
    assert snap2.vram_quality == MetricQuality.UNAVAILABLE
    assert snap2.agent_healthy is None
    assert snap2.llama_server_state is None
    assert snap2.generation_tokens_per_sec == 31.0
    assert snap2.generation_speed_quality == MetricQuality.ESTIMATED


def test_build_and_format_status_snapshot_labels_staleness_and_redaction() -> None:
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)

    # 1. No active session + last record
    last_rec = SessionRecord(
        session_id="sess-old",
        colab_session_name="localcolab-old",
        model_input="org/model",
        auth_mode=AuthMode.OAUTH2,
        status=SessionStatus.FAILED,
        created_at=now,
        updated_at=now,
        last_error="Failed with lc_sk_leaked_key_12345",
    )
    idle_snap = build_status_snapshot(None, None, last_record=last_rec, now=now)
    assert idle_snap.has_active_session is False
    idle_text = format_status_snapshot(idle_snap)
    assert "No active LocalColab session." in idle_text
    assert "sess-old" in idle_text
    assert "lc_sk_leaked_key_12345" not in idle_text
    assert "[REDACTED]" in idle_text

    # 2. Mismatched telemetry session_id is ignored & missing metrics stay UNAVAILABLE
    active_rec = SessionRecord(
        session_id="sess-live",
        colab_session_name="localcolab-live",
        colab_endpoint="m-s-live",
        model_input="org/model",
        requested_gpu="T4",
        actual_gpu="T4",
        machine_shape="standard",
        local_port=8080,
        auth_mode=AuthMode.OAUTH2,
        status=SessionStatus.READY,
        created_at=now,
        updated_at=now,
        repo_id="org/model",
        selected_quant="Q4_K_M",
        selected_context=4096,
        parallel_slots=4,
        build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
        build_transfer_path=BuildTransferPath.GITHUB_RELEASE.value,
        vram_total_mib=15360,
    )
    wrong_telemetry = RuntimeTelemetrySnapshot(
        session_id="sess-other",
        captured_at=now,
        vram_used_mib=9999,
        vram_quality=MetricQuality.MEASURED,
    )
    snap_mismatched = build_status_snapshot(
        active_rec,
        ColabSessionInfo(
            name="localcolab-live",
            endpoint="m-s-live",
            hardware="T4",
            shape="standard",
            variant="GPU",
            status="RUNNING",
        ),
        wrong_telemetry,
        now=now,
    )
    assert snap_mismatched.vram_used.quality == MetricQuality.UNAVAILABLE
    assert snap_mismatched.vram_used.value is None
    assert snap_mismatched.telemetry_stale is False

    # 3. Matching stale telemetry triggers stale warning & renders all required labels
    stale_telemetry = RuntimeTelemetrySnapshot(
        session_id="sess-live",
        captured_at=now - timedelta(seconds=60),
        local_base_url="http://127.0.0.1:8080/v1",
        connection_healthy=True,
        connection_detail="Loopback active",
        agent_healthy=True,
        llama_server_state="ready",
        gpu_name="Tesla T4",
        vram_total_mib=15360,
        vram_used_mib=5120,
        vram_quality=MetricQuality.MEASURED,
        build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
        build_transfer_path=BuildTransferPath.GITHUB_RELEASE,
        in_flight_requests=1,
        queued_requests=0,
        total_requests=5,
        prompt_tokens=50,
        completion_tokens=120,
        total_tokens=170,
        generation_tokens_per_sec=45.6,
        generation_speed_quality=MetricQuality.MEASURED,
        avg_latency_ms=120.5,
        last_latency_ms=98.2,
        last_activity_at=now - timedelta(minutes=16),
        idle_seconds=960.0,
        idle_warning_active=True,
        idle_warning_count=1,
        recent_warnings=["custom_secret_token_999"],
        recent_errors=["minor err"],
    )
    snap_ok = build_status_snapshot(
        active_rec,
        ColabSessionInfo(
            name="localcolab-live",
            endpoint="m-s-live",
            hardware="T4",
            shape="standard",
            variant="GPU",
            status="RUNNING",
        ),
        stale_telemetry,
        now=now,
        stale_after_seconds=30.0,
    )
    assert snap_ok.telemetry_stale is True
    assert snap_ok.idle_warning is not None
    rendered = format_status_snapshot(snap_ok, extra_secrets=["custom_secret_token_999"])
    assert "custom_secret_token_999" not in rendered
    assert "[REDACTED]" in rendered

    for required_label in (
        "Active LocalColab session:",
        "VRAM used:",
        "Quantization:",
        "Context length:",
        "Parallel target:",
        "Running requests:",
        "Queued requests:",
        "Total requests:",
        "Token counts:",
        "Generation speed:",
        "Request latency:",
        "Local Base URL:",
        "Connection health:",
        "Agent health:",
        "llama-server health:",
        "Build transfer:",
        "Last activity:",
        "Idle duration:",
        "Warnings:",
        "Errors:",
    ):
        assert required_label in rendered
    assert "(measured)" in rendered
    assert "stale" in rendered.lower()
