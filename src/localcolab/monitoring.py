"""Phase 5 runtime monitoring, idle warnings, and status formatting."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from localcolab.errors import InvalidInputError
from localcolab.logging import redact_secrets
from localcolab.models import ColabSessionInfo, SessionRecord
from localcolab.protocol import (
    AgentMetricsPayload,
    BuildTransferPath,
    IdleWarningEvent,
    MetricQuality,
    MetricValue,
    RuntimeTelemetrySnapshot,
    StatusSnapshot,
)

if TYPE_CHECKING:
    from localcolab.serve_orchestrator import ActiveGatewaySession


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def format_duration(seconds: float) -> str:
    """Format a non-negative duration in seconds as e.g. '45s', '15m 20s', or '1h 5m'."""
    if not math.isfinite(seconds) or seconds <= 0.0:
        return "0s"

    total = int(seconds)
    if total < 60:
        return f"{total}s"

    if total < 3600:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"

    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if minutes:
        return f"{hours}h {minutes}m"
    if secs:
        return f"{hours}h {secs}s"
    return f"{hours}h"


class IdleMonitor:
    """Tracks session activity and emits non-terminating idle warnings."""

    def __init__(
        self,
        *,
        started_at: datetime | None = None,
        warn_after_seconds: float = 900.0,
        repeat_interval_seconds: float = 900.0,
    ) -> None:
        if not math.isfinite(warn_after_seconds) or warn_after_seconds <= 0.0:
            raise InvalidInputError(
                summary=f"Invalid warn_after_seconds {warn_after_seconds}; must be > 0.",
                suggested_fix="Provide a positive number of seconds.",
            )
        if not math.isfinite(repeat_interval_seconds) or repeat_interval_seconds <= 0.0:
            raise InvalidInputError(
                summary=f"Invalid repeat_interval_seconds {repeat_interval_seconds}; must be > 0.",
                suggested_fix="Provide a positive number of seconds.",
            )

        self._lock = threading.RLock()
        self._last_activity_at = _ensure_utc(started_at or datetime.now(UTC))
        self._warn_after_seconds = float(warn_after_seconds)
        self._repeat_interval_seconds = float(repeat_interval_seconds)
        self._warning_count = 0
        self._last_warned_at: datetime | None = None

    @property
    def last_activity_at(self) -> datetime:
        with self._lock:
            return self._last_activity_at

    @property
    def warn_after_seconds(self) -> float:
        return self._warn_after_seconds

    @property
    def repeat_interval_seconds(self) -> float:
        return self._repeat_interval_seconds

    @property
    def warning_count(self) -> int:
        with self._lock:
            return self._warning_count

    @property
    def last_warned_at(self) -> datetime | None:
        with self._lock:
            return self._last_warned_at

    def record_activity(self, at: datetime | None = None) -> None:
        """Record meaningful activity and reset idle warning state if newer."""
        ts = _ensure_utc(at or datetime.now(UTC))
        with self._lock:
            if ts > self._last_activity_at:
                self._last_activity_at = ts
                self._warning_count = 0
                self._last_warned_at = None

    def idle_seconds(self, now: datetime | None = None) -> float:
        """Return elapsed idle time in seconds."""
        current = _ensure_utc(now or datetime.now(UTC))
        with self._lock:
            return max(0.0, (current - self._last_activity_at).total_seconds())

    def check(self, now: datetime | None = None) -> IdleWarningEvent | None:
        """Emit an initial or repeated idle warning without ever stopping the session."""
        current = _ensure_utc(now or datetime.now(UTC))
        with self._lock:
            idle = max(0.0, (current - self._last_activity_at).total_seconds())
            if idle < self._warn_after_seconds:
                return None

            if self._last_warned_at is not None:
                since_warn = (current - self._last_warned_at).total_seconds()
                if since_warn < self._repeat_interval_seconds:
                    return None

            self._warning_count += 1
            self._last_warned_at = current
            duration_label = format_duration(idle)
            message = (
                f"Session has been idle for {duration_label}. "
                "LocalColab will NOT automatically stop the session; Colab resources and "
                "compute units may continue being consumed until you run `localcolab stop` "
                "or Colab ends the session."
            )
            return IdleWarningEvent(
                idle_seconds=idle,
                warning_count=self._warning_count,
                warned_at=current,
                message=message,
            )


def _readiness_speed_quality(label: str) -> MetricQuality:
    normalized = label.strip().lower()
    if normalized == MetricQuality.MEASURED.value:
        return MetricQuality.MEASURED
    if normalized == MetricQuality.ESTIMATED.value:
        return MetricQuality.ESTIMATED
    return MetricQuality.UNAVAILABLE


def build_live_telemetry(
    session: ActiveGatewaySession,
    *,
    idle_monitor: IdleMonitor,
    agent_metrics: AgentMetricsPayload | None = None,
    local_pid: int | None = None,
    warnings: Sequence[str] = (),
    errors: Sequence[str] = (),
    now: datetime | None = None,
) -> RuntimeTelemetrySnapshot:
    """Assemble a non-secret live `RuntimeTelemetrySnapshot` from gateway and Agent state."""
    current = _ensure_utc(now or datetime.now(UTC))
    p3 = session.outcome.phase3
    record = p3.provision.record
    runtime_info = p3.build_result.runtime_info
    readiness = session.outcome.readiness

    gw_metrics = session.gateway.get_metrics()
    if gw_metrics.last_activity_at is not None:
        idle_monitor.record_activity(gw_metrics.last_activity_at)

    tunnel_running = session.inference_tunnel.is_running()
    upstream_available = session.gateway.is_upstream_available
    connection_healthy = bool(tunnel_running and upstream_available)

    if connection_healthy:
        connection_detail: str | None = "Loopback gateway and SSH inference tunnel active."
    elif not tunnel_running:
        connection_detail = session.inference_tunnel.describe_disconnect()
    else:
        connection_detail = (
            gw_metrics.disconnect_reason or session.inference_tunnel.describe_disconnect()
        )

    raw_tunnel_pid = getattr(session.inference_tunnel, "pid", None)
    if not (isinstance(raw_tunnel_pid, int) and not isinstance(raw_tunnel_pid, bool)):
        forwarder = getattr(session.inference_tunnel, "forwarder", None)
        fwd_pid = getattr(forwarder, "pid", None) if forwarder is not None else None
        raw_tunnel_pid = (
            fwd_pid if (isinstance(fwd_pid, int) and not isinstance(fwd_pid, bool)) else None
        )

    if agent_metrics is not None:
        agent_healthy: bool | None = agent_metrics.agent_healthy
        llama_server_state: str | None = agent_metrics.llama_server_state
        gpu_name = agent_metrics.gpu_name or runtime_info.gpu_name
        vram_total_mib: int | None = (
            agent_metrics.vram_total_mib
            if agent_metrics.vram_total_mib is not None
            else runtime_info.vram_total_mib
        )
        vram_used_mib = agent_metrics.vram_used_mib
        vram_quality = agent_metrics.vram_quality
    else:
        agent_healthy = None
        llama_server_state = None
        gpu_name = runtime_info.gpu_name
        vram_total_mib = runtime_info.vram_total_mib
        vram_used_mib = None
        vram_quality = MetricQuality.UNAVAILABLE

    if gw_metrics.generation_tokens_per_sec is not None:
        gen_speed: float | None = gw_metrics.generation_tokens_per_sec
        gen_speed_quality = MetricQuality.MEASURED
    elif readiness.tokens_per_second is not None:
        gen_speed = readiness.tokens_per_second
        gen_speed_quality = _readiness_speed_quality(readiness.tokens_per_second_label)
    else:
        gen_speed = None
        gen_speed_quality = MetricQuality.UNAVAILABLE

    raw_tp = getattr(p3.build_result, "transfer_path", BuildTransferPath.SSH_LOOPBACK_UPLOAD)
    transfer_path = (
        raw_tp if isinstance(raw_tp, BuildTransferPath) else BuildTransferPath(str(raw_tp))
    )

    resolved_pid = (
        local_pid
        if local_pid is not None
        else (record.local_process_pid if record.local_process_pid is not None else os.getpid())
    )

    return RuntimeTelemetrySnapshot(
        session_id=record.session_id,
        captured_at=current,
        gateway_pid=resolved_pid,
        inference_tunnel_pid=raw_tunnel_pid,
        local_base_url=session.gateway.base_url,
        connection_healthy=connection_healthy,
        connection_detail=connection_detail,
        agent_healthy=agent_healthy,
        llama_server_state=llama_server_state,
        gpu_name=gpu_name,
        vram_total_mib=vram_total_mib,
        vram_used_mib=vram_used_mib,
        vram_quality=vram_quality,
        build_id=p3.build_result.entry.build_id,
        build_transfer_path=transfer_path,
        in_flight_requests=gw_metrics.in_flight_requests,
        queued_requests=gw_metrics.queued_requests,
        total_requests=gw_metrics.total_requests,
        completed_requests=gw_metrics.completed_requests,
        failed_requests=gw_metrics.failed_requests,
        prompt_tokens=gw_metrics.prompt_tokens,
        completion_tokens=gw_metrics.completion_tokens,
        total_tokens=gw_metrics.total_tokens,
        generation_tokens_per_sec=gen_speed,
        generation_speed_quality=gen_speed_quality,
        avg_latency_ms=gw_metrics.avg_latency_ms,
        last_latency_ms=gw_metrics.last_latency_ms,
        last_activity_at=idle_monitor.last_activity_at,
        idle_seconds=idle_monitor.idle_seconds(now=current),
        idle_warning_active=idle_monitor.warning_count > 0,
        idle_warning_count=idle_monitor.warning_count,
        last_idle_warning_at=idle_monitor.last_warned_at,
        recent_warnings=[redact_secrets(w) for w in warnings],
        recent_errors=[redact_secrets(e) for e in errors],
    )


def build_status_snapshot(
    record: SessionRecord | None,
    colab_info: ColabSessionInfo | None,
    telemetry: RuntimeTelemetrySnapshot | None = None,
    *,
    last_record: SessionRecord | None = None,
    now: datetime | None = None,
    stale_after_seconds: float = 30.0,
) -> StatusSnapshot:
    """Combine persisted session state, backend info, and telemetry with quality tags."""
    if record is None:
        last_summary: str | None = None
        last_error: str | None = None
        if last_record is not None:
            last_summary = (
                f"{last_record.session_id} ({last_record.colab_session_name}) — "
                f"status: {last_record.status.value}"
            )
            if last_record.last_error:
                last_error = redact_secrets(last_record.last_error)
        return StatusSnapshot(
            has_active_session=False,
            session_state="idle",
            last_session_summary=last_summary,
            last_session_error=last_error,
        )

    current = _ensure_utc(now or datetime.now(UTC))
    matched: RuntimeTelemetrySnapshot | None = (
        telemetry if telemetry is not None and telemetry.session_id == record.session_id else None
    )

    telemetry_stale = False
    if matched is not None:
        age_seconds = (current - _ensure_utc(matched.captured_at)).total_seconds()
        telemetry_stale = age_seconds > stale_after_seconds

    endpoint = (
        (colab_info.endpoint if colab_info else None) or record.colab_endpoint or "unavailable"
    )
    actual_gpu = (
        (colab_info.hardware if colab_info else None)
        or (matched.gpu_name if matched else None)
        or record.actual_gpu
        or "unavailable"
    )
    machine_shape = (
        (colab_info.shape if colab_info else None) or record.machine_shape or "unavailable"
    )
    backend_status = (
        (colab_info.status or "connected") if colab_info is not None else "not found on backend"
    )
    model_display = record.repo_id or record.model_input
    build_id = (matched.build_id if matched else None) or record.build_id
    build_transfer_path = (
        matched.build_transfer_path.value
        if matched is not None and matched.build_transfer_path is not None
        else (record.build_transfer_path or "unavailable")
    )
    local_base_url = (
        matched.local_base_url
        if matched is not None and matched.local_base_url
        else f"http://127.0.0.1:{record.local_port}/v1"
    )

    vram_total_val = (
        matched.vram_total_mib
        if matched is not None and matched.vram_total_mib is not None
        else record.vram_total_mib
    )
    vram_total = (
        MetricValue(value=vram_total_val, unit="MiB", quality=MetricQuality.MEASURED)
        if vram_total_val is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )

    if (
        matched is not None
        and matched.vram_used_mib is not None
        and matched.vram_quality != MetricQuality.UNAVAILABLE
    ):
        vram_used = MetricValue(
            value=matched.vram_used_mib,
            unit="MiB",
            quality=matched.vram_quality,
        )
    else:
        vram_used = MetricValue(quality=MetricQuality.UNAVAILABLE)

    quantization = (
        MetricValue(value=record.selected_quant, quality=MetricQuality.MEASURED)
        if record.selected_quant
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )
    context_length = (
        MetricValue(
            value=record.selected_context,
            unit="tokens",
            quality=MetricQuality.MEASURED,
        )
        if record.selected_context is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )
    parallel_target = (
        MetricValue(
            value=record.parallel_slots,
            unit="slots",
            quality=MetricQuality.MEASURED,
        )
        if record.parallel_slots is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )

    if matched is not None and matched.connection_healthy is not None:
        connection_health = MetricValue(
            value="healthy" if matched.connection_healthy else "disconnected",
            quality=MetricQuality.MEASURED,
            detail=matched.connection_detail,
        )
    else:
        connection_health = MetricValue(quality=MetricQuality.UNAVAILABLE)

    if matched is not None and matched.agent_healthy is not None:
        agent_health = MetricValue(
            value="healthy" if matched.agent_healthy else "unhealthy",
            quality=MetricQuality.MEASURED,
        )
    else:
        agent_health = MetricValue(quality=MetricQuality.UNAVAILABLE)

    if matched is not None and matched.llama_server_state is not None:
        llama_server_health = MetricValue(
            value=matched.llama_server_state,
            quality=MetricQuality.MEASURED,
        )
    else:
        llama_server_health = MetricValue(quality=MetricQuality.UNAVAILABLE)

    running_requests = (
        MetricValue(value=matched.in_flight_requests, quality=MetricQuality.MEASURED)
        if matched is not None and matched.in_flight_requests is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )
    queued_requests = (
        MetricValue(value=matched.queued_requests, quality=MetricQuality.MEASURED)
        if matched is not None and matched.queued_requests is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )
    total_requests = (
        MetricValue(value=matched.total_requests, quality=MetricQuality.MEASURED)
        if matched is not None and matched.total_requests is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )
    prompt_tokens = (
        MetricValue(
            value=matched.prompt_tokens,
            unit="tokens",
            quality=MetricQuality.MEASURED,
        )
        if matched is not None and matched.prompt_tokens is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )
    generated_tokens = (
        MetricValue(
            value=matched.completion_tokens,
            unit="tokens",
            quality=MetricQuality.MEASURED,
        )
        if matched is not None and matched.completion_tokens is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )

    if (
        matched is not None
        and matched.generation_tokens_per_sec is not None
        and matched.generation_speed_quality != MetricQuality.UNAVAILABLE
    ):
        generation_speed = MetricValue(
            value=round(matched.generation_tokens_per_sec, 2),
            unit="tok/s",
            quality=matched.generation_speed_quality,
        )
    elif record.readiness_speed_tok_s is not None:
        generation_speed = MetricValue(
            value=round(record.readiness_speed_tok_s, 2),
            unit="tok/s",
            quality=MetricQuality.MEASURED,
            detail="readiness",
        )
    else:
        generation_speed = MetricValue(quality=MetricQuality.UNAVAILABLE)

    if matched is not None and matched.avg_latency_ms is not None:
        avg_latency_ms = MetricValue(
            value=round(matched.avg_latency_ms, 1),
            unit="ms",
            quality=MetricQuality.MEASURED,
        )
    elif record.readiness_latency_ms is not None:
        avg_latency_ms = MetricValue(
            value=round(record.readiness_latency_ms, 1),
            unit="ms",
            quality=MetricQuality.MEASURED,
            detail="readiness",
        )
    else:
        avg_latency_ms = MetricValue(quality=MetricQuality.UNAVAILABLE)

    last_latency_ms = (
        MetricValue(
            value=round(matched.last_latency_ms, 1),
            unit="ms",
            quality=MetricQuality.MEASURED,
        )
        if matched is not None and matched.last_latency_ms is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )

    last_activity_at = (
        MetricValue(
            value=_ensure_utc(matched.last_activity_at).isoformat(),
            quality=MetricQuality.MEASURED,
        )
        if matched is not None and matched.last_activity_at is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )
    idle_duration = (
        MetricValue(
            value=format_duration(matched.idle_seconds),
            quality=MetricQuality.MEASURED,
        )
        if matched is not None and matched.idle_seconds is not None
        else MetricValue(quality=MetricQuality.UNAVAILABLE)
    )

    idle_warning: str | None = None
    if matched is not None and matched.idle_warning_active:
        idle_label = format_duration(matched.idle_seconds or 0.0)
        idle_warning = (
            f"Session idle for {idle_label}. LocalColab will NOT automatically stop this "
            "session; Colab resources may continue being consumed until `localcolab stop`."
        )

    warnings = list(matched.recent_warnings) if matched is not None else []
    if telemetry_stale:
        warnings.append(
            "Live telemetry snapshot is stale; values may not reflect current runtime state."
        )

    errors = list(matched.recent_errors) if matched is not None else []
    if record.last_error:
        safe_err = redact_secrets(record.last_error)
        if safe_err not in errors:
            errors.append(safe_err)

    return StatusSnapshot(
        has_active_session=True,
        session_state=record.status.value,
        session_id=record.session_id,
        colab_session_name=record.colab_session_name,
        colab_endpoint=endpoint,
        backend_status=backend_status,
        model=model_display,
        requested_gpu=record.requested_gpu or "auto",
        actual_gpu=actual_gpu,
        machine_shape=machine_shape,
        vram_total=vram_total,
        vram_used=vram_used,
        quantization=quantization,
        context_length=context_length,
        parallel_target=parallel_target,
        build_id=build_id,
        build_transfer_path=build_transfer_path,
        local_base_url=local_base_url,
        connection_health=connection_health,
        agent_health=agent_health,
        llama_server_health=llama_server_health,
        running_requests=running_requests,
        queued_requests=queued_requests,
        total_requests=total_requests,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        generation_speed=generation_speed,
        avg_latency_ms=avg_latency_ms,
        last_latency_ms=last_latency_ms,
        last_activity_at=last_activity_at,
        idle_duration=idle_duration,
        idle_warning=idle_warning,
        warnings=warnings,
        errors=errors,
        telemetry_stale=telemetry_stale,
    )


def format_status_snapshot(
    snapshot: StatusSnapshot,
    *,
    extra_secrets: Iterable[str] = (),
) -> str:
    """Format a `StatusSnapshot` into secret-redacted multi-section CLI output."""
    if not snapshot.has_active_session:
        lines = ["No active LocalColab session."]
        if snapshot.last_session_summary:
            lines.append(f"Last session: {snapshot.last_session_summary}")
        if snapshot.last_session_error:
            lines.append(f"Last error:   {snapshot.last_session_error}")
        return redact_secrets("\n".join(lines), extra_secrets=extra_secrets)

    if (
        snapshot.prompt_tokens.quality is not MetricQuality.UNAVAILABLE
        and snapshot.generated_tokens.quality is not MetricQuality.UNAVAILABLE
    ):
        token_counts_display = (
            f"prompt={snapshot.prompt_tokens.value}, "
            f"generated={snapshot.generated_tokens.value} "
            f"({snapshot.prompt_tokens.quality.value})"
        )
    else:
        token_counts_display = "unavailable"

    latency_parts: list[str] = []
    if snapshot.avg_latency_ms.quality is not MetricQuality.UNAVAILABLE:
        latency_parts.append(f"avg={snapshot.avg_latency_ms.format_display()}")
    if snapshot.last_latency_ms.quality is not MetricQuality.UNAVAILABLE:
        latency_parts.append(f"last={snapshot.last_latency_ms.format_display()}")
    latency_display = ", ".join(latency_parts) if latency_parts else "unavailable"

    lines = [
        "Active LocalColab session:",
        f"  State:             {snapshot.session_state}",
        f"  Session ID:        {snapshot.session_id or 'unavailable'}",
        f"  Colab session:     {snapshot.colab_session_name or 'unavailable'}",
        f"  Colab endpoint:    {snapshot.colab_endpoint}",
        f"  Backend status:    {snapshot.backend_status}",
        f"  Model:             {snapshot.model}",
        f"  Requested GPU:     {snapshot.requested_gpu}",
        f"  Actual GPU:        {snapshot.actual_gpu}",
        f"  Machine shape:     {snapshot.machine_shape}",
        f"  Local Base URL:    {snapshot.local_base_url}",
        f"  Build ID:          {snapshot.build_id or 'unavailable'}",
        f"  Build transfer:    {snapshot.build_transfer_path}",
        "",
        "Runtime & Serving Metrics:",
        f"  VRAM total:        {snapshot.vram_total.format_display()}",
        f"  VRAM used:         {snapshot.vram_used.format_display()}",
        f"  Quantization:      {snapshot.quantization.format_display()}",
        f"  Context length:    {snapshot.context_length.format_display()}",
        f"  Parallel target:   {snapshot.parallel_target.format_display()}",
        f"  Running requests:  {snapshot.running_requests.format_display()}",
        f"  Queued requests:   {snapshot.queued_requests.format_display()}",
        f"  Total requests:    {snapshot.total_requests.format_display()}",
        f"  Token counts:      {token_counts_display}",
        f"  Generation speed:  {snapshot.generation_speed.format_display()}",
        f"  Request latency:   {latency_display}",
        f"  Connection health: {snapshot.connection_health.format_display()}",
        f"  Agent health:      {snapshot.agent_health.format_display()}",
        f"  llama-server health: {snapshot.llama_server_health.format_display()}",
        f"  Last activity:     {snapshot.last_activity_at.format_display()}",
        f"  Idle duration:     {snapshot.idle_duration.format_display()}",
        "",
        "Warnings:",
    ]

    combined_warnings = list(snapshot.warnings)
    if snapshot.idle_warning and snapshot.idle_warning not in combined_warnings:
        combined_warnings.insert(0, snapshot.idle_warning)
    if combined_warnings:
        lines.extend(f"  - {warning}" for warning in combined_warnings)
    else:
        lines.append("  none")

    lines.append("")
    lines.append("Errors:")
    if snapshot.errors:
        lines.extend(f"  - {error}" for error in snapshot.errors)
    else:
        lines.append("  none")

    return redact_secrets("\n".join(lines), extra_secrets=extra_secrets)
