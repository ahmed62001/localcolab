"""Typer CLI surface for LocalColab."""

from __future__ import annotations

import inspect
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from localcolab import __version__
from localcolab.cache import BuildCacheStore
from localcolab.colab_cli import ColabCliAdapter, CommandTimeoutError
from localcolab.config import LocalColabConfig
from localcolab.errors import (
    CacheCorruptError,
    DriveUploadError,
    ErrorCategory,
    InvalidInputError,
    InvalidStateError,
    LocalColabError,
)
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import (
    SecretRegistry,
    configure_logging,
    follow_redacted_logs,
    read_combined_redacted_logs,
    redact_secrets,
    sanitize_control_chars,
    sanitize_terminal_text,
)
from localcolab.models import (
    AuthMode,
    ColabAdapterProtocol,
    ProvisionOutcome,
    SessionStoreProtocol,
    StopResult,
)
from localcolab.monitoring import (
    IdleMonitor,
    build_live_telemetry,
    build_status_snapshot,
    format_status_snapshot,
)
from localcolab.progress import StageProgressReporter
from localcolab.protocol import (
    BuildCacheStoreProtocol,
    BuildTransferMode,
    BuildTransferPath,
    CacheEntryMetadata,
    IdleWarningEvent,
    RestartDiff,
)
from localcolab.serve_orchestrator import (
    ActiveGatewaySession,
    Phase3ServeOutcome,
    ServeOrchestrator,
)
from localcolab.state import SessionStore

ROOT_HELP = (
    "LocalColab: Linux CLI and full-screen TUI for serving Hugging Face GGUF models on Google "
    "Colab via private local loopback access.\n\n"
    "Interactive mode: run `localcolab` on a TTY (or `localcolab tui`) to open the full TUI "
    "with always-visible commands, or `localcolab shell --plain` for the plain line shell.\n\n"
    "Independent project; not an official Google product or endorsed by Google.\n"
    "License: MIT License.\n"
    "For personal interactive use only. Review current Google Colab Terms of Service before use."
)

app = typer.Typer(
    name="localcolab",
    help=ROOT_HELP,
    add_completion=False,
)

cache_app = typer.Typer(
    name="cache",
    help="Inspect and manage cached llama.cpp builds.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(cache_app, name="cache")


@dataclass
class _CliOptions:
    """Global CLI options parsed by the root Typer callback."""

    auth_mode: AuthMode = AuthMode.OAUTH2
    colab_config: Path | None = None
    verbose: bool = False
    runtime: CliRuntime | None = None


@dataclass
class CliRuntime:
    """Dependency-injected runtime container for CLI commands."""

    config: LocalColabConfig
    registry: SecretRegistry
    logger: logging.Logger
    store: SessionStoreProtocol
    adapter: ColabAdapterProtocol
    lifecycle: SessionLifecycle
    verbose: bool = False
    cache_store: BuildCacheStoreProtocol = field(default=None)  # type: ignore[assignment]
    serve_orchestrator: ServeOrchestrator | None = None
    gateway_enabled: bool = False
    wait_for_shutdown: Callable[[ActiveGatewaySession, threading.Event], None] | None = None
    follow_max_polls: int | None = None

    def __post_init__(self) -> None:
        if self.cache_store is None:
            self.cache_store = BuildCacheStore(self.config.cache_dir)


def build_runtime(
    auth_mode: AuthMode = AuthMode.OAUTH2,
    colab_config: Path | None = None,
    verbose: bool = False,
) -> CliRuntime:
    """Construct the live LocalColab runtime from environment and CLI options."""
    config = LocalColabConfig.from_env(
        auth_mode=auth_mode,
        colab_config_path=colab_config,
    )
    registry = SecretRegistry()
    logger = configure_logging(
        config.log_dir,
        verbose=verbose,
        registry=registry,
    )
    store = SessionStore(config.state_dir, secret_registry=registry)
    adapter = ColabCliAdapter(
        binary_path=config.colab_cli_path,
        auth_mode=config.auth_mode,
        colab_config_path=config.colab_config_path,
        min_version=config.min_colab_cli_version,
        registry=registry,
    )
    lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)
    cache_store = BuildCacheStore(config.cache_dir)
    serve_orchestrator = ServeOrchestrator(
        store=store,
        adapter=adapter,
        lifecycle=lifecycle,
        cache_store=cache_store,
        registry=registry,
        logger=logger,
        staging_dir=config.cache_dir / "staging",
        remote_log_file=config.remote_log_file,
    )
    return CliRuntime(
        config=config,
        registry=registry,
        logger=logger,
        store=store,
        adapter=adapter,
        lifecycle=lifecycle,
        cache_store=cache_store,
        serve_orchestrator=serve_orchestrator,
        gateway_enabled=True,
        verbose=verbose,
    )


def _get_options(ctx: typer.Context) -> _CliOptions:
    """Retrieve global CLI options from the Typer context."""
    if isinstance(ctx.obj, _CliOptions):
        return ctx.obj
    opts = _CliOptions()
    ctx.obj = opts
    return opts


def _get_runtime(ctx: typer.Context) -> CliRuntime:
    """Lazily construct and cache the CliRuntime on the Typer context."""
    opts = _get_options(ctx)
    if opts.runtime is None:
        opts.runtime = build_runtime(
            auth_mode=opts.auth_mode,
            colab_config=opts.colab_config,
            verbose=opts.verbose,
        )
    return opts.runtime


def _redact_single_exception(
    exc: BaseException,
    *,
    extra_secrets: tuple[str, ...],
) -> None:
    """Redact registered and pattern-matched secrets in-place on an exception object."""
    if isinstance(exc, LocalColabError):
        exc.summary = redact_secrets(exc.summary, extra_secrets=extra_secrets)
        if exc.cause is not None:
            exc.cause = redact_secrets(exc.cause, extra_secrets=extra_secrets)
        if exc.recovery_attempted is not None:
            exc.recovery_attempted = redact_secrets(
                exc.recovery_attempted,
                extra_secrets=extra_secrets,
            )
        exc.suggested_fix = redact_secrets(exc.suggested_fix, extra_secrets=extra_secrets)

    if isinstance(exc, OSError):
        if isinstance(exc.strerror, str):
            exc.strerror = redact_secrets(exc.strerror, extra_secrets=extra_secrets)
        if isinstance(exc.filename, str):
            exc.filename = redact_secrets(exc.filename, extra_secrets=extra_secrets)
        if isinstance(exc.filename2, str):
            exc.filename2 = redact_secrets(exc.filename2, extra_secrets=extra_secrets)

    if isinstance(exc, CommandTimeoutError):
        exc.stdout = redact_secrets(exc.stdout, extra_secrets=extra_secrets)
        exc.stderr = redact_secrets(exc.stderr, extra_secrets=extra_secrets)

    if exc.args:
        exc.args = tuple(
            redact_secrets(arg, extra_secrets=extra_secrets) if isinstance(arg, str) else arg
            for arg in exc.args
        )

    notes = getattr(exc, "__notes__", None)
    if isinstance(notes, list):
        exc.__notes__ = [
            redact_secrets(note, extra_secrets=extra_secrets) if isinstance(note, str) else note
            for note in notes
        ]


def _redact_exception_chain(
    exc: BaseException,
    *,
    extra_secrets: tuple[str, ...],
    visited: set[int] | None = None,
) -> None:
    """Walk an exception and its `__cause__`/`__context__` chain, redacting secrets."""
    if visited is None:
        visited = set()
    exc_id = id(exc)
    if exc_id in visited:
        return
    visited.add(exc_id)

    _redact_single_exception(exc, extra_secrets=extra_secrets)
    if exc.__cause__ is not None:
        _redact_exception_chain(exc.__cause__, extra_secrets=extra_secrets, visited=visited)
    if exc.__context__ is not None:
        _redact_exception_chain(exc.__context__, extra_secrets=extra_secrets, visited=visited)
    if isinstance(exc, BaseExceptionGroup):
        for sub_exc in exc.exceptions:
            _redact_exception_chain(sub_exc, extra_secrets=extra_secrets, visited=visited)


def _sanitize_exception_for_verbose(
    exc: BaseException,
    *,
    extra_secrets: tuple[str, ...],
) -> BaseException:
    """Redact exception chains and rebuild `BaseExceptionGroup`s whose `.message` has secrets."""
    _redact_exception_chain(exc, extra_secrets=extra_secrets)
    if isinstance(exc, BaseExceptionGroup):
        sanitized_subs = [
            _sanitize_exception_for_verbose(sub, extra_secrets=extra_secrets)
            for sub in exc.exceptions
        ]
        safe_msg = redact_secrets(exc.message, extra_secrets=extra_secrets)
        if safe_msg != exc.message or any(
            new is not old for new, old in zip(sanitized_subs, exc.exceptions, strict=True)
        ):
            exc_subs = [sub for sub in sanitized_subs if isinstance(sub, Exception)]
            rebuilt: BaseException
            if isinstance(exc, ExceptionGroup) and len(exc_subs) == len(sanitized_subs):
                rebuilt = ExceptionGroup(safe_msg, exc_subs)
            else:
                rebuilt = BaseExceptionGroup(safe_msg, sanitized_subs)
            rebuilt.__cause__ = exc.__cause__
            rebuilt.__context__ = exc.__context__
            rebuilt.__traceback__ = exc.__traceback__
            notes = getattr(exc, "__notes__", None)
            if isinstance(notes, list):
                rebuilt.__notes__ = [
                    redact_secrets(n, extra_secrets=extra_secrets) if isinstance(n, str) else n
                    for n in notes
                ]
            return rebuilt
    return exc


def _handle_error(
    exc: Exception,
    *,
    runtime: CliRuntime | None,
    verbose: bool,
    runtime_may_be_active: bool | None = None,
) -> NoReturn:
    """Format and emit structured user-facing errors without raw tracebacks."""
    if isinstance(exc, typer.Exit):
        raise exc
    extra_secrets = runtime.registry.values() if runtime is not None else ()
    if verbose:
        sanitized = _sanitize_exception_for_verbose(exc, extra_secrets=extra_secrets)
        raise sanitized

    if isinstance(exc, LocalColabError):
        err = exc
    else:
        if runtime_may_be_active is None:
            active_exists = False
            if runtime is not None:
                try:
                    active_exists = runtime.store.get_active() is not None
                except Exception:
                    active_exists = False
            effective_active = active_exists
        else:
            effective_active = runtime_may_be_active
        err = LocalColabError(
            category=ErrorCategory.INTERNAL_ERROR,
            summary="An unexpected internal error occurred.",
            cause=str(exc) or exc.__class__.__name__,
            suggested_fix=(
                "Re-run with `--verbose` to inspect the traceback and check `localcolab logs`."
            ),
            runtime_may_be_active=effective_active,
        )

    formatted = redact_secrets(err.format_user_message(), extra_secrets=extra_secrets)
    typer.echo(sanitize_terminal_text(formatted), err=True)
    raise typer.Exit(code=err.exit_code) from None


def _render_session_summary(
    outcome: ProvisionOutcome,
    *,
    heading: str,
    emit: Callable[[str], None] = typer.echo,
) -> None:
    """Print a structured Phase 1 session summary."""
    rec = outcome.record
    info = outcome.colab_info
    emit(sanitize_control_chars(heading))
    emit(f"  Session ID:        {sanitize_control_chars(rec.session_id)}")
    emit(f"  Colab session:     {sanitize_control_chars(rec.colab_session_name)}")
    endpoint = rec.colab_endpoint or info.endpoint or ""
    emit(f"  Colab endpoint:    {sanitize_control_chars(endpoint)}")
    emit(f"  Model:             {sanitize_control_chars(rec.model_input)}")
    emit(f"  Requested GPU:     {sanitize_control_chars(rec.requested_gpu or 'auto')}")
    emit(f"  Actual GPU:        {sanitize_control_chars(rec.actual_gpu or info.hardware or '')}")
    emit(f"  Machine shape:     {sanitize_control_chars(rec.machine_shape or info.shape or '')}")
    emit(f"  Local port target: 127.0.0.1:{rec.local_port}")
    for note in outcome.notes:
        emit(f"  Note:              {sanitize_control_chars(note)}")


_ALLOWED_LOG_SOURCES = frozenset({"all", "cli", "agent", "llama-server"})


def _extract_transfer_path(build_result: Any) -> BuildTransferPath:
    raw_tp = getattr(build_result, "transfer_path", BuildTransferPath.SSH_LOOPBACK_UPLOAD)
    if isinstance(raw_tp, BuildTransferPath):
        return raw_tp
    return BuildTransferPath(str(raw_tp))


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if kwarg in sig.parameters:
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())


def _parse_build_transfer_mode(raw: str | BuildTransferMode) -> BuildTransferMode:
    if isinstance(raw, BuildTransferMode):
        return raw
    normalized = raw.strip().lower().replace("-", "_")
    try:
        return BuildTransferMode(normalized)
    except ValueError as exc:
        raise typer.BadParameter(
            f"Unsupported build transfer mode '{raw}'. Choose auto, github-release, or ssh-upload."
        ) from exc


def _render_stop_report(
    result: StopResult,
    *,
    emit: Callable[[str], None] = typer.echo,
) -> None:
    """Print structured Phase 5 cleanup report for a stopped session."""
    emit(f"Stopped LocalColab session `{sanitize_control_chars(result.session_name)}`:")
    local_access = "yes" if result.local_access_closed else "no"
    if result.terminated_local_pids:
        pids_str = ", ".join(str(pid) for pid in result.terminated_local_pids)
        local_access = f"{local_access} (terminated PIDs: {pids_str})"
    emit(f"  Local access closed: {local_access}")
    remote_release = "confirmed (Colab runtime released)" if result.confirmed else "not confirmed"
    emit(f"  Remote release:      {remote_release}")
    if result.orphan_check_performed:
        orphan_status = (
            "0 orphaned local processes"
            if not result.orphaned_pids
            else f"warning: remaining PID(s) {result.orphaned_pids}"
        )
        emit(f"  Orphan check:        {orphan_status}")
    state_cleared = "yes" if result.confirmed else "no (marked cleanup_unknown)"
    emit(f"  State cleared:       {state_cleared}")
    if result.next_action:
        emit(f"  Next action:         {sanitize_control_chars(result.next_action)}")
    if result.message:
        emit(sanitize_control_chars(result.message))


def _render_restart_diff(
    diff: RestartDiff,
    *,
    emit: Callable[[str], None] = typer.echo,
) -> None:
    """Print structured Phase 5 restart comparison and build cache reuse summary."""
    emit("")
    emit("Restart summary:")
    emit(
        f"  Previous session:  {sanitize_control_chars(diff.previous_session_id)} "
        f"(status: {sanitize_control_chars(diff.previous_status)})"
    )
    if diff.was_disconnected:
        emit(
            "  Runtime notice:    Previous session was disconnected; provisioned a fresh "
            "Colab runtime instead of claiming recovery of the lost runtime."
        )
    if diff.gpu_changed:
        prev_gpu = sanitize_control_chars(diff.previous_gpu or "unknown")
        new_gpu = sanitize_control_chars(diff.new_gpu or "unknown")
        emit(f"  GPU change:        {prev_gpu} -> {new_gpu}")
    else:
        gpu_label = sanitize_control_chars(diff.new_gpu or diff.previous_gpu or "auto")
        emit(f"  GPU:               unchanged ({gpu_label})")
    if diff.quant_changed:
        prev_q = sanitize_control_chars(diff.previous_quant or "unknown")
        new_q = sanitize_control_chars(diff.new_quant or "unknown")
        emit(f"  Quantization:      {prev_q} -> {new_q}")
    if diff.context_changed:
        emit(f"  Context length:    {diff.previous_context} -> {diff.new_context}")
    if diff.parallel_changed:
        emit(f"  Parallel target:   {diff.previous_parallel} -> {diff.new_parallel}")
    cache_label = "reused cached build" if diff.build_reused_cache else "prepared fresh build"
    emit(f"  Build cache:       {cache_label}")
    if diff.build_transfer_path is not None:
        emit(f"  Build transfer:    {diff.build_transfer_path.value}")
    for note in diff.notes:
        emit(f"  Note:              {sanitize_control_chars(note)}")


def _render_phase3_summary(
    outcome: Phase3ServeOutcome,
    *,
    emit: Callable[[str], None] = typer.echo,
) -> None:
    """Print structured Phase 3 serving, selection, and build summary."""
    rec = outcome.provision.record
    info = outcome.provision.colab_info
    srv = outcome.server_status
    active_cfg = srv.active_config
    effective_ctx = (
        active_cfg.context_length if active_cfg is not None else outcome.selection.context_length
    )
    effective_parallel = (
        active_cfg.parallel_slots if active_cfg is not None else outcome.selection.parallel_slots
    )
    effective_kv = (
        active_cfg.cache_type_k.value
        if active_cfg is not None
        else outcome.selection.cache_type_k.value
    )
    tool_status = "unavailable"
    if srv.tool_calling is not None and srv.tool_calling.attempted:
        tool_status = "supported" if srv.tool_calling.supported else "warning (basic chat active)"
    build_source = "cached" if outcome.build_result.reused_cache else "built in Colab"
    transfer_path = _extract_transfer_path(outcome.build_result)

    emit("LocalColab session ready inside Colab (Phase 3):")
    emit(f"  Session ID:        {sanitize_control_chars(rec.session_id)}")
    emit(f"  Colab session:     {sanitize_control_chars(rec.colab_session_name)}")
    ep = rec.colab_endpoint or info.endpoint or ""
    emit(f"  Colab endpoint:    {sanitize_control_chars(ep)}")
    emit(f"  Model:             {sanitize_control_chars(outcome.descriptor.repo_id)}")
    emit(f"  Quantization:      {sanitize_control_chars(outcome.selection.variant.quant_name)}")
    req_gpu = rec.requested_gpu or outcome.gpu_plan.preferred_gpu or ""
    emit(f"  Requested GPU:     {sanitize_control_chars(req_gpu)}")
    act_gpu = rec.actual_gpu or info.hardware or ""
    emit(f"  Actual GPU:        {sanitize_control_chars(act_gpu)}")
    emit(
        f"  llama.cpp build:   {sanitize_control_chars(outcome.build_result.entry.build_id)} "
        f"({build_source})"
    )
    emit(f"  Build transfer:    {transfer_path.value}")
    emit(f"  Context length:    {effective_ctx}")
    emit(f"  Parallel target:   {effective_parallel}")
    emit(f"  KV cache:          {effective_kv}")
    emit(f"  Tool calling:      {tool_status}")
    emit(f"  Local port target: 127.0.0.1:{rec.local_port}")
    for note in outcome.notes:
        emit(f"  Note:              {sanitize_control_chars(note)}")


def _render_phase4_summary(
    session: ActiveGatewaySession,
    *,
    emit: Callable[[str], None] = typer.echo,
) -> None:
    """Print Spec Section 1 / Section 9 startup summary for the local API gateway."""
    outcome = session.outcome
    p3 = outcome.phase3
    rec = p3.provision.record
    info = p3.provision.colab_info
    srv = p3.server_status
    active_cfg = srv.active_config
    effective_ctx = (
        active_cfg.context_length if active_cfg is not None else p3.selection.context_length
    )
    effective_parallel = (
        active_cfg.parallel_slots if active_cfg is not None else p3.selection.parallel_slots
    )
    effective_kv = (
        active_cfg.cache_type_k.value if active_cfg is not None else p3.selection.cache_type_k.value
    )
    actual_gpu = rec.actual_gpu or info.hardware
    requested_gpu = rec.requested_gpu or p3.gpu_plan.preferred_gpu
    build_id = p3.build_result.entry.build_id
    build_source = "cached" if p3.build_result.reused_cache else "built in Colab"
    transfer_path = _extract_transfer_path(p3.build_result)
    tool_status = (
        "supported" if outcome.readiness.tool_calling_supported else "warning (basic chat active)"
    )

    emit("LocalColab OpenAI-compatible API gateway ready:")
    emit(f"  Base URL:          {sanitize_control_chars(outcome.base_url)}")
    emit(
        f"  API key:           {sanitize_control_chars(session.api_key)} "
        "(displayed once for this session; never logged or saved)"
    )
    emit(f"  Model:             {sanitize_control_chars(p3.descriptor.repo_id)}")
    emit(f"  Quantization:      {sanitize_control_chars(p3.selection.variant.quant_name)}")
    emit(
        f"  GPU:               {sanitize_control_chars(actual_gpu or '')} "
        f"(requested: {sanitize_control_chars(requested_gpu or '')})"
    )
    emit(f"  Context:           {effective_ctx}")
    emit(f"  Parallel target:   {effective_parallel}")
    emit(f"  KV cache:          {effective_kv}")
    emit(
        f"  Queue / admission: max queue {outcome.max_queue_size}, "
        f"cap {outcome.admission_rate_per_sec:g} req/s"
    )
    emit(f"  llama.cpp build:   {sanitize_control_chars(build_id)} ({build_source})")
    emit(f"  Build transfer:    {transfer_path.value}")
    emit(f"  Tool calling:      {tool_status}")
    if outcome.port_fallback_used:
        emit(
            f"  Port fallback:     Preferred port {outcome.preferred_port} was unavailable; "
            f"selected local port {outcome.local_port}."
        )

    emit("")
    emit("Readiness checks:")
    for item in outcome.readiness.checks:
        status_tag = "PASS" if item.passed else ("WARN" if not item.blocking else "FAIL")
        emit(
            f"  [{status_tag}] {sanitize_control_chars(item.name)}: "
            f"{sanitize_control_chars(item.detail)}"
        )

    if outcome.readiness.tokens_per_second is not None:
        speed_display = (
            f"{outcome.readiness.tokens_per_second:.1f} tok/s "
            f"({sanitize_control_chars(outcome.readiness.tokens_per_second_label)})"
        )
    else:
        speed_display = sanitize_control_chars(outcome.readiness.tokens_per_second_label)
    latency_display = (
        f"{outcome.readiness.chat_latency_ms:.1f} ms"
        if outcome.readiness.chat_latency_ms is not None
        else "unavailable"
    )
    streaming_display = "verified" if outcome.readiness.streaming_verified else "unverified"
    emit(f"  Response speed:    {speed_display}")
    emit(f"  Chat latency:      {latency_display}")
    emit(f"  Streaming:         {streaming_display}")
    for warning in outcome.readiness.warnings:
        emit(f"  Warning:           {sanitize_control_chars(warning)}")
    for note in outcome.notes:
        emit(f"  Note:              {sanitize_control_chars(note)}")


def _default_wait_for_shutdown(
    session: ActiveGatewaySession,
    stop_event: threading.Event,
    *,
    idle_monitor: IdleMonitor | None = None,
    store: SessionStoreProtocol | None = None,
    logger: logging.Logger | None = None,
    telemetry_interval: float = 2.0,
    on_warning: Callable[[IdleWarningEvent], None] | None = None,
    on_disconnect: Callable[[str], None] | None = None,
) -> None:
    """Monitor gateway/tunnel health, idle warnings, and telemetry until `stop_event` is set."""
    disconnect_announced = False
    effective_monitor = idle_monitor or session.idle_monitor
    effective_logger = logger or session.logger
    last_telemetry_at: float | None = None
    wait_step = min(0.5, max(0.05, telemetry_interval))

    while not stop_event.is_set():
        if not session.check_connection() and not disconnect_announced:
            disconnect_announced = True
            reason = (
                session.gateway.get_metrics().disconnect_reason
                or session.inference_tunnel.describe_disconnect()
                or "unknown"
            )
            disconnect_msg = (
                f"Local API unavailable: {sanitize_control_chars(reason)} "
                "Run `localcolab restart` to start a new session or `localcolab stop` to clean up."
            )
            if on_disconnect is not None:
                on_disconnect(disconnect_msg)
            else:
                typer.echo(disconnect_msg, err=True)

        gw_metrics = session.gateway.get_metrics()
        if idle_monitor is not None:
            if gw_metrics.last_activity_at is not None:
                idle_monitor.record_activity(gw_metrics.last_activity_at)
            warning_event = idle_monitor.check()
            if warning_event is not None:
                if effective_logger is not None:
                    effective_logger.warning("%s", warning_event.message)
                if on_warning is not None:
                    on_warning(warning_event)
                else:
                    typer.echo(
                        f"Warning: {sanitize_control_chars(warning_event.message)}", err=True
                    )

        now_mono = time.monotonic()
        if (
            store is not None
            and hasattr(store, "save_telemetry")
            and (last_telemetry_at is None or (now_mono - last_telemetry_at) >= telemetry_interval)
        ):
            if effective_monitor is None:
                effective_monitor = IdleMonitor()
            try:
                snapshot = build_live_telemetry(
                    session,
                    idle_monitor=effective_monitor,
                    warnings=session.outcome.readiness.warnings,
                )
                store.save_telemetry(snapshot)  # type: ignore[attr-defined]
            except Exception as exc:
                if effective_logger is not None:
                    effective_logger.debug("Ignoring error saving live telemetry: %s", exc)
            last_telemetry_at = now_mono

        stop_event.wait(timeout=wait_step)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"localcolab {__version__}")
        raise typer.Exit(code=0)


def _is_interactive_tty() -> bool:
    """Return True when both stdin and stdout are attached to an interactive TTY."""
    in_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    out_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    return in_tty and out_tty


def _launch_tui(opts: _CliOptions) -> int:
    from localcolab.tui import launch_tui

    return launch_tui(
        auth_mode=opts.auth_mode,
        colab_config=opts.colab_config,
        verbose=opts.verbose,
        runtime=opts.runtime,
    )


def _launch_shell(opts: _CliOptions) -> int:
    from localcolab.shell import InteractiveShell

    shell = InteractiveShell(
        auth_mode=opts.auth_mode,
        colab_config=opts.colab_config,
        verbose=opts.verbose,
        runtime=opts.runtime,
    )
    return shell.run()


@app.callback(invoke_without_command=True)
def root_callback(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show LocalColab version and exit.",
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "--debug",
            help="Enable verbose logging and show raw tracebacks on error.",
        ),
    ] = False,
    auth: Annotated[
        AuthMode,
        typer.Option(
            "--auth",
            help="Official google-colab-cli authentication mode (oauth2 or adc).",
        ),
    ] = AuthMode.OAUTH2,
    colab_config: Annotated[
        Path | None,
        typer.Option(
            "--colab-config",
            help="Optional path to a custom google-colab-cli config file.",
        ),
    ] = None,
) -> None:
    """LocalColab root CLI callback."""
    _ = version
    existing_runtime = ctx.obj.runtime if isinstance(ctx.obj, _CliOptions) else None
    opts = _CliOptions(
        auth_mode=auth,
        colab_config=colab_config,
        verbose=verbose,
        runtime=existing_runtime,
    )
    ctx.obj = opts
    if ctx.invoked_subcommand is None:
        if _is_interactive_tty():
            raise typer.Exit(code=_launch_tui(opts))
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0)


@app.command("tui")
def tui_command(ctx: typer.Context) -> None:
    """Start the interactive LocalColab TUI with always-visible commands."""
    opts = _get_options(ctx)
    raise typer.Exit(code=_launch_tui(opts))


@app.command("shell")
def shell_command(
    ctx: typer.Context,
    plain: Annotated[
        bool,
        typer.Option(
            "--plain",
            help="Force the plain line-oriented shell instead of the TUI.",
        ),
    ] = False,
) -> None:
    """Start the plain line-oriented LocalColab command shell."""
    _ = plain
    opts = _get_options(ctx)
    raise typer.Exit(code=_launch_shell(opts))


def _run_gateway_lifecycle(
    runtime: CliRuntime,
    *,
    verbose: bool,
    start_session: Callable[[], tuple[ActiveGatewaySession, RestartDiff | None]],
) -> None:
    """Run a Phase 4 gateway session with SIGINT/SIGTERM handlers, idle monitoring, and cleanup."""
    phase4_session: ActiveGatewaySession | None = None
    setup_complete = threading.Event()
    stop_event = threading.Event()
    installed_handlers = False
    prev_sigint: Any = None
    prev_sigterm: Any = None

    def _on_signal(signum: int, _frame: Any) -> None:
        stop_event.set()
        if not setup_complete.is_set():
            sig_name = signal.Signals(signum).name
            raise LocalColabError(
                category=ErrorCategory.RUNTIME_DISCONNECT,
                summary="Session startup interrupted by signal.",
                cause=f"Received {sig_name} before session startup completed.",
                suggested_fix="Verify no Colab runtime remains active with `colab sessions`.",
                runtime_may_be_active=True,
            )

    unhandled_exc: Exception | None = None
    cleanup_failed = False
    try:
        try:
            if threading.current_thread() is threading.main_thread():
                prev_sigint = signal.signal(signal.SIGINT, _on_signal)
                prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
                installed_handlers = True

            phase4_session, restart_diff = start_session()
            setup_complete.set()
            _render_phase4_summary(phase4_session)
            if restart_diff is not None:
                _render_restart_diff(restart_diff)
            typer.echo("")
            typer.echo(
                "Gateway running. Press Ctrl+C (SIGINT/SIGTERM) to shut down the local "
                "gateway and release the Colab runtime."
            )
            idle_monitor = IdleMonitor(
                warn_after_seconds=runtime.config.idle_warning_after_seconds,
                repeat_interval_seconds=runtime.config.idle_warning_repeat_seconds,
            )
            if runtime.wait_for_shutdown is not None:
                runtime.wait_for_shutdown(phase4_session, stop_event)
            else:
                _default_wait_for_shutdown(
                    phase4_session,
                    stop_event,
                    idle_monitor=idle_monitor,
                    store=runtime.store,
                    logger=runtime.logger,
                )
        except typer.Exit:
            raise
        except Exception as exc:
            unhandled_exc = exc
    finally:
        if installed_handlers:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if phase4_session is not None:
            # Always close local gateway/tunnel so no threads or sockets leak, even when
            # an injected test wait_for_shutdown returns without setting stop_event.
            phase4_session.close()
            should_stop_remote = (
                stop_event.is_set() or unhandled_exc is not None
            ) and runtime.store.get_active() is not None
            if should_stop_remote:
                try:
                    stop_result = runtime.lifecycle.stop_session()
                    if unhandled_exc is not None and isinstance(unhandled_exc, LocalColabError):
                        unhandled_exc.runtime_may_be_active = not stop_result.confirmed
                        if not unhandled_exc.recovery_attempted:
                            unhandled_exc.recovery_attempted = (
                                f"Attempted automatic stop of '{stop_result.session_name}': "
                                f"{stop_result.message}"
                            )
                    if unhandled_exc is None:
                        _render_stop_report(stop_result)
                except Exception as cleanup_exc:
                    if unhandled_exc is None:
                        _handle_error(cleanup_exc, runtime=runtime, verbose=verbose)
                    cleanup_failed = True
                    runtime.logger.warning(
                        "Failed to stop Colab runtime during abnormal shutdown: %s",
                        cleanup_exc,
                    )
                    if isinstance(unhandled_exc, LocalColabError):
                        unhandled_exc.runtime_may_be_active = True
                        if not unhandled_exc.recovery_attempted:
                            unhandled_exc.recovery_attempted = (
                                f"Attempted automatic runtime stop on error, which failed: "
                                f"{cleanup_exc}"
                            )
    if unhandled_exc is not None:
        _handle_error(
            unhandled_exc,
            runtime=runtime,
            verbose=verbose,
            runtime_may_be_active=True if cleanup_failed else None,
        )


@app.command("run")
def run_command(
    ctx: typer.Context,
    model_url: Annotated[
        str,
        typer.Argument(help="Hugging Face GGUF model URL or repository identifier."),
    ],
    gpu: Annotated[
        str | None,
        typer.Option(
            "--gpu",
            help="Requested Colab GPU tier (T4, L4, G4, A100, H100).",
        ),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option(
            "--port",
            min=1,
            max=65535,
            help=(
                "Target local loopback port (127.0.0.1) for the OpenAI-compatible gateway "
                "(defaults to LOCALCOLAB_DEFAULT_PORT or 8080)."
            ),
        ),
    ] = None,
    hf_token_env: Annotated[
        str | None,
        typer.Option(
            "--hf-token-env",
            help=(
                "Environment variable name holding a Hugging Face token (value is never persisted)."
            ),
        ),
    ] = None,
    build_transfer: Annotated[
        BuildTransferMode,
        typer.Option(
            "--build-transfer",
            parser=_parse_build_transfer_mode,
            help=(
                "llama.cpp build transfer mode: auto (prefer pinned GitHub Release then "
                "cache/SSH), github-release (pinned release only; no silent fallback), or "
                "ssh-upload (local cache or in-Colab build via SSH only)."
            ),
        ),
    ] = BuildTransferMode.AUTO,
    skip_model_check: Annotated[
        bool,
        typer.Option(
            "--skip-model-check",
            help=(
                "Bypass Hugging Face model type and VRAM preflight validation "
                "(useful when local HF metadata lookup is unavailable)."
            ),
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Automatically confirm borderline VRAM fit warnings without prompting.",
        ),
    ] = False,
) -> None:
    """Provision a Colab GPU runtime and prepare a LocalColab session."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    phase3_outcome: Phase3ServeOutcome | None = None
    phase1_outcome: ProvisionOutcome | None = None

    try:
        runtime = _get_runtime(ctx)
        resolved_port = runtime.config.default_port if port is None else port
        if not (1 <= resolved_port <= 65535):
            raise InvalidInputError(
                summary=f"Invalid local port {resolved_port}.",
                cause="Port must be an integer between 1 and 65535.",
                suggested_fix="Specify a valid local TCP port between 1 and 65535.",
            )
        if hf_token_env:
            token_val = os.environ.get(hf_token_env)
            if token_val:
                runtime.registry.register(token_val)
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    def _confirm_borderline(warning: str) -> bool:
        if yes or skip_model_check:
            return True
        if _is_interactive_tty():
            typer.echo(f"\nWarning: {sanitize_control_chars(warning)}", err=True)
            return bool(typer.confirm("Continue with borderline VRAM fit?", default=False))
        typer.echo(f"Warning: {sanitize_control_chars(warning)}", err=True)
        return False

    if runtime.serve_orchestrator is not None and runtime.gateway_enabled:
        orchestrator = runtime.serve_orchestrator
        auth_mode = runtime.config.auth_mode

        def _start_phase4() -> tuple[ActiveGatewaySession, RestartDiff | None]:
            progress = StageProgressReporter(verbose=opts.verbose)
            try:
                kwargs: dict[str, Any] = {
                    "gpu": gpu,
                    "port": resolved_port,
                    "hf_token_env": hf_token_env,
                    "auth_mode": auth_mode,
                }
                if _supports_kwarg(orchestrator.run_phase4, "transfer_mode"):
                    kwargs["transfer_mode"] = build_transfer
                if _supports_kwarg(orchestrator.run_phase4, "progress"):
                    kwargs["progress"] = progress
                if _supports_kwarg(orchestrator.run_phase4, "skip_model_check"):
                    kwargs["skip_model_check"] = skip_model_check
                if _supports_kwarg(orchestrator.run_phase4, "confirm_borderline"):
                    kwargs["confirm_borderline"] = _confirm_borderline
                return orchestrator.run_phase4(model_url, **kwargs), None
            finally:
                progress.close()

        _run_gateway_lifecycle(
            runtime,
            verbose=opts.verbose,
            start_session=_start_phase4,
        )
        return

    try:
        if runtime.serve_orchestrator is not None:
            progress = StageProgressReporter(verbose=opts.verbose)
            try:
                p3_kwargs: dict[str, Any] = {
                    "gpu": gpu,
                    "port": resolved_port,
                    "hf_token_env": hf_token_env,
                    "auth_mode": runtime.config.auth_mode,
                }
                if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "transfer_mode"):
                    p3_kwargs["transfer_mode"] = build_transfer
                if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "progress"):
                    p3_kwargs["progress"] = progress
                if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "skip_model_check"):
                    p3_kwargs["skip_model_check"] = skip_model_check
                if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "confirm_borderline"):
                    p3_kwargs["confirm_borderline"] = _confirm_borderline
                phase3_outcome = runtime.serve_orchestrator.run_phase3(model_url, **p3_kwargs)
            finally:
                progress.close()
        else:
            phase1_outcome = runtime.lifecycle.start_session(
                model_url,
                gpu=gpu,
                port=resolved_port,
                hf_token_env=hf_token_env,
                auth_mode=runtime.config.auth_mode,
            )
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    if phase3_outcome is not None:
        _render_phase3_summary(phase3_outcome)
        typer.echo("")
        typer.echo(
            "Phase 3 note: Model is downloaded and `llama-server` is running inside Colab. "
            "The local OpenAI-compatible loopback gateway arrives in Phase 4."
        )
    else:
        assert phase1_outcome is not None
        _render_session_summary(phase1_outcome, heading="LocalColab session provisioned (Phase 1):")
        typer.echo("")
        typer.echo(
            "Phase 1 note: Remote Agent bootstrap, GGUF model serving, and the local "
            "OpenAI-compatible loopback gateway arrive in Phases 2-4."
        )
    typer.echo(
        "Run `localcolab stop` when finished to release the Colab runtime and compute units."
    )


@app.command("status")
def status_command(ctx: typer.Context) -> None:
    """Show the current LocalColab session and runtime status."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
        record, colab_info = runtime.lifecycle.get_status()
        telemetry = (
            runtime.store.load_telemetry() if hasattr(runtime.store, "load_telemetry") else None
        )
        snapshot = build_status_snapshot(
            record,
            colab_info,
            telemetry,
            last_record=runtime.store.get_last(),
        )
        rendered = format_status_snapshot(
            snapshot,
            extra_secrets=runtime.registry.values(),
        )
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    typer.echo(sanitize_terminal_text(rendered))


@app.command("logs")
def logs_command(
    ctx: typer.Context,
    lines: Annotated[
        int,
        typer.Option(
            "--lines",
            "-n",
            min=1,
            help="Maximum number of recent log lines to display.",
        ),
    ] = 100,
    follow: Annotated[
        bool,
        typer.Option(
            "--follow",
            "-f",
            help="Follow local and remote log output in real time.",
        ),
    ] = False,
    source: Annotated[
        str,
        typer.Option(
            "--source",
            help="Filter logs by source: all, cli, agent, or llama-server.",
        ),
    ] = "all",
) -> None:
    """Display redacted LocalColab logs."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    source_filter: str | None = None
    try:
        runtime = _get_runtime(ctx)
        normalized_source = source.strip().lower()
        if normalized_source not in _ALLOWED_LOG_SOURCES:
            raise InvalidInputError(
                summary=f"Unsupported log source '{source}'.",
                suggested_fix="Choose one of: all, cli, agent, llama-server.",
            )
        source_filter = None if normalized_source == "all" else normalized_source
        log_lines = read_combined_redacted_logs(
            runtime.config.log_file,
            runtime.config.remote_log_file,
            lines=lines,
            source_filter=source_filter,
            extra_secrets=runtime.registry.values(),
        )
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    if log_lines:
        typer.echo("\n".join(sanitize_control_chars(line) for line in log_lines))
    elif not follow:
        typer.echo("No logs recorded yet.")

    if follow:
        try:
            follow_redacted_logs(
                runtime.config.log_file,
                runtime.config.remote_log_file,
                emit=lambda line: typer.echo(sanitize_control_chars(line)),
                source_filter=source_filter,
                extra_secrets=runtime.registry.values(),
                max_polls=runtime.follow_max_polls,
            )
        except Exception as exc:
            _handle_error(exc, runtime=runtime, verbose=opts.verbose)


@app.command("restart")
def restart_command(ctx: typer.Context) -> None:
    """Restart the active or most recent LocalColab session with preserved settings."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    if runtime.serve_orchestrator is not None and runtime.gateway_enabled:
        orchestrator = runtime.serve_orchestrator

        def _restart_phase4() -> tuple[ActiveGatewaySession, RestartDiff | None]:
            progress = StageProgressReporter(verbose=opts.verbose)
            try:
                if _supports_kwarg(orchestrator.restart_phase4, "progress"):
                    return orchestrator.restart_phase4(progress=progress)
                return orchestrator.restart_phase4()
            finally:
                progress.close()

        _run_gateway_lifecycle(
            runtime,
            verbose=opts.verbose,
            start_session=_restart_phase4,
        )
        return

    try:
        outcome = runtime.lifecycle.restart_session()
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    _render_session_summary(outcome, heading="LocalColab session restarted:")
    if outcome.gpu_changed:
        actual = outcome.record.actual_gpu or outcome.colab_info.hardware or ""
        typer.echo("")
        typer.echo(
            f"Notice: Allocated GPU changed on restart (now {sanitize_control_chars(actual)})."
        )


@app.command("stop")
def stop_command(ctx: typer.Context) -> None:
    """Stop the active LocalColab session and release the Colab runtime."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
        result = runtime.lifecycle.stop_session()
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    _render_stop_report(result)


def _render_cache_entry(
    entry: CacheEntryMetadata,
    *,
    verbose: bool,
    emit: Callable[[str], None] = typer.echo,
) -> None:
    """Print structured metadata for a cached llama.cpp build."""
    profile = entry.profile
    size_mib = entry.archive_size_bytes / (1024 * 1024)
    if verbose or len(entry.archive_sha256) <= 16:
        sha_display = entry.archive_sha256
    else:
        sha_display = f"{entry.archive_sha256[:16]}..."
    drive_status = (
        f"uploaded: {sanitize_control_chars(entry.drive_remote_path)}"
        if entry.drive_remote_path
        else "not uploaded"
    )
    emit(f"Build ID:         {sanitize_control_chars(entry.build_id)}")
    emit(
        f"  llama.cpp:      {sanitize_control_chars(profile.llama_cpp_tag)} "
        f"({sanitize_control_chars(profile.llama_cpp_commit[:10])})"
    )
    emit(f"  Profile ver:    {profile.build_profile_version}")
    emit(
        f"  GPU:            {sanitize_control_chars(profile.gpu_name)} "
        f"(CC {sanitize_control_chars(profile.gpu_compute_capability)}, "
        f"{sanitize_control_chars(profile.cuda_arch)})"
    )
    emit(f"  CUDA:           {sanitize_control_chars(profile.cuda_version)}")
    emit(f"  Driver:         {sanitize_control_chars(profile.driver_version)}")
    emit(f"  Created:        {entry.created_at.isoformat()}")
    emit(f"  Size:           {size_mib:.2f} MiB")
    emit(f"  SHA-256:        {sanitize_control_chars(sha_display)}")
    emit(f"  Google Drive:   {drive_status}")


@cache_app.command("list")
def cache_list_command(
    ctx: typer.Context,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Show full SHA-256 digests.",
        ),
    ] = False,
) -> None:
    """List cached llama.cpp builds."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
        builds = runtime.cache_store.list_builds()
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    if not builds:
        typer.echo("No cached llama.cpp builds found.")
        return

    show_full = verbose or opts.verbose or runtime.verbose
    for idx, entry in enumerate(builds):
        if idx > 0:
            typer.echo("")
        _render_cache_entry(entry, verbose=show_full)


@cache_app.command("verify")
def cache_verify_command(
    ctx: typer.Context,
    build_id: Annotated[
        str | None,
        typer.Argument(help="Optional cached build ID to verify."),
    ] = None,
) -> None:
    """Verify integrity of cached llama.cpp builds."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
        if build_id is not None:
            results = [runtime.cache_store.verify_build(build_id)]
        else:
            results = runtime.cache_store.verify_all()
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    if not results:
        typer.echo("No cached llama.cpp builds to verify.")
        return

    any_failed = False
    for res in results:
        safe_id = sanitize_control_chars(res.build_id)
        if res.valid:
            typer.echo(f"PASS  {safe_id}")
        else:
            any_failed = True
            typer.echo(f"FAIL  {safe_id}")
            if res.reasons:
                for reason in res.reasons:
                    typer.echo(f"  - {sanitize_control_chars(reason)}")
            else:
                typer.echo("  - Verification failed.")

    if any_failed:
        raise typer.Exit(code=1)


@cache_app.command("delete")
def cache_delete_command(
    ctx: typer.Context,
    build_id: Annotated[
        str,
        typer.Argument(help="Cached build ID to delete."),
    ],
) -> None:
    """Delete a cached llama.cpp build."""
    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
        deleted = runtime.cache_store.delete_build(build_id)
        if not deleted:
            raise InvalidStateError(
                summary=f"Cached build '{build_id}' was not found.",
                suggested_fix="Run `localcolab cache list` to inspect available builds.",
            )
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    typer.echo(f"Deleted cached llama.cpp build `{sanitize_control_chars(build_id)}`.")


@cache_app.command("upload-drive")
def cache_upload_drive_command(
    ctx: typer.Context,
    build_id: Annotated[
        str | None,
        typer.Argument(
            help="Optional cached build ID to upload to Google Drive (defaults to newest)."
        ),
    ] = None,
    skip: Annotated[
        bool,
        typer.Option(
            "--skip",
            help="Skip Google Drive upload and continue using the local build cache.",
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            "-y",
            help="Explicitly confirm granting Google Drive access via `colab drivemount`.",
        ),
    ] = False,
) -> None:
    """Optionally upload a cached llama.cpp build to Google Drive."""
    if skip:
        typer.echo(
            "Skipped Google Drive upload. Google Drive is strictly optional; "
            "LocalColab continues normally with the local build cache."
        )
        return

    if not yes:
        confirmed = typer.confirm(
            "Google Drive is optional. Grant Google Drive access via official "
            "`colab drivemount` and upload this cached build?",
            default=False,
        )
        if not confirmed:
            typer.echo(
                "Skipped Google Drive upload. Google Drive is strictly optional; "
                "LocalColab continues normally with the local build cache."
            )
            return

    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
        if build_id is not None:
            target_id = build_id
        else:
            builds = runtime.cache_store.list_builds()
            if not builds:
                raise InvalidStateError(
                    summary="No cached llama.cpp builds found to upload.",
                    suggested_fix=(
                        "Run `localcolab cache list` to inspect cached builds, or skip "
                        "Google Drive upload with `--skip`."
                    ),
                )
            target_id = max(builds, key=lambda entry: entry.created_at).build_id

        verification = runtime.cache_store.verify_build(target_id)
        if not verification.valid:
            cause = (
                "; ".join(verification.reasons)
                if verification.reasons
                else "Build failed local integrity verification."
            )
            raise CacheCorruptError(
                summary=f"Cached build '{target_id}' failed verification and cannot be uploaded.",
                cause=cause,
            )

        active = runtime.store.get_active()
        if active is None:
            raise DriveUploadError(
                summary=(
                    "Cannot upload cached build to Google Drive without an active Colab session."
                ),
                cause=(
                    "Google Drive upload mounts Drive inside an active Colab runtime via "
                    "`colab drivemount`, and no active LocalColab session is running."
                ),
                suggested_fix=(
                    "Start an active session with `localcolab run <model>` first so LocalColab "
                    "can mount Drive via `colab drivemount`, or pass `--skip` (Google Drive is "
                    "strictly optional and never required)."
                ),
                runtime_may_be_active=False,
            )

        raise DriveUploadError(
            summary=(
                f"Standalone Google Drive upload for build '{target_id}' requires an "
                "active Agent tunnel."
            ),
            cause=(
                f"Active session '{active.colab_session_name}' does not have an attached "
                "Agent control channel in standalone CLI mode."
            ),
            suggested_fix=(
                "Mount Google Drive via `colab drivemount` during an active Agent-connected "
                "session, or pass `--skip` (Google Drive is strictly optional)."
            ),
            runtime_may_be_active=True,
        )
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)


@app.command("doctor")
def doctor_command(ctx: typer.Context) -> None:
    """Check LocalColab installation, colab CLI, OpenSSH keys, state, and cache."""
    from localcolab.doctor import format_doctor_report, run_doctor

    opts = _get_options(ctx)
    runtime: CliRuntime | None = None
    try:
        runtime = _get_runtime(ctx)
        checks = run_doctor(
            config=runtime.config,
            adapter=runtime.adapter,
            store=runtime.store,
            cache_store=runtime.cache_store,
        )
        report, exit_code = format_doctor_report(
            checks,
            extra_secrets=runtime.registry.values(),
        )
    except Exception as exc:
        _handle_error(exc, runtime=runtime, verbose=opts.verbose)

    typer.echo(sanitize_terminal_text(report))
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@app.command("update")
def update_command(ctx: typer.Context) -> None:
    """Update LocalColab (uv tool / pipx) or print manual instructions."""
    from localcolab.updater import run_update

    opts = _get_options(ctx)
    try:
        code = run_update(out=sys.stdout)
    except Exception as exc:
        _handle_error(exc, runtime=opts.runtime, verbose=opts.verbose)
    if code != 0:
        raise typer.Exit(code=code)


def main() -> None:
    """Console script entrypoint for `localcolab`."""
    app()
