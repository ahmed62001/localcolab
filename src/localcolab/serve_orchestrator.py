"""Phase 3/4 orchestrator coordinating HF inspection, GPU/quant selection, serving, and gateway."""

from __future__ import annotations

import inspect
import json
import logging
import os
import socket
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from localcolab.agent_bundle import COLD_KERNEL_EXEC_TIMEOUT_SECONDS, AgentDeployer
from localcolab.build_orchestrator import BuildCacheOrchestrator, BuildPreparationResult
from localcolab.errors import (
    ErrorCategory,
    InvalidInputError,
    InvalidStateError,
    LocalColabError,
    ModelDownloadError,
    NoSuitableQuantError,
    SshForwardError,
)
from localcolab.gateway import LocalApiGateway
from localcolab.gpu_selection import (
    COLAB_GPU_CATALOG,
    assess_vram_fit,
    get_gpu_spec,
    select_gpu_plan,
    verify_allocated_runtime_resources,
)
from localcolab.huggingface import (
    HfHttpClient,
    build_download_manifest,
    inspect_hf_model,
    parse_hf_input,
    resolve_hf_token,
    validate_llm_model_descriptor,
)
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry, append_remote_logs
from localcolab.models import (
    AuthMode,
    ColabAdapterProtocol,
    ColabSessionInfo,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
    SessionStoreProtocol,
)
from localcolab.monitoring import IdleMonitor, build_live_telemetry
from localcolab.progress import RunStage, StageProgressReporter
from localcolab.protocol import (
    DEFAULT_ADMISSION_RATE_PER_SEC,
    DEFAULT_MAX_QUEUE_SIZE,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    AgentArtifactManifest,
    AgentDeployerProtocol,
    AgentMetricsPayload,
    BuildCacheStoreProtocol,
    BuildJobStatus,
    BuildTransferMode,
    BuildTransferPath,
    GatewayConfig,
    GpuSelectionPlan,
    HfModelDescriptor,
    InferenceTunnelProtocol,
    LlamaServerStatus,
    LocalGatewayProtocol,
    ModelDownloadManifest,
    ModelDownloadStatus,
    ReadinessReport,
    RestartDiff,
    ServingSelectionResult,
    generate_api_key,
    generate_control_secret,
)
from localcolab.quant_selection import select_serving_config
from localcolab.readiness import assert_gateway_ready, verify_gateway_readiness
from localcolab.ssh_forward import (
    AgentHttpsClient,
    SshLoopbackForwarder,
    establish_loopback_tunnel,
    open_inference_tunnel,
)

AgentSessionFactory = Callable[
    [SessionRecord, ColabSessionInfo],
    "AgentSessionHandle",
]

InferenceTunnelFactory = Callable[
    [SessionRecord, ColabSessionInfo, int],
    InferenceTunnelProtocol,
]

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})


@dataclass
class AgentSessionHandle:
    """Active Agent deployer + loopback client handle with a cleanup callback."""

    deployer: AgentDeployerProtocol
    client: Any
    close: Callable[[], None] = lambda: None


class Phase3ServeOutcome(BaseModel):
    """Complete result of Phase 3 model analysis, download, build reuse, and serving."""

    model_config = ConfigDict(extra="forbid")

    provision: ProvisionOutcome
    descriptor: HfModelDescriptor
    gpu_plan: GpuSelectionPlan
    build_result: BuildPreparationResult
    selection: ServingSelectionResult
    download_status: ModelDownloadStatus
    server_status: LlamaServerStatus
    notes: list[str] = Field(default_factory=list)


class Phase4ServeOutcome(BaseModel):
    """Non-secret result of Phase 4 local gateway startup and readiness verification."""

    model_config = ConfigDict(extra="forbid")

    phase3: Phase3ServeOutcome
    base_url: str
    local_host: str
    local_port: int
    preferred_port: int
    port_fallback_used: bool = False
    parallel_limit: int
    max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE
    admission_rate_per_sec: float = DEFAULT_ADMISSION_RATE_PER_SEC
    readiness: ReadinessReport
    notes: list[str] = Field(default_factory=list)


@dataclass
class ActiveGatewaySession:
    """In-memory handle owning the active Phase 4 gateway, tunnel, and API key."""

    outcome: Phase4ServeOutcome
    api_key: str
    gateway: LocalGatewayProtocol
    inference_tunnel: InferenceTunnelProtocol
    store: SessionStoreProtocol | None = None
    logger: logging.Logger | None = None
    idle_monitor: IdleMonitor | None = None
    _closed: bool = field(default=False, init=False, repr=False)
    _disconnect_recorded: bool = field(default=False, init=False, repr=False)

    def check_connection(self) -> bool:
        """Check tunnel and gateway health, transitioning active session on first disconnect."""
        if self._closed:
            return False

        tunnel_running = self.inference_tunnel.is_running()
        upstream_available = self.gateway.is_upstream_available
        if tunnel_running and upstream_available:
            return True

        if not self._disconnect_recorded:
            if not tunnel_running:
                reason = self.inference_tunnel.describe_disconnect()
                self.gateway.mark_disconnected(reason)
            else:
                reason = (
                    self.gateway.get_metrics().disconnect_reason
                    or self.inference_tunnel.describe_disconnect()
                )
            self._disconnect_recorded = True
            if self.logger is not None:
                self.logger.warning("Local API upstream disconnected: %s", reason)
            if self.store is not None:
                active = self.store.get_active()
                if active is not None and active.status != SessionStatus.DISCONNECTED:
                    self.store.update_active(
                        active.model_copy(
                            update={
                                "status": SessionStatus.DISCONNECTED,
                                "last_error": reason,
                            }
                        )
                    )
        return False

    def close(self) -> None:
        """Idempotently stop the local gateway and dedicated inference SSH tunnel."""
        if self._closed:
            return
        self._closed = True
        try:
            self.gateway.stop()
        except Exception as exc:
            if self.logger is not None:
                self.logger.debug("Ignoring error stopping local gateway: %s", exc)
        try:
            self.inference_tunnel.stop()
        except Exception as exc:
            if self.logger is not None:
                self.logger.debug("Ignoring error stopping inference tunnel: %s", exc)

    def __enter__(self) -> ActiveGatewaySession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _allocate_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_loopback_tcp(port: int, *, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    raise SshForwardError(
        summary=f"SSH loopback tunnel on 127.0.0.1:{port} did not become reachable in time.",
        cause=f"Timed out after {timeout:.1f}s waiting for local forwarded port {port}.",
    )


def _build_remote_agent_launch_script(
    bundle_remote_path: str,
    work_dir: str,
    control_secret: str | None = None,
) -> str:
    env_setup = "child_env = dict(os.environ)\n"
    if control_secret is not None:
        env_setup += f"child_env['LOCALCOLAB_CONTROL_SECRET'] = {control_secret!r}\n"
    return (
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"work = Path({work_dir!r})\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "ready_log = work / 'agent.stdout.log'\n"
        "err_log = work / 'agent.stderr.log'\n"
        "out_fh = ready_log.open('w', encoding='utf-8')\n"
        "err_fh = err_log.open('w', encoding='utf-8')\n"
        f"{env_setup}"
        "proc = subprocess.Popen(\n"
        f"    [sys.executable, {bundle_remote_path!r}, '--serve-loopback', '--port', '0', "
        f"'--work-dir', {work_dir!r}],\n"
        "    stdout=out_fh,\n"
        "    stderr=err_fh,\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    start_new_session=True,\n"
        "    env=child_env,\n"
        ")\n"
        "deadline = time.monotonic() + 20.0\n"
        "while time.monotonic() < deadline:\n"
        "    if proc.poll() is not None:\n"
        "        raise SystemExit(err_log.read_text(errors='replace') or 'Agent exited early')\n"
        "    text = ready_log.read_text(encoding='utf-8', errors='replace').strip()\n"
        "    if text:\n"
        "        first = text.splitlines()[0].strip()\n"
        "        data = json.loads(first)\n"
        "        if data.get('status') == 'ready':\n"
        "            print(first, flush=True)\n"
        "            raise SystemExit(0)\n"
        "    time.sleep(0.2)\n"
        "raise SystemExit('Timed out waiting for LocalColab Agent readiness')\n"
    )


class _DeployedAgentBridge:
    """Reuses an already-verified Agent manifest to satisfy BuildCacheOrchestrator."""

    def __init__(self, manifest: AgentArtifactManifest) -> None:
        self._manifest = manifest

    def deploy_and_verify(
        self,
        adapter: ColabAdapterProtocol,
        session_name: str,
    ) -> AgentArtifactManifest:
        _ = (adapter, session_name)
        return self._manifest


def _open_live_agent_session(
    adapter: ColabAdapterProtocol,
    record: SessionRecord,
    registry: SecretRegistry,
) -> AgentSessionHandle:
    deployer = AgentDeployer()
    manifest = deployer.deploy_and_verify(adapter, record.colab_session_name)

    control_secret = generate_control_secret()
    registry.register(control_secret)

    work_dir = "/content/.localcolab/agent"
    remote_bundle = f"{work_dir}/{manifest.filename}"
    exec_res = adapter.exec_code(
        record.colab_session_name,
        code=_build_remote_agent_launch_script(
            remote_bundle,
            work_dir,
            control_secret=control_secret,
        ),
        timeout=COLD_KERNEL_EXEC_TIMEOUT_SECONDS,
    )
    if exec_res.returncode != 0:
        raise SshForwardError(
            summary="Failed to start the LocalColab Agent inside the Colab runtime.",
            cause=exec_res.stderr.strip()
            or exec_res.stdout.strip()
            or f"exit {exec_res.returncode}",
            runtime_may_be_active=True,
        )

    lines = [line.strip() for line in exec_res.stdout.splitlines() if line.strip()]
    if not lines:
        raise SshForwardError(
            summary="LocalColab Agent startup produced no readiness metadata.",
            cause="Empty stdout from Agent launcher.",
            runtime_may_be_active=True,
        )
    try:
        ready_data = json.loads(lines[-1])
        remote_port = int(ready_data["port"])
        cert_pem = str(ready_data["cert_pem"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SshForwardError(
            summary="Malformed readiness payload from LocalColab Agent.",
            cause=str(exc),
            runtime_may_be_active=True,
        ) from exc

    probed: dict[str, Any] = {}

    def _probe_agent(bound_port: int) -> None:
        candidate = AgentHttpsClient(
            port=bound_port,
            control_secret=control_secret,
            server_cert_pem=cert_pem,
        )
        candidate.health()
        probed["client"] = candidate

    forwarder = establish_loopback_tunnel(
        adapter,
        record.colab_session_name,
        remote_port=remote_port,
        local_host="127.0.0.1",
        server_alive_interval=None,
        server_alive_count_max=None,
        total_budget=45.0,
        attempt_timeout=15.0,
        probe=_probe_agent,
        forwarder_cls=SshLoopbackForwarder,
        port_allocator=lambda _host: _allocate_loopback_port(),
        wait_ready_fallback=lambda port, timeout: _wait_for_loopback_tcp(port, timeout=timeout),
        extra_secrets=registry.values(),
    )

    return AgentSessionHandle(
        deployer=_DeployedAgentBridge(manifest),
        client=probed["client"],
        close=forwarder.stop,
    )


def _stage_ctx(
    progress: StageProgressReporter | None,
    stage: RunStage,
    detail: str | None = None,
) -> Any:
    if progress is None:
        return nullcontext()
    return progress.stage(stage, detail=detail)


@contextmanager
def _provisioning_stage(
    progress: StageProgressReporter | None,
    detail: str | None = None,
) -> Iterator[Callable[[], None]]:
    """Manage PROVISIONING_RUNTIME so it finishes when the post-provision hook starts."""
    if progress is None:
        yield lambda: None
        return

    finished = False
    progress.start_stage(RunStage.PROVISIONING_RUNTIME, detail=detail)

    def _mark_done() -> None:
        nonlocal finished
        if not finished:
            finished = True
            progress.finish_stage(RunStage.PROVISIONING_RUNTIME)

    try:
        yield _mark_done
    except BaseException as exc:
        if not finished:
            progress.fail_stage(
                RunStage.PROVISIONING_RUNTIME,
                detail=str(exc) or exc.__class__.__name__,
            )
        raise
    else:
        _mark_done()


def _validate_port(port: int) -> None:
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise InvalidInputError(
            summary=f"Invalid local port {port}.",
            cause="Port must be an integer between 1 and 65535.",
            suggested_fix="Specify a valid local TCP port between 1 and 65535.",
        )


class ServeOrchestrator:
    """Coordinates end-to-end Phase 3/4 model analysis, provisioning, serving, and gateway."""

    def __init__(
        self,
        *,
        store: SessionStoreProtocol,
        adapter: ColabAdapterProtocol,
        lifecycle: SessionLifecycle,
        cache_store: BuildCacheStoreProtocol,
        registry: SecretRegistry,
        logger: logging.Logger | None = None,
        staging_dir: Path | None = None,
        hf_client: HfHttpClient | None = None,
        agent_session_factory: AgentSessionFactory | None = None,
        inference_tunnel_factory: InferenceTunnelFactory | None = None,
        remote_log_file: Path | None = None,
    ) -> None:
        self._store = store
        self._adapter = adapter
        self._lifecycle = lifecycle
        self._cache_store = cache_store
        self._registry = registry
        self._logger = logger or logging.getLogger(__name__)
        self._staging_dir = staging_dir or (Path(tempfile.gettempdir()) / "localcolab-staging")
        self._hf_client = hf_client
        self._agent_session_factory = agent_session_factory
        self._inference_tunnel_factory = inference_tunnel_factory
        self._remote_log_file = remote_log_file
        self._build_orchestrator = BuildCacheOrchestrator(cache_store=cache_store, logger=logger)

    @staticmethod
    def _extract_transfer_path(build_result: BuildPreparationResult) -> BuildTransferPath:
        raw_tp = getattr(build_result, "transfer_path", BuildTransferPath.SSH_LOOPBACK_UPLOAD)
        if isinstance(raw_tp, BuildTransferPath):
            return raw_tp
        return BuildTransferPath(str(raw_tp))

    @staticmethod
    def _extract_tunnel_pids(tunnel: InferenceTunnelProtocol) -> list[int]:
        raw_pid = getattr(tunnel, "pid", None)
        if isinstance(raw_pid, int) and not isinstance(raw_pid, bool):
            return [raw_pid]
        forwarder = getattr(tunnel, "forwarder", None)
        fwd_pid = getattr(forwarder, "pid", None) if forwarder is not None else None
        if isinstance(fwd_pid, int) and not isinstance(fwd_pid, bool):
            return [fwd_pid]
        return []

    def _persist_remote_logs(
        self,
        client: Any,
        srv_status: LlamaServerStatus,
    ) -> None:
        if self._remote_log_file is None:
            return
        entries: list[tuple[str, str, str | None]] = []
        if hasattr(client, "get_logs"):
            try:
                remote_entries = client.get_logs()
                for item in remote_entries:
                    entries.append((item.source, item.message, item.timestamp))
            except Exception as exc:
                self._logger.debug("Ignoring error fetching remote Agent logs: %s", exc)
        for line in srv_status.recent_logs:
            entries.append(("llama-server", line, None))
        if entries:
            append_remote_logs(
                self._remote_log_file,
                entries,
                extra_secrets=self._registry.values(),
            )

    def _run_phase3_agent_steps(
        self,
        record: SessionRecord,
        colab_info: ColabSessionInfo,
        *,
        descriptor: HfModelDescriptor,
        download_id: str,
        hf_token: str | None,
        transfer_mode: BuildTransferMode = BuildTransferMode.AUTO,
        on_build_progress: Callable[[BuildJobStatus, list[str]], None] | None,
        on_download_progress: Callable[[ModelDownloadStatus], None] | None,
        verify_tool_calling: bool,
        progress: StageProgressReporter | None = None,
    ) -> dict[str, Any]:
        """Run in-Colab Agent build, quant selection, download, and `llama-server` startup."""
        with _stage_ctx(progress, RunStage.DEPLOYING_AGENT):
            if self._agent_session_factory is not None:
                handle = self._agent_session_factory(record, colab_info)
            else:
                handle = _open_live_agent_session(self._adapter, record, self._registry)

        def _build_cb(status: BuildJobStatus, lines: list[str]) -> None:
            if progress is not None:
                detail = status.state.value if hasattr(status.state, "value") else str(status.state)
                progress.update(detail=detail)
            if on_build_progress is not None:
                on_build_progress(status, lines)

        def _download_cb(status: ModelDownloadStatus) -> None:
            if progress is not None:
                progress.update(
                    detail=status.current_file or None,
                    completed_bytes=status.downloaded_bytes,
                    total_bytes=status.total_bytes if status.total_bytes > 0 else None,
                )
            if on_download_progress is not None:
                on_download_progress(status)

        notes: list[str] = []
        try:
            with _stage_ctx(progress, RunStage.DOWNLOADING_BUILD):
                prep_kwargs: dict[str, Any] = {
                    "adapter": self._adapter,
                    "deployer": handle.deployer,
                    "agent_client": handle.client,
                    "staging_dir": self._staging_dir,
                    "allow_rebuild": True,
                    "on_build_progress": (
                        _build_cb
                        if (on_build_progress is not None or progress is not None)
                        else None
                    ),
                }
                try:
                    prep_sig = inspect.signature(self._build_orchestrator.prepare_llama_build)
                    if "transfer_mode" in prep_sig.parameters:
                        prep_kwargs["transfer_mode"] = transfer_mode
                except (TypeError, ValueError):
                    pass
                build_result = self._build_orchestrator.prepare_llama_build(
                    record.colab_session_name,
                    **prep_kwargs,
                )
                runtime_info = build_result.runtime_info

                selection = select_serving_config(
                    descriptor,
                    runtime_info.vram_total_mib,
                    runtime_info=runtime_info,
                )
                manifest: ModelDownloadManifest = build_download_manifest(
                    descriptor,
                    selection.variant,
                    download_id=download_id,
                )
                verify_allocated_runtime_resources(runtime_info, manifest.total_size_bytes)

            with _stage_ctx(
                progress,
                RunStage.DOWNLOADING_MODEL,
                detail=selection.variant.quant_name,
            ):
                dl_status: ModelDownloadStatus = handle.client.download_model(
                    manifest,
                    hf_token=hf_token,
                    on_progress=(
                        _download_cb
                        if (on_download_progress is not None or progress is not None)
                        else None
                    ),
                )
                if not dl_status.primary_model_path:
                    raise ModelDownloadError(
                        summary="Model download completed without a primary model path.",
                        runtime_may_be_active=True,
                    )

            with _stage_ctx(progress, RunStage.STARTING_SERVER):
                srv_status: LlamaServerStatus = handle.client.start_server(
                    build_id=build_result.entry.build_id,
                    model_path=dl_status.primary_model_path,
                    mmproj_path=dl_status.mmproj_path,
                    alias=descriptor.repo_id,
                    context_length=selection.context_length,
                    total_ctx_size=selection.total_ctx_size,
                    parallel_slots=selection.parallel_slots,
                    gpu_layers=selection.gpu_layers,
                    cache_type_k=selection.cache_type_k,
                    cache_type_v=selection.cache_type_v,
                    flash_attn=selection.flash_attn,
                    batch_size=selection.batch_size,
                    ubatch_size=selection.ubatch_size,
                    enable_jinja=selection.enable_jinja,
                    chat_template=selection.chat_template,
                    verify_tool_calling=verify_tool_calling,
                )

            self._persist_remote_logs(handle.client, srv_status)

            agent_metrics: AgentMetricsPayload | None = None
            if hasattr(handle.client, "collect_metrics"):
                try:
                    agent_metrics = handle.client.collect_metrics()
                except Exception as exc:
                    self._logger.debug("Ignoring error collecting initial Agent metrics: %s", exc)

            active_cfg = srv_status.active_config
            eff_ctx = (
                active_cfg.context_length if active_cfg is not None else selection.context_length
            )
            eff_parallel = (
                active_cfg.parallel_slots if active_cfg is not None else selection.parallel_slots
            )
            eff_kv = (
                active_cfg.cache_type_k.value
                if active_cfg is not None
                else selection.cache_type_k.value
            )
            tool_supported = (
                srv_status.tool_calling.supported if srv_status.tool_calling is not None else None
            )

            notes.extend(build_result.notes)
            notes.extend(selection.notes)
            if srv_status.tool_calling is not None and srv_status.tool_calling.warning:
                notes.append(f"Warning: {srv_status.tool_calling.warning}")
            for step in srv_status.recovery_steps:
                notes.append(
                    f"OOM recovery #{step.attempt} ({step.action}): "
                    f"{step.before_summary} -> {step.after_summary}"
                )

            return {
                "build_result": build_result,
                "selection": selection,
                "download_status": dl_status,
                "server_status": srv_status,
                "agent_metrics": agent_metrics,
                "eff_ctx": eff_ctx,
                "eff_parallel": eff_parallel,
                "eff_kv": eff_kv,
                "tool_supported": tool_supported,
                "notes": notes,
            }
        finally:
            handle.close()

    def _prepare_model_and_gpu_plan(
        self,
        model_input: str,
        *,
        gpu: str | None,
        hf_token: str | None,
        skip_model_check: bool,
        confirm_borderline: Callable[[str], bool] | None,
    ) -> tuple[HfModelDescriptor, GpuSelectionPlan]:
        """Inspect model metadata, reject non-LLM/no-fit models, and plan Colab GPU."""
        inspect_kwargs: dict[str, Any] = {
            "hf_token": hf_token,
            "http_client": self._hf_client,
        }
        try:
            sig = inspect.signature(inspect_hf_model)
            if "check_llm" in sig.parameters:
                inspect_kwargs["check_llm"] = not skip_model_check
        except (TypeError, ValueError):
            pass

        def _fallback_plan() -> GpuSelectionPlan:
            if gpu is not None:
                spec = get_gpu_spec(gpu)
                return GpuSelectionPlan(
                    override_requested=spec.tier,
                    candidate_order=[spec.tier],
                    preferred_gpu=spec.tier,
                    reasons=["Skipped model precheck; using requested GPU."],
                    estimated_min_vram_mib=0,
                )
            tiers = [spec.tier for spec in COLAB_GPU_CATALOG]
            return GpuSelectionPlan(
                override_requested=None,
                candidate_order=tiers,
                preferred_gpu=tiers[0],
                reasons=["Skipped model precheck; using default Colab GPU order."],
                estimated_min_vram_mib=0,
            )

        try:
            descriptor = inspect_hf_model(model_input, **inspect_kwargs)
        except LocalColabError as exc:
            if skip_model_check and exc.category in {
                ErrorCategory.NETWORK_ERROR,
                ErrorCategory.GATED_MODEL_ACCESS,
            }:
                self._logger.warning(
                    "Hugging Face metadata fetch failed (%s); continuing with --skip-model-check.",
                    exc.summary,
                )
                parsed = parse_hf_input(model_input)
                fallback_desc = HfModelDescriptor(
                    parsed_input=parsed,
                    repo_id=parsed.repo_id,
                    revision=parsed.revision,
                )
                return fallback_desc, _fallback_plan()
            if (
                not skip_model_check
                and exc.category in {ErrorCategory.NETWORK_ERROR, ErrorCategory.GATED_MODEL_ACCESS}
                and "--skip-model-check" not in exc.suggested_fix
            ):
                exc.suggested_fix = (
                    f"{exc.suggested_fix} Or pass `--skip-model-check` to bypass "
                    "preflight metadata validation."
                )
            raise

        if not skip_model_check:
            validate_llm_model_descriptor(descriptor)
            gpu_plan = select_gpu_plan(descriptor, override_gpu=gpu)
            borderline_warning = assess_vram_fit(descriptor, gpu_plan)
            if borderline_warning is not None:
                self._logger.warning("%s", borderline_warning)
                if confirm_borderline is not None and not confirm_borderline(borderline_warning):
                    raise NoSuitableQuantError(
                        summary=borderline_warning,
                        cause="Borderline VRAM fit was not confirmed.",
                        suggested_fix=(
                            "Pick a smaller quantization, request a larger GPU (`--gpu L4`, "
                            "`--gpu A100`, `--gpu H100`, `--gpu G4`), or pass `--yes` to proceed."
                        ),
                        runtime_may_be_active=False,
                    )
            return descriptor, gpu_plan

        try:
            gpu_plan = select_gpu_plan(descriptor, override_gpu=gpu)
        except NoSuitableQuantError:
            gpu_plan = _fallback_plan()
        return descriptor, gpu_plan

    def run_phase3(
        self,
        model_input: str,
        *,
        gpu: str | None = None,
        port: int = 8080,
        hf_token_env: str | None = None,
        auth_mode: AuthMode = AuthMode.OAUTH2,
        transfer_mode: BuildTransferMode = BuildTransferMode.AUTO,
        on_build_progress: Callable[[BuildJobStatus, list[str]], None] | None = None,
        on_download_progress: Callable[[ModelDownloadStatus], None] | None = None,
        verify_tool_calling: bool = True,
        progress: StageProgressReporter | None = None,
        skip_model_check: bool = False,
        confirm_borderline: Callable[[str], bool] | None = None,
    ) -> Phase3ServeOutcome:
        """Analyze HF model, provision best GPU, download inside Colab, and start llama-server."""
        _validate_port(port)
        hf_token = resolve_hf_token(hf_token_env)
        if hf_token:
            self._registry.register(hf_token)

        with _stage_ctx(progress, RunStage.RESOLVING_MODEL, detail=model_input):
            descriptor, gpu_plan = self._prepare_model_and_gpu_plan(
                model_input,
                gpu=gpu,
                hf_token=hf_token,
                skip_model_check=skip_model_check,
                confirm_borderline=confirm_borderline,
            )

        download_id = f"dl-{uuid.uuid4().hex[:12]}"
        notes: list[str] = []
        captured: dict[str, Any] = {}

        with _provisioning_stage(progress, detail=gpu_plan.preferred_gpu) as mark_provisioned:

            def _post_provision_hook(record: SessionRecord, colab_info: ColabSessionInfo) -> None:
                mark_provisioned()
                step_data = self._run_phase3_agent_steps(
                    record,
                    colab_info,
                    descriptor=descriptor,
                    download_id=download_id,
                    hf_token=hf_token,
                    transfer_mode=transfer_mode,
                    on_build_progress=on_build_progress,
                    on_download_progress=on_download_progress,
                    verify_tool_calling=verify_tool_calling,
                    progress=progress,
                )
                selection = step_data["selection"]
                build_result: BuildPreparationResult = step_data["build_result"]
                transfer_path = self._extract_transfer_path(build_result)
                updated_record = record.model_copy(
                    update={
                        "repo_id": descriptor.repo_id,
                        "revision": descriptor.revision,
                        "selected_quant": selection.variant.quant_name,
                        "selected_context": step_data["eff_ctx"],
                        "parallel_slots": step_data["eff_parallel"],
                        "kv_cache_type": step_data["eff_kv"],
                        "tool_calling_supported": step_data["tool_supported"],
                        "build_id": build_result.entry.build_id,
                        "build_transfer_path": transfer_path.value,
                        "build_transfer_mode": transfer_mode.value,
                        "vram_total_mib": build_result.runtime_info.vram_total_mib,
                    }
                )
                self._store.update_active(updated_record)
                notes.extend(step_data["notes"])
                captured["build_result"] = build_result
                captured["selection"] = selection
                captured["download_status"] = step_data["download_status"]
                captured["server_status"] = step_data["server_status"]

            provision = self._lifecycle.start_session(
                model_input,
                gpu=gpu_plan.preferred_gpu if gpu is not None else None,
                gpu_candidates=None if gpu is not None else gpu_plan.candidate_order,
                port=port,
                hf_token_env=hf_token_env,
                auth_mode=auth_mode,
                post_provision_hook=_post_provision_hook,
            )

        refreshed_record = self._store.get_active() or provision.record
        final_provision = provision.model_copy(update={"record": refreshed_record})

        return Phase3ServeOutcome(
            provision=final_provision,
            descriptor=descriptor,
            gpu_plan=gpu_plan,
            build_result=captured["build_result"],
            selection=captured["selection"],
            download_status=captured["download_status"],
            server_status=captured["server_status"],
            notes=[*provision.notes, *notes],
        )

    def run_phase4(
        self,
        model_input: str,
        *,
        gpu: str | None = None,
        port: int = 8080,
        local_host: str = "127.0.0.1",
        allow_port_fallback: bool = True,
        hf_token_env: str | None = None,
        auth_mode: AuthMode = AuthMode.OAUTH2,
        transfer_mode: BuildTransferMode = BuildTransferMode.AUTO,
        on_build_progress: Callable[[BuildJobStatus, list[str]], None] | None = None,
        on_download_progress: Callable[[ModelDownloadStatus], None] | None = None,
        verify_tool_calling: bool = True,
        readiness_timeout: float = 30.0,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        progress: StageProgressReporter | None = None,
        skip_model_check: bool = False,
        confirm_borderline: Callable[[str], bool] | None = None,
    ) -> ActiveGatewaySession:
        """Provision, serve in Colab, open dedicated inference tunnel, and verify local gateway."""
        _validate_port(port)
        if local_host not in _ALLOWED_LOOPBACK_HOSTS:
            raise InvalidInputError(
                summary=(
                    f"Refusing non-loopback local_host '{local_host}'; "
                    "only 127.0.0.1 or ::1 is permitted."
                ),
                cause="LocalColab API gateway must bind strictly to loopback.",
                suggested_fix="Use local_host='127.0.0.1' or local_host='::1'.",
            )

        hf_token = resolve_hf_token(hf_token_env)
        if hf_token:
            self._registry.register(hf_token)

        with _stage_ctx(progress, RunStage.RESOLVING_MODEL, detail=model_input):
            descriptor, gpu_plan = self._prepare_model_and_gpu_plan(
                model_input,
                gpu=gpu,
                hf_token=hf_token,
                skip_model_check=skip_model_check,
                confirm_borderline=confirm_borderline,
            )

        download_id = f"dl-{uuid.uuid4().hex[:12]}"
        notes: list[str] = []
        captured: dict[str, Any] = {}

        def _run_with_provision_stage() -> ProvisionOutcome:
            with _provisioning_stage(progress, detail=gpu_plan.preferred_gpu) as mark_provisioned:

                def _post_provision_hook(
                    record: SessionRecord, colab_info: ColabSessionInfo
                ) -> None:
                    mark_provisioned()
                    step_data = self._run_phase3_agent_steps(
                        record,
                        colab_info,
                        descriptor=descriptor,
                        download_id=download_id,
                        hf_token=hf_token,
                        transfer_mode=transfer_mode,
                        on_build_progress=on_build_progress,
                        on_download_progress=on_download_progress,
                        verify_tool_calling=verify_tool_calling,
                        progress=progress,
                    )
                    selection = step_data["selection"]
                    build_result: BuildPreparationResult = step_data["build_result"]
                    transfer_path = self._extract_transfer_path(build_result)
                    srv_status: LlamaServerStatus = step_data["server_status"]
                    eff_ctx: int = step_data["eff_ctx"]
                    eff_parallel: int = step_data["eff_parallel"]
                    eff_kv: str = step_data["eff_kv"]
                    notes.extend(step_data["notes"])

                    captured["build_result"] = build_result
                    captured["selection"] = selection
                    captured["download_status"] = step_data["download_status"]
                    captured["server_status"] = srv_status
                    captured["agent_metrics"] = step_data.get("agent_metrics")

                    remote_port = srv_status.port or 8081
                    tunnel: InferenceTunnelProtocol | None = None
                    gateway: LocalApiGateway | None = None
                    try:
                        with _stage_ctx(progress, RunStage.OPENING_TUNNELS):
                            if self._inference_tunnel_factory is not None:
                                tunnel = self._inference_tunnel_factory(
                                    record, colab_info, remote_port
                                )
                            else:
                                tunnel = open_inference_tunnel(
                                    self._adapter,
                                    record.colab_session_name,
                                    remote_port=remote_port,
                                    local_host=local_host,
                                    extra_secrets=self._registry.values(),
                                )
                            captured["tunnel"] = tunnel

                            api_key = generate_api_key()
                            self._registry.register(api_key)

                            gateway_cfg = GatewayConfig(
                                host=local_host,
                                port=port,
                                allow_port_fallback=allow_port_fallback,
                                upstream_host=tunnel.upstream_host,
                                upstream_port=tunnel.upstream_port,
                                parallel_limit=eff_parallel,
                                max_queue_size=DEFAULT_MAX_QUEUE_SIZE,
                                admission_rate_per_sec=DEFAULT_ADMISSION_RATE_PER_SEC,
                                request_timeout_seconds=request_timeout_seconds,
                            )
                            gateway = LocalApiGateway(
                                gateway_cfg,
                                api_key=api_key,
                                upstream_health_check=tunnel.is_running,
                                logger=self._logger,
                            )
                            gateway.start()
                            captured["gateway"] = gateway

                        with _stage_ctx(progress, RunStage.READINESS_CHECKS):
                            readiness = verify_gateway_readiness(
                                gateway.base_url,
                                api_key=api_key,
                                model_id=descriptor.repo_id,
                                timeout=readiness_timeout,
                                logger=self._logger,
                            )
                            assert_gateway_ready(readiness)

                        tunnel_pids = self._extract_tunnel_pids(tunnel)
                        updated_record = record.model_copy(
                            update={
                                "status": SessionStatus.READY,
                                "local_port": gateway.port,
                                "repo_id": descriptor.repo_id,
                                "revision": descriptor.revision,
                                "selected_quant": selection.variant.quant_name,
                                "selected_context": eff_ctx,
                                "parallel_slots": eff_parallel,
                                "kv_cache_type": eff_kv,
                                "tool_calling_supported": readiness.tool_calling_supported,
                                "build_id": build_result.entry.build_id,
                                "build_transfer_path": transfer_path.value,
                                "build_transfer_mode": transfer_mode.value,
                                "vram_total_mib": build_result.runtime_info.vram_total_mib,
                                "local_process_pid": os.getpid(),
                                "tunnel_pids": tunnel_pids,
                                "readiness_speed_tok_s": readiness.tokens_per_second,
                                "readiness_latency_ms": readiness.chat_latency_ms,
                            }
                        )
                        self._store.update_active(updated_record)

                        captured["api_key"] = api_key
                        captured["readiness"] = readiness
                        captured["eff_parallel"] = eff_parallel
                    except BaseException:
                        if gateway is not None:
                            try:
                                gateway.stop()
                            except Exception:
                                pass
                        if tunnel is not None:
                            try:
                                tunnel.stop()
                            except Exception:
                                pass
                        captured.pop("gateway", None)
                        captured.pop("tunnel", None)
                        raise

                return self._lifecycle.start_session(
                    model_input,
                    gpu=gpu_plan.preferred_gpu if gpu is not None else None,
                    gpu_candidates=None if gpu is not None else gpu_plan.candidate_order,
                    port=port,
                    hf_token_env=hf_token_env,
                    auth_mode=auth_mode,
                    post_provision_hook=_post_provision_hook,
                )

        provision_succeeded = False
        try:
            provision = _run_with_provision_stage()
            provision_succeeded = True

            refreshed_record = self._store.get_active() or provision.record
            final_provision = provision.model_copy(update={"record": refreshed_record})
            phase3_outcome = Phase3ServeOutcome(
                provision=final_provision,
                descriptor=descriptor,
                gpu_plan=gpu_plan,
                build_result=captured["build_result"],
                selection=captured["selection"],
                download_status=captured["download_status"],
                server_status=captured["server_status"],
                notes=[*provision.notes, *notes],
            )
            gateway_obj: LocalApiGateway = captured["gateway"]
            tunnel_obj: InferenceTunnelProtocol = captured["tunnel"]
            readiness_obj: ReadinessReport = captured["readiness"]
            outcome = Phase4ServeOutcome(
                phase3=phase3_outcome,
                base_url=gateway_obj.base_url,
                local_host=gateway_obj.host,
                local_port=gateway_obj.port,
                preferred_port=port,
                port_fallback_used=gateway_obj.port_fallback_used,
                parallel_limit=captured["eff_parallel"],
                max_queue_size=DEFAULT_MAX_QUEUE_SIZE,
                admission_rate_per_sec=DEFAULT_ADMISSION_RATE_PER_SEC,
                readiness=readiness_obj,
                notes=[*phase3_outcome.notes],
            )
            idle_monitor = IdleMonitor(started_at=datetime.now(UTC))
            session = ActiveGatewaySession(
                outcome=outcome,
                api_key=captured["api_key"],
                gateway=gateway_obj,
                inference_tunnel=tunnel_obj,
                store=self._store,
                logger=self._logger,
                idle_monitor=idle_monitor,
            )
            if hasattr(self._store, "save_telemetry"):
                try:
                    telemetry = build_live_telemetry(
                        session,
                        idle_monitor=idle_monitor,
                        agent_metrics=captured.get("agent_metrics"),
                        local_pid=os.getpid(),
                        warnings=readiness_obj.warnings,
                    )
                    self._store.save_telemetry(telemetry)
                except Exception as exc:
                    self._logger.warning("Ignoring error saving initial telemetry: %s", exc)
            if progress is not None:
                progress.start_stage(RunStage.READY)
                progress.finish_stage(RunStage.READY)
            return session
        except BaseException as exc:
            gw = captured.get("gateway")
            tn = captured.get("tunnel")
            if gw is not None:
                try:
                    gw.stop()
                except Exception:
                    pass
            if tn is not None:
                try:
                    tn.stop()
                except Exception:
                    pass
            if provision_succeeded:
                try:
                    stop_result = self._lifecycle.stop_session()
                    if isinstance(exc, LocalColabError):
                        exc.runtime_may_be_active = not stop_result.confirmed
                except Exception as stop_exc:
                    self._logger.warning(
                        "Failed to stop Colab runtime after post-provision error: %s",
                        stop_exc,
                    )
                    if isinstance(exc, LocalColabError):
                        exc.runtime_may_be_active = True
            raise

    def restart_phase4(
        self,
        *,
        active_session: ActiveGatewaySession | None = None,
        local_host: str = "127.0.0.1",
        allow_port_fallback: bool = True,
        transfer_mode: BuildTransferMode | None = None,
        on_build_progress: Callable[[BuildJobStatus, list[str]], None] | None = None,
        on_download_progress: Callable[[ModelDownloadStatus], None] | None = None,
        verify_tool_calling: bool = True,
        readiness_timeout: float = 30.0,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        progress: StageProgressReporter | None = None,
    ) -> tuple[ActiveGatewaySession, RestartDiff]:
        """Restart an active or previous session with preserved settings and a new API key."""
        active = self._store.get_active()
        previous = active if active is not None else self._store.get_last()
        if previous is None:
            raise InvalidStateError(
                summary="No active or previous LocalColab session found to restart.",
                suggested_fix="Start a new session with `localcolab run <model>`.",
            )

        was_disconnected = previous.status == SessionStatus.DISCONNECTED
        if active is not None:
            close_cb = active_session.close if active_session is not None else None
            self._lifecycle.stop_session(close_local_callback=close_cb)
        elif active_session is not None:
            active_session.close()

        resolved_transfer_mode = BuildTransferMode.AUTO
        if transfer_mode is not None:
            resolved_transfer_mode = transfer_mode
        elif previous.build_transfer_mode:
            try:
                resolved_transfer_mode = BuildTransferMode(previous.build_transfer_mode)
            except ValueError:
                resolved_transfer_mode = BuildTransferMode.AUTO

        session = self.run_phase4(
            previous.model_input,
            gpu=previous.requested_gpu,
            port=previous.local_port,
            local_host=local_host,
            allow_port_fallback=allow_port_fallback,
            hf_token_env=previous.hf_token_env,
            auth_mode=previous.auth_mode,
            transfer_mode=resolved_transfer_mode,
            on_build_progress=on_build_progress,
            on_download_progress=on_download_progress,
            verify_tool_calling=verify_tool_calling,
            readiness_timeout=readiness_timeout,
            request_timeout_seconds=request_timeout_seconds,
            progress=progress,
        )

        new_rec = session.outcome.phase3.provision.record
        build_res = session.outcome.phase3.build_result
        transfer_path = self._extract_transfer_path(build_res)

        gpu_changed = (
            previous.actual_gpu is not None
            and new_rec.actual_gpu is not None
            and previous.actual_gpu.upper() != new_rec.actual_gpu.upper()
        )
        quant_changed = (
            previous.selected_quant is not None
            and new_rec.selected_quant is not None
            and previous.selected_quant != new_rec.selected_quant
        )
        context_changed = (
            previous.selected_context is not None
            and new_rec.selected_context is not None
            and previous.selected_context != new_rec.selected_context
        )
        parallel_changed = (
            previous.parallel_slots is not None
            and new_rec.parallel_slots is not None
            and previous.parallel_slots != new_rec.parallel_slots
        )

        diff_notes: list[str] = []
        if was_disconnected:
            diff_notes.append(
                "Previous session was disconnected; did not claim recovery of the old runtime "
                "and created a fresh Colab session."
            )
        if gpu_changed:
            diff_notes.append(f"GPU changed from {previous.actual_gpu} to {new_rec.actual_gpu}.")
        if quant_changed:
            diff_notes.append(
                f"Quantization changed from {previous.selected_quant} to {new_rec.selected_quant}."
            )
        if context_changed:
            diff_notes.append(
                f"Context length changed from {previous.selected_context} to "
                f"{new_rec.selected_context}."
            )
        if parallel_changed:
            diff_notes.append(
                f"Parallel target changed from {previous.parallel_slots} to "
                f"{new_rec.parallel_slots}."
            )
        if build_res.reused_cache:
            diff_notes.append(
                f"Reused verified build '{build_res.entry.build_id}' via {transfer_path.value}."
            )
        else:
            diff_notes.append(
                f"Prepared new build '{build_res.entry.build_id}' via {transfer_path.value}."
            )

        diff = RestartDiff(
            previous_session_id=previous.session_id,
            previous_status=previous.status.value,
            was_disconnected=was_disconnected,
            gpu_changed=gpu_changed,
            previous_gpu=previous.actual_gpu,
            new_gpu=new_rec.actual_gpu,
            quant_changed=quant_changed,
            previous_quant=previous.selected_quant,
            new_quant=new_rec.selected_quant,
            context_changed=context_changed,
            previous_context=previous.selected_context,
            new_context=new_rec.selected_context,
            parallel_changed=parallel_changed,
            previous_parallel=previous.parallel_slots,
            new_parallel=new_rec.parallel_slots,
            build_reused_cache=bool(build_res.reused_cache),
            build_transfer_path=transfer_path,
            notes=diff_notes,
        )
        return (session, diff)
