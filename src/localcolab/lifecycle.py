"""Phase 1 session lifecycle coordinator for LocalColab.

Coordinates session provisioning, status inspection, verified termination,
automatic rollback on post-allocation failure, and restart with preserved
non-secret settings.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from localcolab.errors import (
    ColabCleanupError,
    ColabGpuUnavailableError,
    ColabProvisioningError,
    ColabQuotaError,
    InvalidInputError,
    InvalidStateError,
    LocalColabError,
)
from localcolab.logging import redact_secrets
from localcolab.models import (
    AuthMode,
    ColabAdapterProtocol,
    ColabSessionInfo,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
    SessionStoreProtocol,
    StopResult,
)
from localcolab.ssh_forward import check_tracked_pids_alive, terminate_tracked_pids


def generate_colab_session_name() -> str:
    """Generate a unique LocalColab-managed Colab session name."""
    return f"localcolab-{uuid.uuid4().hex[:8]}"


class SessionLifecycle:
    """Coordinates LocalColab session state transitions with `ColabAdapterProtocol`."""

    def __init__(
        self,
        store: SessionStoreProtocol,
        adapter: ColabAdapterProtocol,
        logger: logging.Logger | None = None,
    ) -> None:
        self._store = store
        self._adapter = adapter
        self._logger = logger or logging.getLogger(__name__)

    def _preserve_cleanup_unknown(
        self,
        record: SessionRecord,
        error: object,
        cleanup_detail: str,
    ) -> SessionRecord:
        """Persist `SessionStatus.CLEANUP_UNKNOWN` in active state when cleanup is unconfirmed."""
        unknown_record = record.model_copy(
            update={
                "status": SessionStatus.CLEANUP_UNKNOWN,
                "updated_at": datetime.now(UTC),
                "last_error": redact_secrets(f"{error} (cleanup unconfirmed: {cleanup_detail})"),
            }
        )
        return self._store.update_active(unknown_record)

    def start_session(
        self,
        model_input: str,
        *,
        gpu: str | None = None,
        gpu_candidates: Sequence[str] | None = None,
        port: int = 8080,
        hf_token_env: str | None = None,
        auth_mode: AuthMode = AuthMode.OAUTH2,
        post_provision_hook: Callable[[SessionRecord, ColabSessionInfo], None] | None = None,
    ) -> ProvisionOutcome:
        cleaned_model = model_input.strip()
        if not cleaned_model:
            raise InvalidInputError(
                summary="Model input must not be empty.",
                suggested_fix="Provide a Hugging Face model URL or repository ID.",
            )

        if not (1 <= port <= 65535):
            raise InvalidInputError(
                summary=f"Invalid local port {port}.",
                cause="Port must be an integer between 1 and 65535.",
                suggested_fix="Specify a valid local TCP port between 1 and 65535.",
            )

        normalized_candidates: list[str] | None = None
        if gpu_candidates is not None and len(gpu_candidates) > 0:
            normalized_candidates = [self._adapter.normalize_gpu(item) for item in gpu_candidates]
            normalized_gpu = normalized_candidates[0]
        elif gpu is not None:
            normalized_gpu = self._adapter.normalize_gpu(gpu)
        else:
            normalized_gpu = None

        self._adapter.detect_and_verify()
        self._adapter.check_auth()

        now = datetime.now(UTC)
        colab_session_name = generate_colab_session_name()
        record = SessionRecord(
            session_id=uuid.uuid4().hex,
            colab_session_name=colab_session_name,
            model_input=cleaned_model,
            requested_gpu=normalized_gpu,
            local_port=port,
            hf_token_env=hf_token_env,
            auth_mode=auth_mode,
            status=SessionStatus.PROVISIONING,
            managed_by_localcolab=True,
            created_at=now,
            updated_at=now,
        )

        self._store.begin_provisioning(record)

        fallback_notes: list[str] = []
        attempted_gpus: list[str] = []
        candidates_to_try: list[str | None] = (
            list(normalized_candidates) if normalized_candidates is not None else [normalized_gpu]
        )

        info: ColabSessionInfo | None = None
        try:
            for idx, candidate_gpu in enumerate(candidates_to_try):
                if candidate_gpu is not None:
                    attempted_gpus.append(candidate_gpu)
                try:
                    info = self._adapter.provision(colab_session_name, gpu=candidate_gpu)
                    if idx > 0 and candidate_gpu is not None:
                        fallback_notes.append(
                            f"Fell back to GPU {candidate_gpu} after earlier candidate(s) failed "
                            f"({', '.join(attempted_gpus[:-1])})."
                        )
                    break
                except (ColabGpuUnavailableError, ColabQuotaError) as exc:
                    has_more = idx + 1 < len(candidates_to_try) and not exc.runtime_may_be_active
                    if has_more:
                        next_gpu = candidates_to_try[idx + 1]
                        self._logger.warning(
                            "GPU candidate %s unavailable/unentitled (%s); falling back to %s.",
                            candidate_gpu,
                            exc.summary,
                            next_gpu,
                        )
                        fallback_notes.append(
                            f"GPU {candidate_gpu} unavailable ({exc.summary}); tried {next_gpu}."
                        )
                        continue
                    if len(attempted_gpus) > 1 and not exc.recovery_attempted:
                        exc.recovery_attempted = (
                            f"Tried fallback GPU order: {' -> '.join(attempted_gpus)}."
                        )
                    raise
        except (Exception, KeyboardInterrupt) as exc:
            is_interrupt = isinstance(exc, KeyboardInterrupt)
            may_be_active = is_interrupt or (
                isinstance(exc, LocalColabError) and exc.runtime_may_be_active
            )
            if may_be_active:
                self._logger.warning(
                    "Provisioning interrupted/failed with possible active runtime '%s'; "
                    "attempting best-effort cleanup.",
                    colab_session_name,
                )
                cleanup_detail = "Stop verification did not confirm removal."
                cleanup_confirmed = False
                try:
                    cleanup_res = self._adapter.stop_session(colab_session_name)
                    if cleanup_res.confirmed:
                        cleanup_confirmed = True
                        if isinstance(exc, LocalColabError):
                            exc.recovery_attempted = (
                                f"Best-effort cleanup confirmed removal of '{colab_session_name}'."
                            )
                            exc.runtime_may_be_active = False
                    else:
                        cleanup_detail = cleanup_res.message or cleanup_detail
                        if isinstance(exc, LocalColabError):
                            exc.recovery_attempted = (
                                f"Attempted best-effort cleanup of '{colab_session_name}', "
                                f"but removal was not confirmed: {cleanup_res.message}"
                            )
                except Exception as cleanup_exc:
                    cleanup_detail = str(cleanup_exc)
                    if isinstance(exc, LocalColabError):
                        exc.recovery_attempted = (
                            f"Attempted best-effort cleanup of '{colab_session_name}', "
                            f"which raised: {cleanup_exc}"
                        )

                if not cleanup_confirmed:
                    self._preserve_cleanup_unknown(
                        record,
                        exc if not is_interrupt else "Interrupted by user",
                        cleanup_detail,
                    )
                    raise

            self._store.mark_failed_and_clear_active(
                "Interrupted by user" if is_interrupt else str(exc)
            )
            raise

        assert info is not None
        provisioned_record = record.model_copy(
            update={
                "status": SessionStatus.PROVISIONED,
                "requested_gpu": attempted_gpus[-1] if attempted_gpus else normalized_gpu,
                "colab_endpoint": info.endpoint,
                "actual_gpu": info.hardware,
                "machine_shape": info.shape,
                "updated_at": datetime.now(UTC),
            }
        )
        provisioned_record = self._store.update_active(provisioned_record)

        if post_provision_hook is not None:
            try:
                post_provision_hook(provisioned_record, info)
            except (Exception, KeyboardInterrupt) as hook_exc:
                self._logger.warning(
                    "Post-provision hook failed/interrupted for '%s'; rolling back Colab runtime.",
                    colab_session_name,
                )
                cleanup_result: StopResult | None = None
                cleanup_error: Exception | None = None
                try:
                    cleanup_result = self._adapter.stop_session(
                        colab_session_name,
                        endpoint=info.endpoint,
                    )
                except Exception as exc:
                    cleanup_error = exc

                if cleanup_result is not None and cleanup_result.confirmed:
                    err_label = (
                        "Interrupted by user"
                        if isinstance(hook_exc, KeyboardInterrupt)
                        else str(hook_exc)
                    )
                    self._store.mark_failed_and_clear_active(err_label)
                    recovery_note = (
                        f"Automatically stopped and confirmed removal of Colab session "
                        f"'{colab_session_name}'."
                    )
                    if isinstance(hook_exc, KeyboardInterrupt):
                        raise
                    if isinstance(hook_exc, LocalColabError):
                        hook_exc.recovery_attempted = recovery_note
                        hook_exc.runtime_may_be_active = False
                        raise hook_exc
                    raise ColabProvisioningError(
                        summary=f"Post-provision setup failed: {hook_exc}",
                        cause=str(hook_exc),
                        recovery_attempted=recovery_note,
                        suggested_fix=("Resolve the setup failure and run `localcolab run` again."),
                        runtime_may_be_active=False,
                    ) from hook_exc

                cleanup_detail = (
                    str(cleanup_error)
                    if cleanup_error is not None
                    else (
                        cleanup_result.message
                        if cleanup_result is not None
                        else "Stop verification did not confirm removal."
                    )
                )
                self._preserve_cleanup_unknown(provisioned_record, hook_exc, cleanup_detail)
                if isinstance(hook_exc, KeyboardInterrupt):
                    raise
                raise ColabCleanupError(
                    summary=(
                        f"Post-provision setup failed and automatic cleanup of "
                        f"'{colab_session_name}' could not be confirmed."
                    ),
                    cause=f"Setup error: {hook_exc}; cleanup detail: {cleanup_detail}",
                    recovery_attempted=f"Attempted `colab stop -s {colab_session_name}`.",
                    suggested_fix=(
                        f"Run `colab stop -s {colab_session_name}` and verify with "
                        f"`colab sessions` that the runtime is terminated."
                    ),
                    runtime_may_be_active=True,
                ) from hook_exc

        return ProvisionOutcome(record=provisioned_record, colab_info=info, notes=fallback_notes)

    def get_status(self) -> tuple[SessionRecord | None, ColabSessionInfo | None]:
        record = self._store.get_active()
        if record is None:
            return (None, None)

        self._adapter.detect_and_verify()
        info = self._adapter.get_status(record.colab_session_name)
        return (record, info)

    def stop_session(
        self,
        *,
        close_local_callback: Callable[[], None] | None = None,
        stop_remote_server_callback: Callable[[], bool] | None = None,
    ) -> StopResult:
        record = self._store.get_active()
        if record is None:
            raise InvalidStateError(
                summary="No active LocalColab session to stop.",
                suggested_fix="Run `localcolab status` to inspect current session state.",
            )

        if not record.managed_by_localcolab:
            raise InvalidStateError(
                summary=f"Session '{record.colab_session_name}' is not managed by LocalColab.",
                suggested_fix=(
                    f"Manage this runtime directly with `colab stop -s "
                    f"{record.colab_session_name}`."
                ),
            )

        # Step 1: Immediate local access close (gateway, tunnel, tracked local PIDs).
        callback_ok = True
        if close_local_callback is not None:
            try:
                close_local_callback()
            except Exception as exc:
                callback_ok = False
                self._logger.warning("Local access close callback failed during stop: %s", exc)

        current_pid = os.getpid()
        updated_at = (
            record.updated_at
            if record.updated_at.tzinfo is not None
            else record.updated_at.replace(tzinfo=UTC)
        )
        stale_cutoff_epoch = updated_at.timestamp() + 2.0
        local_expected_starttimes = (
            {record.local_process_pid: record.local_process_starttime}
            if record.local_process_pid is not None and record.local_process_starttime is not None
            else {}
        )
        tunnel_expected_starttimes = dict(record.tunnel_pid_starttimes)
        combined_expected_starttimes = {
            **tunnel_expected_starttimes,
            **local_expected_starttimes,
        }

        tracked_pids: list[int] = []
        if record.local_process_pid is not None and record.local_process_pid != current_pid:
            tracked_pids.append(record.local_process_pid)
        for pid in record.tunnel_pids:
            if pid != current_pid and pid not in tracked_pids:
                tracked_pids.append(pid)

        terminated_local_pids: list[int] = []
        if record.local_process_pid is not None and record.local_process_pid != current_pid:
            term_proc, _ = terminate_tracked_pids(
                [record.local_process_pid],
                expected_starttimes=local_expected_starttimes,
                max_start_epoch=stale_cutoff_epoch,
            )
            terminated_local_pids.extend(term_proc)

        tunnel_targets = [
            pid
            for pid in record.tunnel_pids
            if pid != current_pid and pid not in terminated_local_pids
        ]
        if tunnel_targets:
            still_alive_tunnels = check_tracked_pids_alive(
                tunnel_targets,
                expected_starttimes=tunnel_expected_starttimes,
                max_start_epoch=stale_cutoff_epoch,
                verify_executable=True,
            )
            if still_alive_tunnels:
                term_tunnels, _ = terminate_tracked_pids(
                    still_alive_tunnels,
                    expected_starttimes=tunnel_expected_starttimes,
                    max_start_epoch=stale_cutoff_epoch,
                )
                for pid in term_tunnels:
                    if pid not in terminated_local_pids:
                        terminated_local_pids.append(pid)

        # Step 2: Best-effort remote server stop (errors never block runtime release).
        remote_server_stopped: bool | None = None
        if stop_remote_server_callback is not None:
            try:
                remote_server_stopped = bool(stop_remote_server_callback())
            except Exception as exc:
                remote_server_stopped = False
                self._logger.warning(
                    "Best-effort remote llama-server stop failed for '%s': %s",
                    record.colab_session_name,
                    exc,
                )

        # Step 3: Immediate remote runtime release via official colab-cli.
        self._adapter.detect_and_verify()
        stop_result = self._adapter.stop_session(
            record.colab_session_name,
            endpoint=record.colab_endpoint,
        )

        # Step 4: Exact tracked-PID orphan check (never broad process killers).
        orphaned_pids = check_tracked_pids_alive(
            tracked_pids,
            expected_starttimes=combined_expected_starttimes,
            max_start_epoch=stale_cutoff_epoch,
            verify_executable=True,
        )
        local_access_closed = callback_ok and (len(orphaned_pids) == 0)

        next_action: str | None = stop_result.next_action
        if not stop_result.confirmed and not next_action:
            next_action = (
                f"Run `colab stop -s {record.colab_session_name}` manually and verify "
                f"with `colab sessions`."
            )

        enriched_result = stop_result.model_copy(
            update={
                "local_access_closed": local_access_closed,
                "terminated_local_pids": terminated_local_pids,
                "remote_server_stopped": remote_server_stopped,
                "orphan_check_performed": True,
                "orphaned_pids": orphaned_pids,
                "next_action": next_action,
            }
        )

        # Step 5: Clear active state ONLY if confirmed; otherwise mark CLEANUP_UNKNOWN.
        if enriched_result.confirmed:
            self._store.clear_active(SessionStatus.STOPPED)
            return enriched_result

        unknown_record = record.model_copy(
            update={
                "status": SessionStatus.CLEANUP_UNKNOWN,
                "updated_at": datetime.now(UTC),
                "last_error": redact_secrets(enriched_result.message),
            }
        )
        self._store.update_active(unknown_record)
        raise ColabCleanupError(
            summary=(
                f"Could not confirm termination of Colab session '{record.colab_session_name}'."
            ),
            cause=enriched_result.message,
            recovery_attempted=f"Ran `colab stop -s {record.colab_session_name}`.",
            suggested_fix=(
                next_action
                or (
                    f"Run `colab stop -s {record.colab_session_name}` manually and verify "
                    f"with `colab sessions`."
                )
            ),
            runtime_may_be_active=True,
        )

    def restart_session(self) -> ProvisionOutcome:
        active = self._store.get_active()
        previous = active if active is not None else self._store.get_last()
        if previous is None:
            raise InvalidStateError(
                summary="No active or previous LocalColab session found to restart.",
                suggested_fix="Start a new session with `localcolab run <model>`.",
            )

        if active is not None:
            self.stop_session()

        outcome = self.start_session(
            previous.model_input,
            gpu=previous.requested_gpu,
            port=previous.local_port,
            hf_token_env=previous.hf_token_env,
            auth_mode=previous.auth_mode,
        )

        if (
            previous.actual_gpu is not None
            and outcome.record.actual_gpu is not None
            and previous.actual_gpu.upper() != outcome.record.actual_gpu.upper()
        ):
            outcome = outcome.model_copy(
                update={
                    "gpu_changed": True,
                    "notes": [
                        *outcome.notes,
                        (
                            f"Allocated GPU changed from {previous.actual_gpu} "
                            f"to {outcome.record.actual_gpu}."
                        ),
                    ],
                }
            )

        return outcome
