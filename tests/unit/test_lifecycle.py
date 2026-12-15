"""Unit tests for `localcolab.lifecycle` using in-memory fakes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from localcolab.errors import (
    ColabAuthError,
    ColabCleanupError,
    ColabGpuUnavailableError,
    ColabProvisioningError,
    ColabQuotaError,
    InvalidInputError,
    InvalidStateError,
    SessionConflictError,
)
from localcolab.lifecycle import SessionLifecycle, generate_colab_session_name
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ExecResult,
    SessionRecord,
    SessionStatus,
    StopResult,
)


class InMemorySessionStore:
    """Fake `SessionStoreProtocol` for isolated lifecycle testing."""

    def __init__(self) -> None:
        self.active: SessionRecord | None = None
        self.last: SessionRecord | None = None
        self.history: list[SessionRecord] = []

    def get_active(self) -> SessionRecord | None:
        return self.active

    def get_last(self) -> SessionRecord | None:
        return self.last

    def begin_provisioning(self, record: SessionRecord) -> SessionRecord:
        if self.active is not None:
            raise SessionConflictError(
                f"Session '{self.active.colab_session_name}' is already active."
            )
        self.active = record
        self.history.append(record)
        return record

    def update_active(self, record: SessionRecord) -> SessionRecord:
        if self.active is None:
            raise InvalidStateError("No active session.", suggested_fix="Start a session first.")
        self.active = record
        self.history.append(record)
        return record

    def mark_failed_and_clear_active(self, error_summary: str) -> SessionRecord | None:
        if self.active is None:
            return None
        failed = self.active.model_copy(
            update={"status": SessionStatus.FAILED, "last_error": error_summary}
        )
        self.last = failed
        self.active = None
        self.history.append(failed)
        return failed

    def clear_active(
        self, final_status: SessionStatus = SessionStatus.STOPPED
    ) -> SessionRecord | None:
        if self.active is None:
            return None
        cleared = self.active.model_copy(update={"status": final_status})
        self.last = cleared
        self.active = None
        self.history.append(cleared)
        return cleared


class FakeColabAdapter:
    """Fake `ColabAdapterProtocol` for isolated lifecycle testing."""

    def __init__(self) -> None:
        self.provision_results: list[ColabSessionInfo | Exception] = []
        self.stop_results: list[StopResult | Exception] = []
        self.status_map: dict[str, ColabSessionInfo | None] = {}
        self.provision_calls: list[tuple[str, str | None]] = []
        self.stop_calls: list[tuple[str, str | None]] = []
        self.verify_calls: int = 0
        self.auth_error: Exception | None = None
        self.auth_calls: int = 0

    def detect_and_verify(self) -> str:
        self.verify_calls += 1
        return "0.8.1"

    def check_auth(self, *, timeout: float = 15.0) -> None:
        _ = timeout
        self.auth_calls += 1
        if self.auth_error is not None:
            raise self.auth_error

    def check_version(self) -> str:
        return "0.8.1"

    def get_auth_guidance(self) -> str:
        return "Use official OAuth2 or ADC."

    def normalize_gpu(self, gpu: str) -> str:
        cleaned = gpu.strip().upper()
        if cleaned not in {"T4", "L4", "G4", "A100", "H100"}:
            raise ColabGpuUnavailableError(f"Unsupported GPU '{gpu}'.")
        return cleaned

    def provision(
        self,
        session_name: str,
        gpu: str | None = None,
        *,
        high_mem: bool = False,
        timeout: float = 180.0,
    ) -> ColabSessionInfo:
        self.provision_calls.append((session_name, gpu))
        if not self.provision_results:
            info = ColabSessionInfo(
                name=session_name,
                endpoint="m-s-default",
                hardware=gpu or "T4",
                shape="STANDARD",
                variant="GPU",
                status="IDLE (0s)",
            )
            self.status_map[session_name] = info
            return info
        nxt = self.provision_results.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        info = nxt.model_copy(update={"name": session_name})
        self.status_map[session_name] = info
        return info

    def list_sessions(self) -> list[ColabSessionInfo]:
        return [s for s in self.status_map.values() if s is not None]

    def get_status(self, session_name: str) -> ColabSessionInfo | None:
        return self.status_map.get(session_name)

    def exec_code(
        self,
        session_name: str,
        *,
        code: str | None = None,
        file_path: Path | None = None,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        return ExecResult(returncode=0, stdout="", stderr="")

    def exec_ssh_command(
        self,
        session_name: str,
        command: Sequence[str],
        *,
        identity: Path | None = None,
        force: bool = False,
        timeout: float = 60.0,
    ) -> ExecResult:
        return ExecResult(returncode=0, stdout="", stderr="")

    def upload_file(
        self,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout: float = 300.0,
    ) -> None:
        return None

    def download_file(
        self,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        timeout: float = 300.0,
    ) -> None:
        return None

    def list_files(self, session_name: str, remote_path: str = "content") -> list[str]:
        return []

    def remove_file(self, session_name: str, remote_path: str) -> None:
        return None

    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        return ["colab", "ssh", "--proxy-mode", "-s", session_name]

    def stop_session(
        self,
        session_name: str,
        *,
        endpoint: str | None = None,
    ) -> StopResult:
        self.stop_calls.append((session_name, endpoint))
        if not self.stop_results:
            self.status_map.pop(session_name, None)
            return StopResult(
                session_name=session_name,
                confirmed=True,
                message="Stopped.",
                still_active_on_backend=False,
            )
        nxt = self.stop_results.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        if nxt.confirmed:
            self.status_map.pop(session_name, None)
        return nxt.model_copy(update={"session_name": session_name})


def test_generate_colab_session_name_format() -> None:
    name = generate_colab_session_name()
    assert re.fullmatch(r"localcolab-[0-9a-f]{8}", name)


def test_start_session_happy_path() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    outcome = lifecycle.start_session(
        "  Qwen/Qwen2.5-7B-Instruct-GGUF  ",
        gpu="l4",
        port=9090,
        hf_token_env="HF_TOKEN",
        auth_mode=AuthMode.ADC,
    )

    assert outcome.record.status == SessionStatus.PROVISIONED
    assert outcome.record.model_input == "Qwen/Qwen2.5-7B-Instruct-GGUF"
    assert outcome.record.requested_gpu == "L4"
    assert outcome.record.actual_gpu == "L4"
    assert outcome.record.colab_endpoint == "m-s-default"
    assert outcome.record.local_port == 9090
    assert outcome.record.hf_token_env == "HF_TOKEN"
    assert outcome.record.auth_mode == AuthMode.ADC
    assert outcome.record.managed_by_localcolab is True
    assert store.get_active() == outcome.record
    assert adapter.verify_calls == 1


def test_start_session_validates_inputs() -> None:
    lifecycle = SessionLifecycle(store=InMemorySessionStore(), adapter=FakeColabAdapter())

    with pytest.raises(InvalidInputError):
        lifecycle.start_session("   ")

    with pytest.raises(InvalidInputError):
        lifecycle.start_session("org/model", port=0)

    with pytest.raises(InvalidInputError):
        lifecycle.start_session("org/model", port=70000)

    with pytest.raises(ColabGpuUnavailableError):
        lifecycle.start_session("org/model", gpu="INVALID")


def test_start_session_enforces_single_active_session() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    lifecycle.start_session("org/model-a", gpu="T4")
    with pytest.raises(SessionConflictError):
        lifecycle.start_session("org/model-b", gpu="T4")


def test_failed_provisioning_never_leaves_active_session() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    adapter.provision_results.append(ColabQuotaError(runtime_may_be_active=False))
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    with pytest.raises(ColabQuotaError):
        lifecycle.start_session("org/model", gpu="T4")

    assert store.get_active() is None
    assert store.get_last() is not None
    assert store.get_last().status == SessionStatus.FAILED  # type: ignore[union-attr]
    assert adapter.stop_calls == []


def test_timeout_during_provisioning_attempts_best_effort_cleanup() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    adapter.provision_results.append(
        ColabProvisioningError(
            summary="Timed out waiting for Colab.",
            suggested_fix="Check sessions.",
            runtime_may_be_active=True,
        )
    )
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    with pytest.raises(ColabProvisioningError) as exc_info:
        lifecycle.start_session("org/model", gpu="T4")

    assert store.get_active() is None
    assert len(adapter.stop_calls) == 1
    assert exc_info.value.runtime_may_be_active is False
    assert exc_info.value.recovery_attempted is not None


def test_post_provision_hook_failure_triggers_automatic_rollback() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    def failing_hook(_record: SessionRecord, _info: ColabSessionInfo) -> None:
        raise RuntimeError("Agent upload failed")

    with pytest.raises(ColabProvisioningError) as exc_info:
        lifecycle.start_session("org/model", gpu="T4", post_provision_hook=failing_hook)

    assert store.get_active() is None
    assert len(adapter.stop_calls) == 1
    assert exc_info.value.runtime_may_be_active is False
    assert "Automatically stopped" in (exc_info.value.recovery_attempted or "")


def test_post_provision_hook_failure_with_unconfirmed_cleanup_raises_cleanup_error() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    adapter.stop_results.append(
        StopResult(
            session_name="placeholder",
            confirmed=False,
            message="Still active on backend.",
            still_active_on_backend=True,
        )
    )
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    def failing_hook(_record: SessionRecord, _info: ColabSessionInfo) -> None:
        raise RuntimeError("SSH bootstrap failed")

    with pytest.raises(ColabCleanupError) as exc_info:
        lifecycle.start_session("org/model", gpu="T4", post_provision_hook=failing_hook)

    active = store.get_active()
    assert active is not None
    assert active.status == SessionStatus.CLEANUP_UNKNOWN
    assert exc_info.value.runtime_may_be_active is True
    assert f"colab stop -s {active.colab_session_name}" in exc_info.value.suggested_fix


def test_get_status_none_and_active() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    assert lifecycle.get_status() == (None, None)

    outcome = lifecycle.start_session("org/model", gpu="T4")
    record, info = lifecycle.get_status()
    assert record == outcome.record
    assert info is not None
    assert info.endpoint == "m-s-default"


def test_stop_session_confirmed_and_unconfirmed_and_errors() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    with pytest.raises(InvalidStateError):
        lifecycle.stop_session()

    outcome = lifecycle.start_session("org/model", gpu="T4")
    stop_res = lifecycle.stop_session()
    assert stop_res.confirmed is True
    assert store.get_active() is None
    assert store.get_last() is not None
    assert store.get_last().status == SessionStatus.STOPPED  # type: ignore[union-attr]
    assert adapter.stop_calls[-1] == (outcome.record.colab_session_name, "m-s-default")

    # Unconfirmed stop sets CLEANUP_UNKNOWN and raises ColabCleanupError
    outcome2 = lifecycle.start_session("org/model", gpu="T4")
    adapter.stop_results.append(
        StopResult(
            session_name=outcome2.record.colab_session_name,
            confirmed=False,
            message="Backend still lists session.",
            still_active_on_backend=True,
        )
    )
    with pytest.raises(ColabCleanupError) as exc_info:
        lifecycle.stop_session()

    assert store.get_active() is not None
    assert store.get_active().status == SessionStatus.CLEANUP_UNKNOWN  # type: ignore[union-attr]
    assert exc_info.value.runtime_may_be_active is True
    assert f"colab stop -s {outcome2.record.colab_session_name}" in exc_info.value.suggested_fix


def test_restart_session_preserves_settings_and_detects_gpu_change() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    adapter.provision_results = [
        ColabSessionInfo(
            name="unused",
            endpoint="m-s-1",
            hardware="T4",
            shape="STANDARD",
            variant="GPU",
        ),
        ColabSessionInfo(
            name="unused",
            endpoint="m-s-2",
            hardware="L4",
            shape="STANDARD",
            variant="GPU",
        ),
    ]
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    with pytest.raises(InvalidStateError):
        lifecycle.restart_session()

    first = lifecycle.start_session(
        "org/model",
        gpu=None,
        port=8123,
        hf_token_env="MY_HF_TOKEN",
        auth_mode=AuthMode.ADC,
    )
    restarted = lifecycle.restart_session()

    assert len(adapter.stop_calls) == 1
    assert adapter.stop_calls[0][0] == first.record.colab_session_name
    assert restarted.record.model_input == "org/model"
    assert restarted.record.local_port == 8123
    assert restarted.record.hf_token_env == "MY_HF_TOKEN"
    assert restarted.record.auth_mode == AuthMode.ADC
    assert restarted.record.actual_gpu == "L4"
    assert restarted.gpu_changed is True
    assert any("T4" in note and "L4" in note for note in restarted.notes)


def test_restart_from_last_session_with_same_gpu() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    lifecycle.start_session("org/model", gpu="T4")
    lifecycle.stop_session()
    assert store.get_active() is None

    restarted = lifecycle.restart_session()
    assert restarted.record.actual_gpu == "T4"
    assert restarted.gpu_changed is False
    assert restarted.notes == []


def test_start_session_fails_fast_on_pre_auth_check_without_provisioning() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    adapter.auth_error = ColabAuthError(
        summary="Auth required.",
        suggested_fix="Run `colab sessions` interactively.",
    )
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    with pytest.raises(ColabAuthError):
        lifecycle.start_session("org/model", gpu="T4")

    assert adapter.auth_calls == 1
    assert adapter.provision_calls == []
    assert store.get_active() is None
    assert store.get_last() is None


def test_start_session_gpu_candidates_falls_back_in_order() -> None:
    store = InMemorySessionStore()
    adapter = FakeColabAdapter()
    adapter.provision_results = [
        ColabGpuUnavailableError("T4 unavailable"),
        ColabQuotaError("L4 quota limit"),
        ColabSessionInfo(
            name="unused",
            endpoint="m-s-a100",
            hardware="A100",
            shape="HIGHMEM",
            variant="GPU",
        ),
    ]
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    outcome = lifecycle.start_session("org/model", gpu_candidates=["T4", "L4", "A100"])
    assert [gpu for _, gpu in adapter.provision_calls] == ["T4", "L4", "A100"]
    assert outcome.record.requested_gpu == "A100"
    assert outcome.record.actual_gpu == "A100"
    assert any("A100" in note for note in outcome.notes)
