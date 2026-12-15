"""Batch 2 security regression tests for runtime lifecycle cleanup (LC-H5, LC-M11)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from localcolab.colab_cli import ColabCliAdapter, CommandTimeoutError
from localcolab.errors import ColabProvisioningError
from localcolab.lifecycle import SessionLifecycle
from localcolab.models import AuthMode, CommandResult, SessionStatus
from localcolab.state import SessionStore


class _SequenceRunner:
    """Deterministic in-memory CommandRunner for lifecycle/adapter regression tests."""

    def __init__(self, responses: list[CommandResult | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[str]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        _ = (input_text, timeout, env)
        self.calls.append(list(args))
        if not self._responses:
            raise AssertionError(f"Unexpected command invocation: {args}")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _make_fake_colab_bin(tmp_path: Path) -> Path:
    binary = tmp_path / "colab"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    return binary


def test_provision_post_new_metadata_error_marks_runtime_may_be_active_true(
    tmp_path: Path,
) -> None:
    """LC-H5: metadata errors after `colab new` succeeds must set runtime_may_be_active=True."""
    binary = _make_fake_colab_bin(tmp_path)

    # Case 1: `colab new` exits 0, then `get_status` times out.
    runner_status_timeout = _SequenceRunner(
        [
            CommandResult(args=("colab", "new"), returncode=0, stdout="Created\n", stderr=""),
            CommandTimeoutError("Command timed out after 30.0s: colab status -s lc-test"),
        ]
    )
    adapter1 = ColabCliAdapter(
        binary_path=binary,
        auth_mode=AuthMode.OAUTH2,
        runner=runner_status_timeout,
    )
    with pytest.raises(ColabProvisioningError) as exc_info_1:
        adapter1.provision("lc-test", gpu="T4")
    assert exc_info_1.value.runtime_may_be_active is True

    # Case 2: `colab new` exits 0, `get_status` returns None, then `list_sessions` fails.
    runner_sessions_fail = _SequenceRunner(
        [
            CommandResult(args=("colab", "new"), returncode=0, stdout="Created\n", stderr=""),
            CommandResult(
                args=("colab", "status"),
                returncode=1,
                stdout="",
                stderr="session not found",
            ),
            CommandTimeoutError("Command timed out after 30.0s: colab sessions"),
        ]
    )
    adapter2 = ColabCliAdapter(
        binary_path=binary,
        auth_mode=AuthMode.OAUTH2,
        runner=runner_sessions_fail,
    )
    with pytest.raises(ColabProvisioningError) as exc_info_2:
        adapter2.provision("lc-test", gpu="T4")
    assert exc_info_2.value.runtime_may_be_active is True


def test_provision_unconfirmed_cleanup_preserves_cleanup_unknown_state(
    tmp_path: Path,
) -> None:
    """LC-M11: unconfirmed cleanup after provisioning failure must preserve CLEANUP_UNKNOWN."""
    binary = _make_fake_colab_bin(tmp_path)
    store = SessionStore(tmp_path / "state")

    # Sequence through ColabCliAdapter + SessionLifecycle:
    # 1. detect_and_verify() -> colab --version
    # 2. check_auth() -> colab sessions
    # 3. provision() -> colab new (rc=0)
    # 4. provision() -> colab status (timeout -> LC-H5 marks runtime_may_be_active=True)
    # 5. lifecycle cleanup -> stop_session() -> colab stop times out (unconfirmed)
    # 6. subsequent manual `stop_session()` -> detect_and_verify + stop + status + sessions
    runner = _SequenceRunner(
        [
            CommandResult(
                args=("colab", "version"), returncode=0, stdout="Version: 0.8.1\n", stderr=""
            ),
            CommandResult(args=("colab", "sessions"), returncode=0, stdout="", stderr=""),
            CommandResult(args=("colab", "new"), returncode=0, stdout="Created\n", stderr=""),
            CommandTimeoutError("Command timed out after 30.0s: colab status"),
            CommandTimeoutError("Command timed out after 60.0s: colab stop"),
            CommandResult(
                args=("colab", "version"), returncode=0, stdout="Version: 0.8.1\n", stderr=""
            ),
            CommandResult(args=("colab", "stop"), returncode=0, stdout="Stopped\n", stderr=""),
            CommandResult(
                args=("colab", "status"),
                returncode=1,
                stdout="",
                stderr="session not found",
            ),
            CommandResult(args=("colab", "sessions"), returncode=0, stdout="", stderr=""),
        ]
    )
    adapter = ColabCliAdapter(
        binary_path=binary,
        auth_mode=AuthMode.OAUTH2,
        runner=runner,
    )
    lifecycle = SessionLifecycle(store=store, adapter=adapter)

    with pytest.raises(ColabProvisioningError) as exc_info:
        lifecycle.start_session("org/model", gpu="T4")

    assert exc_info.value.runtime_may_be_active is True

    active = store.get_active()
    assert active is not None
    assert active.status == SessionStatus.CLEANUP_UNKNOWN
    assert store.active_file.is_file()
    assert active.last_error is not None
    assert "cleanup unconfirmed" in active.last_error

    # Later `stop_session()` can still find the CLEANUP_UNKNOWN runtime and release it.
    stop_res = lifecycle.stop_session()
    assert stop_res.confirmed is True
    assert store.get_active() is None

    # Also verify that if adapter.stop_session raises during best-effort cleanup,
    # CLEANUP_UNKNOWN is still preserved in active_session.json.
    store2 = SessionStore(tmp_path / "state2")
    runner2 = _SequenceRunner(
        [
            CommandResult(
                args=("colab", "version"), returncode=0, stdout="Version: 0.8.1\n", stderr=""
            ),
            CommandResult(args=("colab", "sessions"), returncode=0, stdout="", stderr=""),
            CommandResult(args=("colab", "new"), returncode=0, stdout="Created\n", stderr=""),
            CommandTimeoutError("Command timed out after 30.0s: colab status"),
            RuntimeError("unexpected stop crash"),
        ]
    )
    lifecycle2 = SessionLifecycle(
        store=store2,
        adapter=ColabCliAdapter(binary_path=binary, auth_mode=AuthMode.OAUTH2, runner=runner2),
    )
    with pytest.raises(ColabProvisioningError) as exc_info2:
        lifecycle2.start_session("org/model", gpu="T4")
    assert exc_info2.value.runtime_may_be_active is True
    active2 = store2.get_active()
    assert active2 is not None
    assert active2.status == SessionStatus.CLEANUP_UNKNOWN
