"""Unit tests for `localcolab.state`."""

from __future__ import annotations

import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from localcolab.errors import InvalidStateError, SessionConflictError
from localcolab.logging import REDACTED
from localcolab.models import AuthMode, SessionRecord, SessionStatus, SessionStoreProtocol
from localcolab.protocol import BuildTransferPath, MetricQuality, RuntimeTelemetrySnapshot
from localcolab.state import SessionStore


def _make_record(
    *,
    session_id: str = "sess-001",
    colab_session_name: str = "localcolab-001",
    status: SessionStatus = SessionStatus.PROVISIONING,
    updated_at: datetime | None = None,
) -> SessionRecord:
    now = updated_at or datetime.now(UTC)
    return SessionRecord(
        session_id=session_id,
        colab_session_name=colab_session_name,
        model_input="org/model",
        requested_gpu="T4",
        auth_mode=AuthMode.OAUTH2,
        status=status,
        created_at=now,
        updated_at=now,
    )


def test_session_store_begin_update_clear_and_permissions(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    store: SessionStoreProtocol = SessionStore(state_dir)

    assert store.get_active() is None
    assert store.get_last() is None

    initial_time = datetime.now(UTC) - timedelta(seconds=10)
    record = _make_record(updated_at=initial_time)
    started = store.begin_provisioning(record)
    assert started.session_id == "sess-001"

    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((state_dir / "active_session.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((state_dir / "last_session.json").stat().st_mode) == 0o600

    # Single active session conflict enforcement
    with pytest.raises(SessionConflictError):
        store.begin_provisioning(_make_record(session_id="sess-002"))

    # Update active refreshes updated_at
    updated = store.update_active(
        started.model_copy(update={"status": SessionStatus.PROVISIONED, "actual_gpu": "T4"})
    )
    assert updated.status is SessionStatus.PROVISIONED
    assert updated.actual_gpu == "T4"
    assert updated.updated_at > initial_time

    active = store.get_active()
    assert active is not None
    assert active.status is SessionStatus.PROVISIONED

    # Clear active transitions last_session and removes active_session.json
    cleared = store.clear_active(final_status=SessionStatus.STOPPED)
    assert cleared is not None
    assert cleared.status is SessionStatus.STOPPED
    assert store.get_active() is None
    assert not (state_dir / "active_session.json").exists()

    last = store.get_last()
    assert last is not None
    assert last.status is SessionStatus.STOPPED

    # Clearing when already empty is a no-op returning None
    assert store.clear_active() is None


def test_mark_failed_and_clear_active_redacts_and_unblocks_next_session(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    store.begin_provisioning(_make_record(session_id="sess-fail"))

    failed = store.mark_failed_and_clear_active(
        "Provisioning failed: Authorization: Bearer secret_tok_999 hf_abcdefghij12345"
    )
    assert failed is not None
    assert failed.status is SessionStatus.FAILED
    assert failed.last_error is not None
    assert "secret_tok_999" not in failed.last_error
    assert "hf_abcdefghij12345" not in failed.last_error
    assert REDACTED in failed.last_error

    # Failed provisioning MUST NOT leave an active session behind
    assert store.get_active() is None
    assert not (tmp_path / "state" / "active_session.json").exists()

    last = store.get_last()
    assert last is not None
    assert last.status is SessionStatus.FAILED

    # Subsequent session can now begin provisioning cleanly
    next_rec = store.begin_provisioning(_make_record(session_id="sess-next"))
    assert next_rec.session_id == "sess-next"


def test_update_active_without_active_session_raises_invalid_state(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    with pytest.raises(InvalidStateError) as exc_info:
        store.update_active(_make_record())
    assert "localcolab run" in exc_info.value.suggested_fix


def test_update_active_redacts_last_error(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    started = store.begin_provisioning(_make_record(session_id="sess-redact"))
    updated = store.update_active(
        started.model_copy(
            update={"last_error": "cleanup failed with Bearer tok_secret_123 hf_abcdefghij12345"}
        )
    )
    assert updated.last_error is not None
    assert "tok_secret_123" not in updated.last_error
    assert "hf_abcdefghij12345" not in updated.last_error
    assert REDACTED in updated.last_error


def test_corrupted_state_file_raises_invalid_state(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "active_session.json").write_text("{not valid json", encoding="utf-8")

    store = SessionStore(state_dir)
    with pytest.raises(InvalidStateError, match="invalid or unreadable"):
        store.get_active()


def test_session_record_forbids_extra_secret_fields() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError):
        SessionRecord.model_validate(
            {
                "session_id": "sess-001",
                "colab_session_name": "localcolab-001",
                "model_input": "org/model",
                "created_at": now,
                "updated_at": now,
                "hf_token": "hf_secretvalue123456",
            }
        )


def test_telemetry_save_load_clear_and_session_cleanup(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    store = SessionStore(state_dir)
    assert store.telemetry_file == state_dir / "telemetry.json"
    assert store.load_telemetry() is None

    now = datetime.now(UTC)
    snapshot = RuntimeTelemetrySnapshot(
        session_id="sess-tel-1",
        captured_at=now,
        local_base_url="http://127.0.0.1:8080/v1",
        connection_healthy=True,
        connection_detail="Bearer super_secret_token_should_redact",
        gpu_name="Tesla T4",
        vram_total_mib=15360,
        vram_used_mib=2048,
        vram_quality=MetricQuality.MEASURED,
        build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
        build_transfer_path=BuildTransferPath.GITHUB_RELEASE,
        recent_warnings=["leaked hf_AbCdEfGhIjKlMnOpQrSt"],
        recent_errors=["X-LocalColab-Control-Secret: secret_ctrl_xyz"],
    )
    store.save_telemetry(snapshot)
    assert store.telemetry_file.exists()
    assert stat.S_IMODE(store.telemetry_file.stat().st_mode) == 0o600

    loaded = store.load_telemetry()
    assert loaded is not None
    assert loaded.session_id == "sess-tel-1"
    assert loaded.vram_quality is MetricQuality.MEASURED
    assert "super_secret_token_should_redact" not in (loaded.connection_detail or "")
    assert "hf_AbCdEfGhIjKlMnOpQrSt" not in loaded.recent_warnings[0]
    assert "secret_ctrl_xyz" not in loaded.recent_errors[0]
    assert REDACTED in loaded.recent_errors[0]

    # Corrupt telemetry returns None gracefully
    store.telemetry_file.write_text("{broken json", encoding="utf-8")
    assert store.load_telemetry() is None

    # clear_telemetry removes file
    store.save_telemetry(snapshot)
    assert store.telemetry_file.exists()
    store.clear_telemetry()
    assert not store.telemetry_file.exists()

    # clear_active removes telemetry too
    store.begin_provisioning(_make_record(session_id="sess-clear-1"))
    store.save_telemetry(snapshot)
    assert store.telemetry_file.exists()
    store.clear_active(final_status=SessionStatus.STOPPED)
    assert not store.telemetry_file.exists()

    # mark_failed_and_clear_active removes telemetry too
    store.begin_provisioning(_make_record(session_id="sess-fail-1"))
    store.save_telemetry(snapshot)
    assert store.telemetry_file.exists()
    store.mark_failed_and_clear_active("boom")
    assert not store.telemetry_file.exists()
