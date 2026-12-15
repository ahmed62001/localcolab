"""Atomic, locked local session state persistence for LocalColab."""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock
from pydantic import ValidationError

from localcolab.config import ensure_secure_dir
from localcolab.errors import InvalidStateError, SessionConflictError
from localcolab.logging import SecretRegistry, redact_secrets
from localcolab.models import SessionRecord, SessionStatus
from localcolab.protocol import RuntimeTelemetrySnapshot


class SessionStore:
    """File-backed session store enforcing single-active-session semantics."""

    def __init__(
        self,
        state_dir: Path,
        *,
        secret_registry: SecretRegistry | None = None,
    ) -> None:
        self.state_dir = state_dir
        self.active_file = state_dir / "active_session.json"
        self.last_file = state_dir / "last_session.json"
        self.telemetry_file = state_dir / "telemetry.json"
        self.lock_file = state_dir / ".session.lock"
        self._secret_registry = secret_registry

    def _redact(self, text: str) -> str:
        extra = self._secret_registry.values() if self._secret_registry is not None else ()
        return redact_secrets(text, extra_secrets=extra)

    def _acquire_lock(self) -> FileLock:
        ensure_secure_dir(self.state_dir)
        return FileLock(str(self.lock_file))

    def _write_json_atomic(self, target: Path, payload: str) -> None:
        ensure_secure_dir(target.parent)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _write_record(self, target: Path, record: SessionRecord) -> None:
        self._write_json_atomic(target, record.model_dump_json(indent=2) + "\n")

    def _read_record(self, path: Path) -> SessionRecord | None:
        if not path.exists():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
            return SessionRecord.model_validate_json(raw)
        except (OSError, ValidationError, ValueError) as exc:
            raise InvalidStateError(
                f"Stored session state file is invalid or unreadable: {path.name}.",
                cause=str(exc),
                suggested_fix=(
                    f"Inspect or remove {path} after checking `colab sessions` for active runtimes."
                ),
            ) from exc

    def get_active(self) -> SessionRecord | None:
        """Return the active session record if one exists, else None."""
        with self._acquire_lock():
            return self._read_record(self.active_file)

    def get_last(self) -> SessionRecord | None:
        """Return the last recorded session record if one exists, else None."""
        with self._acquire_lock():
            return self._read_record(self.last_file)

    def begin_provisioning(self, record: SessionRecord) -> SessionRecord:
        """Record a new active session or fail if another session is already active."""
        with self._acquire_lock():
            existing = self._read_record(self.active_file)
            if existing is not None:
                raise SessionConflictError(
                    summary=(
                        f"Another LocalColab session is already active "
                        f"({existing.colab_session_name}, status={existing.status.value})."
                    ),
                    cause=f"Found existing active session file at {self.active_file}.",
                )
            if record.last_error is not None:
                record = record.model_copy(update={"last_error": self._redact(record.last_error)})
            self._write_record(self.active_file, record)
            self._write_record(self.last_file, record)
            return record

    def update_active(self, record: SessionRecord) -> SessionRecord:
        """Update the active session record and refresh `updated_at` in UTC."""
        with self._acquire_lock():
            if not self.active_file.exists():
                raise InvalidStateError(
                    summary="No active LocalColab session exists to update.",
                    suggested_fix="Start a new session with `localcolab run` first.",
                )
            updates: dict[str, object] = {"updated_at": datetime.now(UTC)}
            if record.last_error is not None:
                updates["last_error"] = self._redact(record.last_error)
            updated = record.model_copy(update=updates)
            self._write_record(self.active_file, updated)
            self._write_record(self.last_file, updated)
            return updated

    def _clear_telemetry_unlocked(self) -> None:
        self.telemetry_file.unlink(missing_ok=True)

    def save_telemetry(self, snapshot: RuntimeTelemetrySnapshot) -> None:
        """Atomically persist a non-secret runtime telemetry snapshot with `0o600` mode."""
        sanitized = snapshot.model_copy(
            update={
                "connection_detail": (
                    self._redact(snapshot.connection_detail)
                    if snapshot.connection_detail is not None
                    else None
                ),
                "recent_warnings": [self._redact(w) for w in snapshot.recent_warnings],
                "recent_errors": [self._redact(e) for e in snapshot.recent_errors],
            }
        )
        with self._acquire_lock():
            self._write_json_atomic(
                self.telemetry_file,
                sanitized.model_dump_json(indent=2) + "\n",
            )

    def load_telemetry(self) -> RuntimeTelemetrySnapshot | None:
        """Load the persisted runtime telemetry snapshot, returning None if absent or corrupt."""
        with self._acquire_lock():
            if not self.telemetry_file.exists():
                return None
            try:
                raw = self.telemetry_file.read_text(encoding="utf-8")
                return RuntimeTelemetrySnapshot.model_validate_json(raw)
            except (OSError, ValidationError, ValueError):
                return None

    def clear_telemetry(self) -> None:
        """Remove the persisted runtime telemetry snapshot if present."""
        with self._acquire_lock():
            self._clear_telemetry_unlocked()

    def mark_failed_and_clear_active(self, error_summary: str) -> SessionRecord | None:
        """Mark the active session failed in `last_session.json` and remove active state."""
        with self._acquire_lock():
            active = self._read_record(self.active_file)
            if active is None:
                self._clear_telemetry_unlocked()
                return None
            failed = active.model_copy(
                update={
                    "status": SessionStatus.FAILED,
                    "last_error": self._redact(error_summary),
                    "updated_at": datetime.now(UTC),
                }
            )
            self._write_record(self.last_file, failed)
            self.active_file.unlink(missing_ok=True)
            self._clear_telemetry_unlocked()
            return failed

    def clear_active(
        self, final_status: SessionStatus = SessionStatus.STOPPED
    ) -> SessionRecord | None:
        """Persist the final status in `last_session.json` and remove `active_session.json`."""
        with self._acquire_lock():
            active = self._read_record(self.active_file)
            if active is None:
                self._clear_telemetry_unlocked()
                return None
            cleared = active.model_copy(
                update={
                    "status": final_status,
                    "updated_at": datetime.now(UTC),
                }
            )
            self._write_record(self.last_file, cleared)
            self.active_file.unlink(missing_ok=True)
            self._clear_telemetry_unlocked()
            return cleared
