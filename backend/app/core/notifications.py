"""Owner-only persistent notifications store (never stores secrets)."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.security import redact
from app.core.state import utc_now

ALLOWED_LEVELS = ("info", "success", "warning", "error")
MAX_NOTIFICATIONS = 200


class NotificationStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (settings.data_dir / "notifications.json")
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._entries: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text("utf-8"))
            if not isinstance(raw, list):
                return []
            loaded: list[dict[str, Any]] = []
            for item in raw[:MAX_NOTIFICATIONS]:
                if not isinstance(item, dict):
                    continue
                level = str(item.get("level") or "info").lower()
                if level not in ALLOWED_LEVELS:
                    level = "info"
                loaded.append({
                    "id": str(item.get("id") or uuid.uuid4().hex[:12]),
                    "level": level,
                    "message": redact(str(item.get("message") or "")),
                    "created_at": str(item.get("created_at") or utc_now()),
                    "read": bool(item.get("read", False)),
                })
            return loaded
        except (OSError, json.JSONDecodeError, TypeError):
            backup = self.path.with_suffix(".corrupt")
            try:
                self.path.replace(backup)
                backup.chmod(0o600)
            except OSError:
                pass
            return []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp_name = tempfile.mkstemp(prefix=".notif-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self._entries, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, self.path)
            try:
                self.path.chmod(0o600)
            except OSError:
                pass
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def list_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self._entries))

    def unread_count(self) -> int:
        with self._lock:
            return sum(1 for item in self._entries if not item.get("read", False))

    def add(self, message: str, level: str = "info") -> dict[str, Any]:
        norm_level = (level or "info").strip().lower()
        if norm_level not in ALLOWED_LEVELS:
            norm_level = "info"
        record = {
            "id": uuid.uuid4().hex[:12],
            "level": norm_level,
            "message": redact(str(message or "")[:1000]),
            "created_at": utc_now(),
            "read": False,
        }
        with self._lock:
            self._entries.insert(0, record)
            if len(self._entries) > MAX_NOTIFICATIONS:
                self._entries = self._entries[:MAX_NOTIFICATIONS]
            self._save()
            return json.loads(json.dumps(record))

    def mark_all_read(self) -> int:
        with self._lock:
            changed = 0
            for item in self._entries:
                if not item.get("read", False):
                    item["read"] = True
                    changed += 1
            if changed:
                self._save()
            return changed

    def clear(self) -> None:
        with self._lock:
            self._entries = []
            self._save()
