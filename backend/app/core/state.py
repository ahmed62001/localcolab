from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.security import new_api_key


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_DEFAULT: dict[str, Any] = {
    "api_key": None,
    "auth": {"authenticated": False, "status": "signed_out", "email": None},
    "session": {
        "status": "idle", "session_name": None, "gpu": None, "repo_id": None,
        "filename": None, "started_at": None, "last_activity": None,
        "error": None, "progress": 0, "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
        "message": "Ready", "idle_warning": False,
        "gpu_name": None, "vram_total_gb": None, "vram_free_gb": None,
        "generation_speed": 0.0, "request_count": 0, "token_count": 0,
    },
    "settings": {
        "upload_build_to_drive": False,
        "theme": "dark",
        "language": "en",
        "gpu_selection": "AUTO",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
    },
}


class StateStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or settings.state_file
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._state = self._load()
        if not self._state.get("api_key"):
            self._state["api_key"] = new_api_key()
            self.save()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return json.loads(json.dumps(_DEFAULT))
        try:
            raw = json.loads(self.path.read_text("utf-8"))
            state = json.loads(json.dumps(_DEFAULT))
            for key in ("api_key", "auth", "session", "settings"):
                if key in raw:
                    if isinstance(state[key], dict) and isinstance(raw[key], dict):
                        state[key].update(raw[key])
                    elif key == "api_key":
                        state[key] = raw[key]
            return state
        except (OSError, json.JSONDecodeError, TypeError):
            # Preserve a corrupted file for forensic recovery rather than overwrite it.
            backup = self.path.with_suffix(".corrupt")
            try:
                self.path.replace(backup)
                backup.chmod(0o600)
            except OSError:
                pass
            return json.loads(json.dumps(_DEFAULT))

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, tmp_name = tempfile.mkstemp(prefix=".state-", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self._state, f, ensure_ascii=False, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.chmod(tmp_name, 0o600)
                os.replace(tmp_name, self.path)
                try:
                    self.path.chmod(0o600)
                except OSError:
                    pass
            finally:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def get(self, *path: str, default: Any = None) -> Any:
        with self._lock:
            value: Any = self._state
            for part in path:
                if not isinstance(value, dict) or part not in value:
                    return default
                value = value[part]
            return value

    def update(self, section: str, values: dict[str, Any]) -> None:
        with self._lock:
            self._state.setdefault(section, {}).update(values)
            self.save()

    def set(self, section: str, key: str, value: Any) -> None:
        self.update(section, {key: value})

    def rotate_api_key(self) -> str:
        key = new_api_key()
        with self._lock:
            self._state["api_key"] = key
            self.save()
        return key

    def replace_session(self, values: dict[str, Any]) -> None:
        with self._lock:
            self._state["session"].update(values)
            self.save()

    def increment_metrics(self, requests: int = 0, tokens: int = 0, speed: float | None = None) -> None:
        with self._lock:
            s = self._state["session"]
            s["request_count"] = int(s.get("request_count", 0)) + requests
            s["token_count"] = int(s.get("token_count", 0)) + tokens
            if speed is not None:
                s["generation_speed"] = round(max(0.0, speed), 2)
            s["last_activity"] = utc_now()
            s["idle_warning"] = False
            self.save()
