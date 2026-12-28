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
    "auth": {"authenticated": False, "status": "signed_out", "email": None, "cli_auth_major": None},
    "session": {
        "status": "idle", "session_name": None, "gpu": None, "repo_id": None,
        "gpu_requested": None, "gpu_chain": [], "gpu_attempts": [],
        "gpu_downgraded": False, "gpu_fallback_summary": None,
        "provision_mode": None, "public_api_runtime_name": None,
        "filename": None, "model_size_bytes": None,
        "vision": False, "mmproj_filename": None, "mmproj_size_bytes": None,
        "started_at": None, "last_activity": None,
        "error": None, "progress": 0, "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
        "message": "Ready", "idle_warning": False,
        "idle_auto_stop_deadline": None, "idle_auto_stop_countdown_seconds": None,
        "gpu_name": None, "vram_total_gb": None, "vram_free_gb": None,
        "context": None, "parallel": None, "per_slot_context": None, "sizing_summary": None,
        "native_context": None, "native_context_capped": False,
        "cache_key": None,
        "last_prompt_tokens": 0, "last_cached_tokens": 0,
        "last_completion_tokens": 0, "last_prefill_ms": 0.0,
        "total_prompt_tokens": 0, "total_completion_tokens": 0,
        "total_cached_tokens": 0, "last_cache_reported": False,
        "last_metrics_source": None,
        "generation_speed": 0.0, "request_count": 0, "token_count": 0,
    },
    "settings": {
        "upload_build_to_drive": False,
        "theme": "dark",
        "language": "en",
        "gpu_selection": "AUTO",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
        "usage_preset": "agent",
        "prompt_caching": True,
        "idle_auto_stop_enabled": True,
        "idle_auto_stop_minutes": 30,
        "cli_v1_migration_enabled": False,
        "use_colab_public_api": False,
        "gcp_quota_project": "",
    },
}


def session_metrics_reset_patch(
    *,
    started_at: str | None = None,
    last_activity: str | None = None,
) -> dict[str, Any]:
    """Return a patch that resets all per-session live metrics."""
    return {
        "started_at": started_at,
        "last_activity": last_activity,
        "generation_speed": 0.0,
        "request_count": 0,
        "token_count": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_cached_tokens": 0,
        "last_prompt_tokens": 0,
        "last_cached_tokens": 0,
        "last_completion_tokens": 0,
        "last_prefill_ms": 0.0,
        "last_cache_reported": False,
        "last_metrics_source": None,
        "idle_auto_stop_deadline": None,
        "idle_auto_stop_countdown_seconds": None,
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

    def increment_metrics(
        self,
        requests: int = 0,
        tokens: int = 0,
        speed: float | None = None,
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
        prefill_ms: float | None = None,
        completion_tokens: int | None = None,
        cache_reported: bool | None = None,
        metrics_source: str | None = None,
    ) -> None:
        with self._lock:
            s = self._state["session"]
            s["request_count"] = int(s.get("request_count", 0)) + requests
            s["token_count"] = int(s.get("token_count", 0)) + tokens
            if speed is not None:
                s["generation_speed"] = round(max(0.0, speed), 2)
            if prompt_tokens is not None:
                p = max(0, int(prompt_tokens))
                s["last_prompt_tokens"] = p
                s["total_prompt_tokens"] = int(s.get("total_prompt_tokens", 0)) + p
            if completion_tokens is not None:
                comp = max(0, int(completion_tokens))
                s["last_completion_tokens"] = comp
                s["total_completion_tokens"] = int(s.get("total_completion_tokens", 0)) + comp
            if cached_tokens is not None:
                c = max(0, int(cached_tokens))
                s["last_cached_tokens"] = c
                s["total_cached_tokens"] = int(s.get("total_cached_tokens", 0)) + c
            if prefill_ms is not None:
                s["last_prefill_ms"] = round(max(0.0, float(prefill_ms)), 1)
            if cache_reported is not None:
                s["last_cache_reported"] = bool(cache_reported)
            if metrics_source is not None:
                s["last_metrics_source"] = str(metrics_source)
            s["last_activity"] = utc_now()
            s["idle_warning"] = False
            s["idle_auto_stop_deadline"] = None
            s["idle_auto_stop_countdown_seconds"] = None
            self.save()
