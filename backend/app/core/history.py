"""Owner-only persistent session history store (never stores secrets)."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.security import redact
from app.core.state import utc_now

MAX_HISTORY_ENTRIES = 200

_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(IQ[1-4]_[A-Z0-9]+|Q[2-8](?:_[A-Z0-9]+)+|F16|F32|BF16)(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_TEXT_FIELDS = ("repo_id", "filename", "error", "gpu_name", "session_name", "provision_mode", "public_api_runtime_name", "gpu_fallback_summary")
_ALLOWED_FIELDS = frozenset({
    "id",
    "session_name",
    "repo_id",
    "filename",
    "quantization",
    "gpu_selection",
    "gpu_allocated",
    "gpu_name",
    "gpu_chain",
    "gpu_attempts",
    "gpu_downgraded",
    "gpu_fallback_summary",
    "context_size",
    "parallel_requests",
    "upload_build_to_drive",
    "started_at",
    "ended_at",
    "final_status",
    "error",
    "vision",
    "provision_mode",
    "public_api_runtime_name",
})


def extract_quantization(filename: str) -> str | None:
    match = _QUANT_RE.search(filename or "")
    return match.group(1).upper() if match else None


def _sanitize_record(raw: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in raw.items():
        if key not in _ALLOWED_FIELDS:
            continue
        if key == "gpu_chain":
            cleaned[key] = (
                [str(x).strip().upper() for x in value if str(x).strip()]
                if isinstance(value, list)
                else []
            )
        elif key == "gpu_attempts":
            items: list[dict[str, Any]] = []
            if isinstance(value, list):
                for att in value:
                    if not isinstance(att, dict):
                        continue
                    raw_reason = att.get("reason")
                    items.append({
                        "tier": str(att.get("tier") or "").strip().upper(),
                        "status": str(att.get("status") or "").strip().lower(),
                        "reason": str(raw_reason).strip() if raw_reason else None,
                        "message": redact(str(att.get("message") or "")),
                    })
            cleaned[key] = items
        elif key == "gpu_downgraded":
            cleaned[key] = bool(value)
        elif key in _TEXT_FIELDS and isinstance(value, str):
            cleaned[key] = redact(value)
        else:
            cleaned[key] = value
    return cleaned


class HistoryStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (settings.data_dir / "history.json")
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._entries: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text("utf-8"))
            if isinstance(raw, list):
                return [_sanitize_record(item) for item in raw if isinstance(item, dict)][:MAX_HISTORY_ENTRIES]
            return []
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
        fd, tmp_name = tempfile.mkstemp(prefix=".history-", dir=self.path.parent)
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

    def get(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._entries:
                if item.get("id") == entry_id:
                    return json.loads(json.dumps(item))
            return None

    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            filename = str(entry.get("filename") or "")
            record: dict[str, Any] = {
                "id": entry.get("id") or uuid.uuid4().hex[:12],
                "session_name": entry.get("session_name"),
                "repo_id": str(entry.get("repo_id") or ""),
                "filename": filename,
                "quantization": entry.get("quantization") if "quantization" in entry else extract_quantization(filename),
                "gpu_selection": str(entry.get("gpu_selection") or "AUTO"),
                "gpu_allocated": entry.get("gpu_allocated"),
                "gpu_name": entry.get("gpu_name"),
                "gpu_chain": entry.get("gpu_chain") or [],
                "gpu_attempts": entry.get("gpu_attempts") or [],
                "gpu_downgraded": bool(entry.get("gpu_downgraded", False)),
                "gpu_fallback_summary": entry.get("gpu_fallback_summary"),
                "context_size": str(entry.get("context_size") or "AUTO"),
                "parallel_requests": str(entry.get("parallel_requests") or "AUTO"),
                "upload_build_to_drive": bool(entry.get("upload_build_to_drive", False)),
                "started_at": entry.get("started_at") or utc_now(),
                "ended_at": entry.get("ended_at"),
                "final_status": str(entry.get("final_status") or "provisioning"),
                "error": entry.get("error"),
                "vision": bool(entry.get("vision", False)),
                "provision_mode": entry.get("provision_mode"),
                "public_api_runtime_name": entry.get("public_api_runtime_name"),
            }
            sanitized = _sanitize_record(record)
            self._entries.insert(0, sanitized)
            if len(self._entries) > MAX_HISTORY_ENTRIES:
                self._entries = self._entries[:MAX_HISTORY_ENTRIES]
            self._save()
            return json.loads(json.dumps(sanitized))

    def update(self, entry_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            sanitized_patch = _sanitize_record(patch)
            for item in self._entries:
                if item.get("id") == entry_id:
                    item.update(sanitized_patch)
                    if "filename" in sanitized_patch and "quantization" not in sanitized_patch:
                        item["quantization"] = extract_quantization(str(item.get("filename") or ""))
                    self._save()
                    return json.loads(json.dumps(item))
            return None

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            for idx, item in enumerate(self._entries):
                if item.get("id") == entry_id:
                    del self._entries[idx]
                    self._save()
                    return True
            return False
