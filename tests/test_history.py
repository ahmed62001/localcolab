from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.colab.cli import CommandResult
from app.core.events import EventBus
from app.core.history import HistoryStore, extract_quantization
from app.core.state import StateStore
from app.main import app
from app.services.session_manager import SessionManager


class _FakeCLI:
    def __init__(self, stop_code: int = 0):
        self.stop_code = stop_code
        self.calls: list[tuple] = []

    async def run(self, *args, **kwargs):
        self.calls.append(args)
        return CommandResult(self.stop_code, "stopped" if self.stop_code == 0 else "stop error")


class _FakeTunnel:
    process = None

    async def stop(self):
        return None


def test_history_store_persistence_permissions_and_redaction(tmp_path):
    path = tmp_path / "history.json"
    store = HistoryStore(path)
    entry = store.add({
        "repo_id": "owner/model",
        "filename": "model-Q4_K_M.gguf",
        "session_name": "localcolab-1234",
        "gpu_selection": "L4",
        "context_size": "64k",
        "parallel_requests": "2",
        "upload_build_to_drive": True,
        "final_status": "error",
        "error": "failed with key lc-0123456789abcdef0123 and hf_abcdefghijkl12345",
        "api_key": "should-be-stripped",
        "token": "should-be-stripped",
    })
    assert entry["quantization"] == "Q4_K_M"
    assert "api_key" not in entry
    assert "token" not in entry
    assert "lc-0123456789abcdef0123" not in entry["error"]
    assert "hf_abcdefghijkl12345" not in entry["error"]
    assert path.stat().st_mode & 0o777 == 0o600

    reloaded = HistoryStore(path)
    items = reloaded.list_entries()
    assert len(items) == 1
    assert items[0]["id"] == entry["id"]
    assert items[0]["gpu_selection"] == "L4"
    assert items[0]["context_size"] == "64k"
    assert items[0]["parallel_requests"] == "2"
    assert items[0]["upload_build_to_drive"] is True


def test_extract_quantization():
    assert extract_quantization("model-Q4_K_M.gguf") == "Q4_K_M"
    assert extract_quantization("llama-iq4_xs.gguf") == "IQ4_XS"
    assert extract_quantization("model-Q8_0.gguf") == "Q8_0"
    assert extract_quantization("plain-model.gguf") is None


def test_history_rerun_restores_exact_settings_and_starts(tmp_path):
    store = StateStore(tmp_path / "state.json")
    history = HistoryStore(tmp_path / "history.json")
    entry = history.add({
        "repo_id": "owner/model",
        "filename": "model-Q4_K_M.gguf",
        "gpu_selection": "L4",
        "context_size": "128k",
        "parallel_requests": "2",
        "upload_build_to_drive": True,
        "final_status": "stopped",
    })

    started: list[tuple[str, str]] = []

    class FakeManager:
        async def start(self, repo: str, filename: str):
            started.append((repo, filename))
            return {"accepted": True}

    app.state.store = store
    app.state.history = history
    app.state.manager = FakeManager()
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.post(
        f"/api/history/{entry['id']}/rerun",
        headers={"X-LocalColab-Request": "1"},
    )
    assert resp.status_code == 200
    assert started == [("owner/model", "model-Q4_K_M.gguf")]
    assert store.get("settings", "gpu_selection") == "L4"
    assert store.get("settings", "context_size") == "128k"
    assert store.get("settings", "parallel_requests") == "2"
    assert store.get("settings", "upload_build_to_drive") is True


def test_terminate_and_delete_success(tmp_path):
    store = StateStore(tmp_path / "state.json")
    store.update("auth", {"authenticated": True})
    history = HistoryStore(tmp_path / "history.json")
    cli = _FakeCLI(stop_code=0)
    manager = SessionManager(cli, None, _FakeTunnel(), store, EventBus(), history=history)

    entry = history.add({
        "repo_id": "owner/model",
        "filename": "model-Q4_K_M.gguf",
        "session_name": "localcolab-live1",
        "final_status": "running",
    })
    store.replace_session({"status": "running", "session_name": "localcolab-live1"})

    app.state.store = store
    app.state.history = history
    app.state.manager = manager
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.delete(f"/api/history/{entry['id']}", headers={"X-LocalColab-Request": "1"})
    assert resp.status_code == 200
    assert resp.json()["deleted"] is True
    assert resp.json()["stopped_runtime"] is True
    assert any(call[:3] == ("stop", "-s", "localcolab-live1") for call in cli.calls)
    assert history.get(entry["id"]) is None
    assert store.get("session", "status") == "idle"
    assert store.get("session", "session_name") is None


def test_terminate_and_delete_failure_keeps_record(tmp_path):
    store = StateStore(tmp_path / "state.json")
    store.update("auth", {"authenticated": True})
    history = HistoryStore(tmp_path / "history.json")
    cli = _FakeCLI(stop_code=1)
    manager = SessionManager(cli, None, _FakeTunnel(), store, EventBus(), history=history)

    entry = history.add({
        "repo_id": "owner/model",
        "filename": "model-Q4_K_M.gguf",
        "session_name": "localcolab-stuck9",
        "final_status": "running",
    })
    store.replace_session({"status": "running", "session_name": "localcolab-stuck9"})

    app.state.store = store
    app.state.history = history
    app.state.manager = manager
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.delete(f"/api/history/{entry['id']}", headers={"X-LocalColab-Request": "1"})
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["code"] == "terminate_failed"
    assert "localcolab-stuck9" in detail["message"]
    assert history.get(entry["id"]) is not None
