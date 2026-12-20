from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.colab.auth import AuthManager
from app.core.events import EventBus
from app.core.state import StateStore
from app.main import app


class _DummyCLI:
    def available(self) -> bool:
        return True


class _DummyTunnel:
    process = None

    async def stop(self) -> None:
        return None


class _FakeManager:
    def __init__(self, stop_result: dict | None = None):
        self.stop_result = stop_result if stop_result is not None else {"stopped": True}
        self.stop_calls = 0

    async def stop(self) -> dict:
        self.stop_calls += 1
        return self.stop_result


class _FakeStdout:
    def __init__(self, lines: list[bytes]):
        self._lines = list(lines)

    async def readline(self) -> bytes:
        if not self._lines:
            return b""
        return self._lines.pop(0)


class _FakeProcess:
    def __init__(self, lines: list[bytes], returncode: int):
        self.stdout = _FakeStdout(lines)
        self.stdin = None
        self.returncode = None
        self._exit_code = returncode

    async def wait(self) -> int:
        self.returncode = self._exit_code
        return self._exit_code

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


def _setup_app_state(tmp_path: Path, monkeypatch, *, session_status: str = "idle", session_name: str | None = None, stop_result: dict | None = None):
    monkeypatch.setenv("HOME", str(tmp_path))
    store = StateStore(tmp_path / "state.json")
    store.update("auth", {"authenticated": True, "status": "authenticated", "error": None})
    store.replace_session({"status": session_status, "session_name": session_name})
    events = EventBus()
    cli = _DummyCLI()
    auth = AuthManager(cli, store, events)
    manager = _FakeManager(stop_result=stop_result)

    app.state.store = store
    app.state.events = events
    app.state.cli = cli
    app.state.auth = auth
    app.state.tunnel = _DummyTunnel()
    app.state.manager = manager
    app.state.admin_token = ""
    app.state.require_ui_auth = False
    app.state.admin_sessions = {}
    return store, events, auth, manager


def test_auth_manager_signout_clears_keyring_and_updates_state(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    keyring_path = tmp_path / ".config" / "localcolab" / "keyring.json"
    keyring_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    keyring_path.write_text('{"google-colab-cli": {"oauth_token": "tok"}}', encoding="utf-8")

    store = StateStore(tmp_path / "state.json")
    store.update("auth", {"authenticated": True, "status": "authenticated", "email": "u@example.com", "error": "old"})
    events = EventBus()
    auth = AuthManager(_DummyCLI(), store, events)

    asyncio.run(auth.signout())

    assert not keyring_path.exists()
    assert store.get("auth", "authenticated") is False
    assert store.get("auth", "status") == "signed_out"
    assert store.get("auth", "email") is None
    assert store.get("auth", "error") is None
    assert auth.auth_url is None
    assert auth.awaiting_code is False
    assert any(ev.get("type") == "auth" and ev.get("status") == "signed_out" for ev in events.history)


def test_signout_endpoint_returns_409_when_session_active(tmp_path, monkeypatch):
    store, _, _, manager = _setup_app_state(
        tmp_path, monkeypatch, session_status="running", session_name="localcolab-abc"
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.post(
        "/api/auth/signout",
        headers={"X-LocalColab-Request": "1"},
        json={"stop_active_session": False},
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "session_active"
    assert manager.stop_calls == 0
    assert store.get("auth", "authenticated") is True


def test_signout_endpoint_stops_session_and_signs_out(tmp_path, monkeypatch):
    store, _, _, manager = _setup_app_state(
        tmp_path,
        monkeypatch,
        session_status="running",
        session_name="localcolab-abc",
        stop_result={"stopped": True},
    )
    keyring_path = tmp_path / ".config" / "localcolab" / "keyring.json"
    keyring_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    keyring_path.write_text('{"google-colab-cli": {"oauth_token": "tok"}}', encoding="utf-8")

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.post(
        "/api/auth/signout",
        headers={"X-LocalColab-Request": "1"},
        json={"stop_active_session": True},
    )
    assert resp.status_code == 200
    assert resp.json() == {"signed_out": True}
    assert manager.stop_calls == 1
    assert not keyring_path.exists()
    assert store.get("auth", "authenticated") is False
    assert store.get("auth", "status") == "signed_out"


def test_signout_endpoint_aborts_when_stop_fails(tmp_path, monkeypatch):
    store, _, _, manager = _setup_app_state(
        tmp_path,
        monkeypatch,
        session_status="running",
        session_name="localcolab-abc",
        stop_result={"stopped": False},
    )
    keyring_path = tmp_path / ".config" / "localcolab" / "keyring.json"
    keyring_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    keyring_path.write_text('{"google-colab-cli": {"oauth_token": "tok"}}', encoding="utf-8")

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.post(
        "/api/auth/signout",
        headers={"X-LocalColab-Request": "1"},
        json={"stop_active_session": True},
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "stop_failed"
    assert manager.stop_calls == 1
    assert keyring_path.exists()
    assert store.get("auth", "authenticated") is True


def test_read_auth_output_failure_sets_real_error_and_publishes_event(tmp_path):
    store = StateStore(tmp_path / "state.json")
    events = EventBus()
    auth = AuthManager(_DummyCLI(), store, events)
    proc = _FakeProcess(
        [
            b"Exchanging authorization code...\n",
            b"invalid_grant: Malformed auth code.\n",
        ],
        returncode=1,
    )

    asyncio.run(auth._read_auth_output(proc))

    assert store.get("auth", "authenticated") is False
    assert store.get("auth", "status") == "error"
    assert store.get("auth", "error") == "invalid_grant: Malformed auth code."
    err_events = [ev for ev in events.history if ev.get("type") == "auth" and ev.get("status") == "error"]
    assert err_events
    assert err_events[-1]["error"] == "invalid_grant: Malformed auth code."
    assert err_events[-1]["message"] == "invalid_grant: Malformed auth code."


def test_frontend_auth_contract():
    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "frontend" / "index.html").read_text("utf-8")
    js = (repo_root / "frontend" / "app.js").read_text("utf-8")

    assert 'data-tab="auth"' in html
    assert 'id="page-auth"' in html
    assert 'id="auth-signout"' in html
    assert "with google not with app" in html

    for forbidden in (
        "Open Google authorization page",
        "openGoogle",
        "auth-url-row",
        'id="auth-url"',
    ):
        assert forbidden not in html, f"forbidden string found in index.html: {forbidden}"
        assert forbidden not in js, f"forbidden string found in app.js: {forbidden}"

    assert "paste" in js
    assert "setTimeout" in js
    assert "lastAutoSubmittedCode" in js
    assert "auth-error" in js
