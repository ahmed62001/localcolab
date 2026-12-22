from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.colab.auth import AuthManager
from app.colab.cli import CommandResult
from app.core.events import EventBus
from app.core.history import HistoryStore
from app.core.state import StateStore
from app.main import app
from app.services.session_manager import (
    SessionError,
    SessionManager,
    _is_auth_error_output,
    _is_session_not_found_output,
)


class _ScriptedCLI:
    def __init__(self, result: CommandResult | None = None, exc: Exception | None = None):
        self.result = result if result is not None else CommandResult(0, "stopped")
        self.exc = exc
        self.calls: list[tuple] = []

    def available(self) -> bool:
        return True

    async def run(self, *args, **kwargs) -> CommandResult:
        self.calls.append(args)
        if self.exc is not None:
            raise self.exc
        return self.result


class _DummyTunnel:
    process = None
    is_running = False

    def __init__(self):
        self.stop_calls = 0

    async def stop(self) -> None:
        self.stop_calls += 1


class _FakeStdout:
    def __init__(self, lines: list[bytes], block: bool = False):
        self._lines = list(lines)
        self._block = block

    async def readline(self) -> bytes:
        if self._lines:
            return self._lines.pop(0)
        if self._block:
            await asyncio.Event().wait()
        return b""


class _FakeProcess:
    def __init__(self, lines: list[bytes], returncode: int = -15, block: bool = False):
        self.stdout = _FakeStdout(lines, block=block)
        self.stdin = None
        self.returncode = None
        self._exit_code = returncode

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = self._exit_code
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


def _setup_app(
    tmp_path: Path,
    monkeypatch,
    *,
    authenticated: bool = True,
    session_status: str = "idle",
    session_name: str | None = None,
    cli_result: CommandResult | None = None,
    history_entries: list[dict] | None = None,
):
    monkeypatch.setenv("HOME", str(tmp_path))
    store = StateStore(tmp_path / "state.json")
    store.update(
        "auth",
        {
            "authenticated": authenticated,
            "status": "authenticated" if authenticated else "signed_out",
            "error": None,
        },
    )
    store.replace_session({"status": session_status, "session_name": session_name})
    events = EventBus()
    history = HistoryStore(tmp_path / "history.json")
    for entry in history_entries or []:
        history.add(entry)
    cli = _ScriptedCLI(result=cli_result)
    auth = AuthManager(cli, store, events)
    tunnel = _DummyTunnel()
    manager = SessionManager(cli, auth, tunnel, store, events, history=history)

    app.state.store = store
    app.state.events = events
    app.state.cli = cli
    app.state.auth = auth
    app.state.tunnel = tunnel
    app.state.manager = manager
    app.state.history = history
    app.state.admin_token = ""
    app.state.require_ui_auth = False
    app.state.admin_sessions = {}
    return store, events, history, cli, auth, tunnel, manager


def test_output_classifiers():
    assert _is_session_not_found_output("Session 'localcolab-c331215b' not found") is True
    assert _is_session_not_found_output("HTTP 404: no such session") is True
    assert _is_session_not_found_output("Session does not exist") is True
    assert _is_session_not_found_output("Error: 401 unauthorized; session not found") is False
    assert _is_auth_error_output("Please open https://accounts.google.com/o/oauth2/auth") is True
    assert _is_auth_error_output("EOFError: EOF when reading a line") is True
    assert _is_auth_error_output("Connection timed out") is False


@pytest.mark.parametrize(
    "error_output",
    [
        "Session 'localcolab-c331215b' not found",
        "HTTP 404: session does not exist",
    ],
)
def test_stop_with_not_found_clears_record_and_succeeds(tmp_path, error_output):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True, "status": "authenticated"})
        history = HistoryStore(tmp_path / "history.json")
        entry = history.add({
            "repo_id": "owner/model",
            "filename": "model-Q4_K_M.gguf",
            "session_name": "localcolab-c331215b",
            "final_status": "stale",
        })
        store.replace_session({"status": "stale", "session_name": "localcolab-c331215b"})
        cli = _ScriptedCLI(result=CommandResult(1, error_output))
        events = EventBus()
        tunnel = _DummyTunnel()
        manager = SessionManager(cli, None, tunnel, store, events, history=history)
        manager._current_history_id = entry["id"]

        res = await manager.stop()

        assert res == {"stopped": True, "already_gone": True}
        assert store.get("session", "status") == "idle"
        assert store.get("session", "session_name") is None
        assert store.get("session", "error") is None
        assert "not found" in store.get("session", "message").lower()
        assert history.get(entry["id"])["final_status"] == "stopped"
        assert any(
            e.get("type") == "log"
            and e.get("level") == "info"
            and "not found" in e.get("message", "").lower()
            and "localcolab-c331215b" in e.get("message", "")
            for e in events.history
        )

    asyncio.run(run())


def test_stop_with_network_error_keeps_record_and_orphan_warning(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True, "status": "authenticated"})
        store.replace_session({"status": "running", "session_name": "localcolab-live9"})
        cli = _ScriptedCLI(result=CommandResult(1, "Temporary failure in name resolution"))
        events = EventBus()
        manager = SessionManager(cli, None, _DummyTunnel(), store, events)

        res = await manager.stop()

        assert res == {"stopped": False}
        assert store.get("session", "status") == "stale"
        assert store.get("session", "session_name") == "localcolab-live9"
        assert "may still be allocated" in (store.get("session", "error") or "").lower()

    asyncio.run(run())


def test_stop_with_auth_error_keeps_record_and_prompts_signin(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True, "status": "authenticated"})
        store.replace_session({"status": "running", "session_name": "localcolab-auth9"})
        cli = _ScriptedCLI(result=CommandResult(1, "HTTP 401 unauthorized: oauth token expired"))
        events = EventBus()
        manager = SessionManager(cli, None, _DummyTunnel(), store, events)

        res = await manager.stop()

        assert res == {"stopped": False, "auth_required": True}
        assert store.get("session", "status") == "stale"
        assert store.get("session", "session_name") == "localcolab-auth9"
        assert "sign in to google colab from settings" in (store.get("session", "error") or "").lower()

    asyncio.run(run())


def test_terminate_and_delete_not_found_clears_history_and_session(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True, "status": "authenticated"})
        history = HistoryStore(tmp_path / "history.json")
        entry = history.add({
            "repo_id": "owner/model",
            "filename": "model-Q4_K_M.gguf",
            "session_name": "localcolab-c331215b",
            "final_status": "stale",
        })
        store.replace_session({"status": "stale", "session_name": "localcolab-c331215b"})
        cli = _ScriptedCLI(result=CommandResult(1, "Session 'localcolab-c331215b' not found"))
        events = EventBus()
        manager = SessionManager(cli, None, _DummyTunnel(), store, events, history=history)

        res = await manager.terminate_and_delete(entry["id"])

        assert res == {
            "deleted": True,
            "entry_id": entry["id"],
            "stopped_runtime": False,
            "already_gone": True,
        }
        assert history.get(entry["id"]) is None
        assert store.get("session", "status") == "idle"
        assert store.get("session", "session_name") is None
        assert any(
            e.get("type") == "log"
            and e.get("level") == "info"
            and "not found" in e.get("message", "").lower()
            for e in events.history
        )

    asyncio.run(run())


def test_signout_with_gone_stale_session_and_history_clears_and_signs_out(tmp_path, monkeypatch):
    store, _, history, cli, _, _, _ = _setup_app(
        tmp_path,
        monkeypatch,
        authenticated=True,
        session_status="stale",
        session_name="localcolab-c331215b",
        cli_result=CommandResult(1, "Session 'localcolab-c331215b' not found"),
        history_entries=[
            {
                "repo_id": "owner/model",
                "filename": "model-Q4_K_M.gguf",
                "session_name": "localcolab-c331215b",
                "final_status": "stale",
            }
        ],
    )
    keyring_path = tmp_path / ".config" / "localcolab" / "keyring.json"
    keyring_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    keyring_path.write_text('{"google-colab-cli": {"oauth_token": "tok"}}', encoding="utf-8")

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.post(
        "/api/auth/signout",
        headers={"X-LocalColab-Request": "1"},
        json={"stop_active_session": False},
    )
    assert resp.status_code == 200
    assert resp.json() == {"signed_out": True}
    assert store.get("session", "status") == "idle"
    assert store.get("session", "session_name") is None
    assert store.get("auth", "authenticated") is False
    assert store.get("auth", "status") == "signed_out"
    assert not keyring_path.exists()
    assert history.list_entries()[0]["final_status"] == "stopped"
    assert any(call[:3] == ("stop", "-s", "localcolab-c331215b") for call in cli.calls)


def test_signout_with_possibly_live_stale_session_warns_then_allows_force(tmp_path, monkeypatch):
    store, events, _, _, _, _, _ = _setup_app(
        tmp_path,
        monkeypatch,
        authenticated=True,
        session_status="stale",
        session_name="localcolab-live77",
        cli_result=CommandResult(1, "Network unreachable"),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    resp = client.post(
        "/api/auth/signout",
        headers={"X-LocalColab-Request": "1"},
        json={"stop_active_session": False},
    )
    assert resp.status_code == 409
    assert resp.json()["detail"]["code"] == "stop_failed"
    assert store.get("auth", "authenticated") is True
    assert store.get("session", "session_name") == "localcolab-live77"

    forced = client.post(
        "/api/auth/signout",
        headers={"X-LocalColab-Request": "1"},
        json={"stop_active_session": False, "force_signout": True},
    )
    assert forced.status_code == 200
    assert forced.json() == {"signed_out": True, "forced": True}
    assert store.get("auth", "authenticated") is False
    assert store.get("auth", "status") == "signed_out"
    assert any(
        e.get("type") == "log"
        and e.get("level") == "warning"
        and "localcolab-live77" in e.get("message", "")
        for e in events.history
    )


def test_signed_out_actions_do_not_invoke_cli_or_loop_oauth(tmp_path, monkeypatch):
    async def run():
        store, events, history, cli, _, _, manager = _setup_app(
            tmp_path,
            monkeypatch,
            authenticated=False,
            session_status="stale",
            session_name="localcolab-stuck",
            history_entries=[
                {
                    "repo_id": "owner/model",
                    "filename": "model-Q4_K_M.gguf",
                    "session_name": "localcolab-stuck",
                    "final_status": "stale",
                }
            ],
        )
        entry_id = history.list_entries()[0]["id"]

        with pytest.raises(SessionError, match="Sign in to Google Colab from Settings"):
            await manager.stop()
        with pytest.raises(SessionError, match="Sign in to Google Colab from Settings"):
            await manager.terminate_and_delete(entry_id)
        with pytest.raises(SessionError, match="Sign in to Google Colab from Settings"):
            await manager.restart()
        with pytest.raises(SessionError, match="Sign in to Google Colab from Settings"):
            await manager.start("owner/model", "model-Q4_K_M.gguf")

        assert cli.calls == []
        assert store.get("auth", "status") == "signed_out"
        assert not any("oauth" in e.get("message", "").lower() for e in events.history)

    asyncio.run(run())


def test_aborted_auth_returns_cleanly_to_signed_out(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        events = EventBus()
        auth = AuthManager(_ScriptedCLI(), store, events)

        proc_eof = _FakeProcess(
            [b"Enter authorization code:\n", b"EOFError: EOF when reading a line\n"],
            returncode=1,
        )
        await auth._read_auth_output(proc_eof)
        assert store.get("auth", "authenticated") is False
        assert store.get("auth", "status") == "signed_out"
        assert store.get("auth", "error") is None

        # cancel() cancels reader_task so it cannot race and overwrite status with "error"
        store.update("auth", {"authenticated": False, "status": "authenticating", "error": None})
        proc_cancel = _FakeProcess([b"Waiting...\n"], returncode=1, block=True)
        auth.process = proc_cancel
        auth.auth_url = "https://accounts.google.com/o/oauth2/auth"
        auth.awaiting_code = True
        auth.reader_task = asyncio.create_task(auth._read_auth_output(proc_cancel))
        await asyncio.sleep(0)
        await auth.cancel()
        assert store.get("auth", "authenticated") is False
        assert store.get("auth", "status") == "signed_out"
        assert store.get("auth", "error") is None
        assert auth.auth_url is None
        assert auth.awaiting_code is False
        assert auth.reader_task is None

    asyncio.run(run())
