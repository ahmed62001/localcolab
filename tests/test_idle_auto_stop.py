from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import httpx
from fastapi.testclient import TestClient

import app.api.openai as openai_module
import app.main as main_module
from app.colab.cli import CommandResult
from app.core.events import EventBus
from app.core.state import StateStore
from app.services.session_manager import SessionManager


class _LiveTunnel:
    is_running = True

    def __init__(self):
        self.stop_calls = 0

    async def probe(self):
        return True

    async def stop(self):
        self.stop_calls += 1


class _IdleCLI:
    def __init__(self, stop_ok: bool = True):
        self.stop_ok = stop_ok
        self.calls: list[tuple] = []

    async def run(self, *args, **kwargs):
        self.calls.append(args)
        if args and args[0] == "stop":
            return CommandResult(0 if self.stop_ok else 1, "stopped" if self.stop_ok else "stop error")
        return CommandResult(0, 'LOCALCOLAB_STATUS={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":10.0,"server_ready":true}')


def test_default_idle_auto_stop_on_at_30_minutes(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        assert store.get("settings", "idle_auto_stop_enabled") is True
        assert store.get("settings", "idle_auto_stop_minutes") == 30

        now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
        store.replace_session({
            "status": "running",
            "session_name": "localcolab-default-auto",
            "last_activity": (now - timedelta(minutes=29)).isoformat(),
        })
        cli = _IdleCLI()
        tunnel = _LiveTunnel()
        events = EventBus()
        mgr = SessionManager(cli, object(), tunnel, store, events)

        # Past the countdown threshold -> starts countdown with visible deadline
        _, did_stop = await mgr._evaluate_idle_state(None, now=now)
        assert did_stop is False
        assert store.get("session", "idle_auto_stop_deadline") is not None
        assert store.get("session", "idle_auto_stop_countdown_seconds") > 0
        assert any(e.get("type") == "idle_auto_stop" and e.get("status") == "countdown" for e in events.history)

    asyncio.run(run())


def test_explicit_idle_auto_stop_off_preserved_and_warns_only(tmp_path):
    async def run():
        state_file = tmp_path / "state.json"
        state_file.write_text(json.dumps({"settings": {"idle_auto_stop_enabled": False}}), encoding="utf-8")
        store = StateStore(state_file)
        assert store.get("settings", "idle_auto_stop_enabled") is False
        assert store.get("settings", "idle_auto_stop_minutes") == 30

        now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
        store.replace_session({
            "status": "running",
            "session_name": "localcolab-warn",
            "last_activity": (now - timedelta(minutes=90)).isoformat(),
        })
        cli = _IdleCLI()
        tunnel = _LiveTunnel()
        events = EventBus()
        mgr = SessionManager(cli, object(), tunnel, store, events)

        prev, did_stop = await mgr._evaluate_idle_state(None, now=now)
        assert did_stop is False
        assert prev is True
        assert store.get("session", "idle_warning") is True
        assert store.get("session", "idle_auto_stop_deadline") is None
        assert tunnel.stop_calls == 0
        assert not any(c[0] == "stop" for c in cli.calls)
        assert any(e.get("type") == "idle_warning" for e in events.history)

    asyncio.run(run())


def test_explicit_idle_auto_stop_duration_preserved_with_default_enabled(tmp_path):
    for explicit_minutes in (15, 60):
        state_file = tmp_path / f"state-{explicit_minutes}.json"
        state_file.write_text(json.dumps({"settings": {"idle_auto_stop_minutes": explicit_minutes}}), encoding="utf-8")
        store = StateStore(state_file)
        assert store.get("settings", "idle_auto_stop_enabled") is True
        assert store.get("settings", "idle_auto_stop_minutes") == explicit_minutes

    # Explicit False + explicit duration both preserved
    state_both = tmp_path / "state-both.json"
    state_both.write_text(
        json.dumps({"settings": {"idle_auto_stop_enabled": False, "idle_auto_stop_minutes": 15}}),
        encoding="utf-8",
    )
    store_both = StateStore(state_both)
    assert store_both.get("settings", "idle_auto_stop_enabled") is False
    assert store_both.get("settings", "idle_auto_stop_minutes") == 15


def test_settings_api_validates_idle_auto_stop_and_clears_countdown_on_disable(tmp_path):
    state_file = tmp_path / "state.json"
    app = main_module.app
    app.state.store = StateStore(state_file)
    app.state.events = EventBus()
    app.state.admin_token = ""
    app.state.require_ui_auth = False
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {"X-LocalColab-Request": "1"}

    for valid_min in (15, 30, 60):
        resp = client.patch(
            "/api/settings",
            headers=headers,
            json={"idle_auto_stop_enabled": True, "idle_auto_stop_minutes": valid_min},
        )
        assert resp.status_code == 200
        assert resp.json()["settings"]["idle_auto_stop_enabled"] is True
        assert resp.json()["settings"]["idle_auto_stop_minutes"] == valid_min

    for bad_min in (0, 5, 45, 120):
        resp = client.patch(
            "/api/settings",
            headers=headers,
            json={"idle_auto_stop_minutes": bad_min},
        )
        assert resp.status_code == 422

    # Active countdown is cleared when user disables auto-stop
    app.state.store.replace_session({
        "status": "running",
        "idle_auto_stop_deadline": "2026-12-22T12:30:00+00:00",
        "idle_auto_stop_countdown_seconds": 120,
    })
    resp_off = client.patch("/api/settings", headers=headers, json={"idle_auto_stop_enabled": False})
    assert resp_off.status_code == 200
    assert app.state.store.get("session", "idle_auto_stop_deadline") is None
    assert app.state.store.get("session", "idle_auto_stop_countdown_seconds") is None


def test_countdown_notification_and_clean_auto_stop_via_monitor(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True})
        store.update("settings", {"idle_auto_stop_enabled": True, "idle_auto_stop_minutes": 15})
        now = datetime.now(timezone.utc)
        store.replace_session({
            "status": "running",
            "session_name": "localcolab-auto",
            "last_activity": (now - timedelta(minutes=16)).isoformat(),
        })
        cli = _IdleCLI(stop_ok=True)
        tunnel = _LiveTunnel()
        events = EventBus()
        mgr = SessionManager(cli, object(), tunnel, store, events)
        mgr._monitor_interval = 0.01
        mgr._auto_stop_countdown_seconds = 0.05

        task = asyncio.create_task(mgr._monitor())
        mgr._monitor_task = task
        await asyncio.wait_for(task, timeout=2.0)

        assert store.get("session", "status") == "idle"
        assert store.get("session", "session_name") is None
        assert store.get("session", "idle_auto_stop_deadline") is None
        assert tunnel.stop_calls == 1
        assert any(c[0] == "stop" and "localcolab-auto" in c for c in cli.calls)

        statuses = [e.get("status") for e in events.history if e.get("type") == "idle_auto_stop"]
        assert "countdown" in statuses
        assert "stopping" in statuses
        assert "stopped" in statuses

        assert main_module._event_to_notification({"type": "idle_auto_stop", "status": "countdown", "message": "cd"}) == ("warning", "cd")
        assert main_module._event_to_notification({"type": "idle_auto_stop", "status": "stopped", "message": "done"}) == ("info", "done")
        assert main_module._event_to_notification({"type": "idle_auto_stop", "status": "stop_failed", "message": "fail"}) == ("error", "fail")

    asyncio.run(run())


def test_auto_stop_failure_marks_stale_with_orphan_warning(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True})
        store.update("settings", {"idle_auto_stop_enabled": True, "idle_auto_stop_minutes": 15})
        now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
        store.replace_session({
            "status": "running",
            "session_name": "localcolab-orphan",
            "last_activity": (now - timedelta(minutes=20)).isoformat(),
            "idle_auto_stop_deadline": (now - timedelta(seconds=1)).isoformat(),
            "idle_auto_stop_countdown_seconds": 1,
        })
        cli = _IdleCLI(stop_ok=False)
        tunnel = _LiveTunnel()
        events = EventBus()
        mgr = SessionManager(cli, object(), tunnel, store, events)

        _, did_stop = await mgr._evaluate_idle_state(True, now=now)
        assert did_stop is True
        assert store.get("session", "status") == "stale"
        assert store.get("session", "session_name") == "localcolab-orphan"
        assert store.get("session", "idle_auto_stop_deadline") is None
        assert any(
            e.get("type") == "idle_auto_stop" and e.get("status") == "stop_failed"
            for e in events.history
        )
        assert any(
            e.get("type") == "log" and e.get("level") == "error" and "orphaned" in e.get("message", "").lower()
            for e in events.history
        )

    asyncio.run(run())


def test_new_request_cancels_idle_auto_stop_countdown(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    store.update("settings", {"idle_auto_stop_enabled": True, "idle_auto_stop_minutes": 15})
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    def fake_upstream(request):
        async def create_client():
            def handler(req):
                return httpx.Response(200, json={
                    "id": "c1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                })
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return create_client()

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({
            "status": "running",
            "session_name": "localcolab-live",
            "idle_warning": True,
            "idle_auto_stop_deadline": (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(),
            "idle_auto_stop_countdown_seconds": 60,
        })
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}
        resp = c.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "keep alive"}]},
            headers=headers,
        )
        assert resp.status_code == 200
        assert store.get("session", "idle_auto_stop_deadline") is None
        assert store.get("session", "idle_auto_stop_countdown_seconds") is None
        assert store.get("session", "idle_warning") is False
        assert any(
            e.get("type") == "idle_auto_stop" and e.get("status") == "cancelled"
            for e in c.app.state.events.history
        )
