from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.events import EventBus
from app.core.notifications import NotificationStore
from app.main import _install_notification_hook, app


def test_notification_store_persistence_permissions_and_redaction(tmp_path):
    path = tmp_path / "notifications.json"
    store = NotificationStore(path)
    rec = store.add(
        "Token leak check lc-0123456789abcdef0123 and hf_abcdefghijkl12345",
        level="warning",
    )
    assert rec["level"] == "warning"
    assert rec["read"] is False
    assert "lc-0123456789abcdef0123" not in rec["message"]
    assert "hf_abcdefghijkl12345" not in rec["message"]
    assert path.stat().st_mode & 0o777 == 0o600
    assert store.unread_count() == 1

    store.add("Second info", level="info")
    reloaded = NotificationStore(path)
    items = reloaded.list_entries()
    assert len(items) == 2
    assert items[0]["message"] == "Second info"
    assert reloaded.unread_count() == 2

    marked = reloaded.mark_all_read()
    assert marked == 2
    assert reloaded.unread_count() == 0

    reloaded.clear()
    assert reloaded.list_entries() == []
    assert reloaded.unread_count() == 0


def test_notifications_endpoints(tmp_path):
    notifications = NotificationStore(tmp_path / "notifications.json")
    events = EventBus()
    app.state.notifications = notifications
    app.state.events = events
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    hdr = {"X-LocalColab-Request": "1"}

    created = client.post(
        "/api/notifications",
        headers=hdr,
        json={"message": "Build verified", "level": "success"},
    )
    assert created.status_code == 200
    body = created.json()
    assert body["notification"]["level"] == "success"
    assert body["notification"]["message"] == "Build verified"
    assert body["unread_count"] == 1

    listing = client.get("/api/notifications")
    assert listing.status_code == 200
    assert listing.json()["unread_count"] == 1
    assert len(listing.json()["items"]) == 1

    read = client.post("/api/notifications/read", headers=hdr)
    assert read.status_code == 200
    assert read.json() == {"marked_read": 1, "unread_count": 0}

    cleared = client.delete("/api/notifications", headers=hdr)
    assert cleared.status_code == 200
    assert cleared.json() == {"cleared": True, "unread_count": 0}
    assert notifications.list_entries() == []


def test_event_hook_records_key_events_without_recursion(tmp_path):
    notifications = NotificationStore(tmp_path / "notifications.json")
    events = EventBus()
    _install_notification_hook(events, notifications)

    asyncio.run(events.publish({"type": "session", "status": "running", "message": "Model ready"}))
    items = notifications.list_entries()
    assert len(items) == 1
    assert items[0]["level"] == "success"
    assert items[0]["message"] == "Model ready"
    notif_events = [ev for ev in events.history if ev.get("type") == "notification"]
    assert len(notif_events) == 1
    assert notif_events[0]["notification"]["id"] == items[0]["id"]


def test_frontend_notifications_contract():
    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "frontend" / "index.html").read_text("utf-8")
    js = (repo_root / "frontend" / "app.js").read_text("utf-8")

    assert 'data-tab="notifications"' in html
    assert 'id="page-notifications"' in html
    assert 'id="notif-badge"' in html
    assert "function notify(" in js or "notify(" in js
    assert "5000" in js
    assert "function toast(" not in js
    assert "toast(" not in js
