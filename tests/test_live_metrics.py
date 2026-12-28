from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import httpx
from fastapi.testclient import TestClient

import app.api.openai as openai_module
import app.main as main_module
from app.core.events import EventBus
from app.core.metrics import COST_ESTIMATE_DISCLAIMER, compute_session_metrics_summary
from app.core.state import StateStore, session_metrics_reset_patch
from app.services.session_manager import SessionManager


def test_compute_session_metrics_summary_idle_and_running_estimates():
    idle = compute_session_metrics_summary({"status": "idle", "gpu": "T4", "started_at": None})
    assert idle["elapsed_seconds"] == 0
    assert idle["is_estimate"] is True
    assert idle["estimate_min_cu"] is None
    assert idle["estimate_max_cu"] is None
    assert idle["disclaimer"] == COST_ESTIMATE_DISCLAIMER

    now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    started = (now - timedelta(hours=1)).isoformat()

    t4 = compute_session_metrics_summary({"status": "running", "gpu": "T4", "started_at": started}, now=now)
    assert t4["elapsed_seconds"] == 3600
    assert t4["gpu_tier"] == "T4"
    assert t4["is_estimate"] is True
    assert t4["estimate_min_cu"] == 1.5
    assert t4["estimate_max_cu"] == 2.5
    assert t4["estimate_min_cu"] < t4["estimate_max_cu"]
    assert "does not expose exact" in t4["disclaimer"].lower()

    l4 = compute_session_metrics_summary({"status": "running", "gpu_name": "NVIDIA L4", "started_at": started}, now=now)
    assert l4["gpu_tier"] == "L4"
    assert l4["estimate_min_cu"] == 4.0
    assert l4["estimate_max_cu"] == 6.0


def test_metrics_persist_across_reload_and_reset_on_stop(tmp_path):
    state_file = tmp_path / "state.json"
    store = StateStore(state_file)
    store.replace_session({"status": "running", "gpu": "T4", "started_at": "2026-12-22T11:00:00+00:00"})
    store.increment_metrics(
        requests=2,
        tokens=1500,
        speed=27.5,
        prompt_tokens=1200,
        cached_tokens=900,
        completion_tokens=300,
        prefill_ms=145.2,
        cache_reported=True,
        metrics_source="server",
    )

    reloaded = StateStore(state_file)
    s = reloaded.get("session")
    assert s["request_count"] == 2
    assert s["token_count"] == 1500
    assert s["generation_speed"] == 27.5
    assert s["last_prompt_tokens"] == 1200
    assert s["total_prompt_tokens"] == 1200
    assert s["last_cached_tokens"] == 900
    assert s["total_cached_tokens"] == 900
    assert s["last_completion_tokens"] == 300
    assert s["total_completion_tokens"] == 300
    assert s["last_cache_reported"] is True
    assert s["last_metrics_source"] == "server"

    class _FakeTunnel:
        async def stop(self):
            return None

    manager = SessionManager(object(), object(), _FakeTunnel(), reloaded, EventBus())
    asyncio.run(manager.stop())
    after = StateStore(state_file).get("session")
    assert after["request_count"] == 0
    assert after["token_count"] == 0
    assert after["generation_speed"] == 0.0
    assert after["total_prompt_tokens"] == 0
    assert after["total_completion_tokens"] == 0
    assert after["total_cached_tokens"] == 0
    assert after["last_cache_reported"] is False
    assert after["last_metrics_source"] is None
    assert after["started_at"] is None


def test_session_metrics_reset_patch_clears_all_counters():
    patch = session_metrics_reset_patch(started_at="2026-12-22T12:00:00+00:00", last_activity="2026-12-22T12:00:00+00:00")
    assert patch["request_count"] == 0
    assert patch["token_count"] == 0
    assert patch["total_cached_tokens"] == 0
    assert patch["last_cache_reported"] is False
    assert patch["started_at"] == "2026-12-22T12:00:00+00:00"


def test_openai_proxy_tracks_cache_reported_flag_and_state_exposes_summary(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    call_idx = 0

    def fake_upstream(request):
        async def create_client():
            def handler(req):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    # Server omits cache stats
                    return httpx.Response(200, json={
                        "id": "c1",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
                    })
                return httpx.Response(200, json={
                    "id": "c2",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 50,
                        "total_tokens": 550,
                        "prompt_tokens_details": {"cached_tokens": 400},
                    },
                    "timings": {"predicted_per_second": 33.4, "prompt_ms": 110.0, "cache_n": 400, "prompt_n": 100},
                })
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return create_client()

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({
            "status": "running",
            "gpu": "T4",
            "started_at": (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat(),
        })
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        r1 = c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "a"}]}, headers=headers)
        assert r1.status_code == 200
        assert store.get("session", "last_cache_reported") is False
        assert store.get("session", "last_metrics_source") == "estimated"

        r2 = c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "b"}]}, headers=headers)
        assert r2.status_code == 200
        assert store.get("session", "last_cache_reported") is True
        assert store.get("session", "last_metrics_source") == "server"
        assert store.get("session", "generation_speed") == 33.4
        assert store.get("session", "total_cached_tokens") == 400

        state = c.get("/api/state").json()
        sm = state["session_metrics"]
        assert sm["is_estimate"] is True
        assert sm["gpu_tier"] == "T4"
        assert sm["elapsed_seconds"] >= 1790
        assert sm["estimate_min_cu"] is not None and sm["estimate_max_cu"] > sm["estimate_min_cu"]


def test_live_metrics_events_published_on_start_stream_and_completion(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    events = EventBus()
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    def fake_upstream(request):
        async def create_client():
            def handler(req):
                body = req.read().decode("utf-8")
                if '"stream": true' in body or '"stream":true' in body:
                    if "fallback" in body:
                        sse = (
                            'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
                            'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
                            "data: [DONE]\n\n"
                        ).encode("utf-8")
                    else:
                        sse = (
                            'data: {"choices":[{"delta":{"content":"Hi "}}]}\n\n'
                            'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
                            'data: {"choices":[],"usage":{"prompt_tokens":40,"completion_tokens":10,"total_tokens":50},"timings":{"predicted_n":10,"predicted_per_second":22.0,"cache_n":20,"prompt_n":20,"prompt_ms":50.0}}\n\n'
                            "data: [DONE]\n\n"
                        ).encode("utf-8")
                    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
                return httpx.Response(200, json={
                    "id": "ns1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
                    "timings": {"predicted_n": 25, "predicted_per_second": 28.5, "cache_n": 50, "prompt_n": 50, "prompt_ms": 80.0},
                })
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return create_client()

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.events = events
        c.app.state.store.replace_session({
            "status": "running",
            "gpu": "T4",
            "started_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
        })
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        # 1. Non-streaming: publishes live start (request_count=1) and final completion snapshot
        r1 = c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]}, headers=headers)
        assert r1.status_code == 200
        m1 = [e for e in events.history if e.get("type") == "metrics"]
        assert len(m1) >= 2
        assert m1[0]["live"] is True and m1[0]["request_count"] == 1
        assert m1[-1]["live"] is False
        assert m1[-1]["request_count"] == 1
        assert m1[-1]["token_count"] == 125
        assert m1[-1]["generation_speed"] == 28.5

        # 2. Streaming with usage/timings: start, mid-stream live delta, and final authoritative snapshot (no double-count)
        events.history.clear()
        with c.stream("POST", "/v1/chat/completions", json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "s"}]}, headers=headers) as r2:
            assert r2.status_code == 200
            _ = r2.read()
        m2 = [e for e in events.history if e.get("type") == "metrics"]
        assert len(m2) >= 3
        assert m2[0]["live"] is True and m2[0]["request_count"] == 2
        assert any(e.get("live") is True and e["token_count"] > 125 for e in m2[1:-1])
        assert m2[-1]["live"] is False
        assert m2[-1]["request_count"] == 2
        assert m2[-1]["token_count"] == 175
        assert m2[-1]["generation_speed"] == 22.0
        assert store.get("session", "token_count") == 175

        # 3. Streaming fallback without usage/timings still pushes final metrics snapshot
        events.history.clear()
        with c.stream("POST", "/v1/chat/completions", json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "fallback"}]}, headers=headers) as r3:
            assert r3.status_code == 200
            _ = r3.read()
        m3 = [e for e in events.history if e.get("type") == "metrics"]
        assert len(m3) >= 2
        assert m3[-1]["live"] is False
        assert m3[-1]["request_count"] == 3
        assert m3[-1]["token_count"] > 175


def test_events_websocket_skips_historical_metrics_and_streams_live_metrics(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    events = EventBus()
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.delenv("LOCALCOLAB_ADMIN_TOKEN", raising=False)

    asyncio.run(events.publish({"type": "log", "level": "info", "message": "boot ok"}))
    asyncio.run(events.publish({"type": "metrics", "request_count": 99, "token_count": 9999, "generation_speed": 88.0}))

    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.events = events
        with c.websocket_connect("/api/events", headers={"Host": "127.0.0.1", "Origin": "http://127.0.0.1"}) as ws:
            first = ws.receive_json()
            assert first["type"] == "log"
            assert first["message"] == "boot ok"

            # Publish a fresh live metrics event and verify it streams immediately
            c.portal.call(events.publish, {"type": "metrics", "live": False, "request_count": 1, "token_count": 150, "generation_speed": 24.5})
            second = ws.receive_json()
            assert second["type"] == "metrics"
            assert second["request_count"] == 1
            assert second["token_count"] == 150
            assert second["generation_speed"] == 24.5
