from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import app.api.openai as openai_module
import app.main as main_module
from app.core.state import StateStore


def _make_client(tmp_path, monkeypatch, upstream_handler, *, session_overrides=None):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    async def fake_upstream(request):
        return httpx.AsyncClient(transport=httpx.MockTransport(upstream_handler))

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    return store


def test_playground_requires_csrf_and_admin_auth_without_api_key(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.setenv("LOCALCOLAB_ADMIN_TOKEN", "test-admin-secret-token-123456")

    async def fake_upstream(request):
        def handler(req):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}\n\n'
                    b'data: [DONE]\n\n'
                ),
            )

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    body = {"messages": [{"role": "user", "content": "hello"}], "stream": True}

    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running", "repo_id": "unsloth/Qwen3.5-9B-GGUF"})

        # Missing CSRF header -> 403 (or 401 before unlock; check unlocked CSRF + locked 401)
        assert c.post("/api/playground/chat", json=body, headers={"X-LocalColab-Request": "1"}).status_code == 401

        unlock = c.post(
            "/api/ui/unlock",
            json={"token": "test-admin-secret-token-123456"},
            headers={"X-LocalColab-Request": "1"},
        )
        assert unlock.status_code == 200

        # Missing CSRF header after unlock -> 403
        assert c.post("/api/playground/chat", json=body).status_code == 403

        # Works with admin cookie + CSRF header, NO /v1 API key needed
        resp = c.post("/api/playground/chat", json=body, headers={"X-LocalColab-Request": "1"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert '"Hi"' in resp.text
        assert "[DONE]" in resp.text
        # Browser response must never leak the /v1 API key
        assert store.get("api_key") not in resp.text


def test_playground_explicit_state_errors(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    body = {"messages": [{"role": "user", "content": "hello"}], "stream": True}
    headers = {"X-LocalColab-Request": "1"}

    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        # Idle -> 503
        c.app.state.store.replace_session({"status": "idle"})
        r_idle = c.post("/api/playground/chat", json=body, headers=headers)
        assert r_idle.status_code == 503
        assert "No model session" in r_idle.text

        # Reconnecting -> 503 with Retry-After and tunnel_reconnecting code
        c.app.state.store.replace_session({"status": "reconnecting"})
        r_reconn = c.post("/api/playground/chat", json=body, headers=headers)
        assert r_reconn.status_code == 503
        assert r_reconn.headers.get("retry-after") == "5"
        assert r_reconn.json()["detail"]["code"] == "tunnel_reconnecting"


def test_playground_validation_rejects_bad_inputs_and_attachments(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    headers = {"X-LocalColab-Request": "1"}

    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running", "repo_id": "owner/model-GGUF"})

        bad_payloads = [
            {"messages": []},
            {"messages": "hello"},
            {"messages": [{"role": "tool", "content": "x"}]},
            {"messages": [{"role": "user", "content": [{"type": "image_url", "url": "http://x"}]}]},
            {"messages": [{"role": "user", "content": "   "}]},
            {"messages": [{"role": "user", "content": "hi"}], "images": ["abc"]},
            {"messages": [{"role": "user", "content": "hi"}], "attachments": ["a.png"]},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": 3.5},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": True},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": False},
            {"messages": [{"role": "user", "content": "hi"}], "top_p": 0},
        ]
        for payload in bad_payloads:
            r = c.post("/api/playground/chat", json=payload, headers=headers)
            assert r.status_code == 400, f"Expected 400 for {payload}, got {r.status_code}: {r.text}"


def test_playground_chunked_body_limit(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.setattr(
        openai_module,
        "settings",
        SimpleNamespace(
            max_request_bytes=40,
            request_timeout_seconds=10.0,
            local_api_host="127.0.0.1",
            local_api_port=18650,
        ),
    )

    def gen():
        yield b'{"messages":[{"role":"user","content":"'
        yield b"x" * 100
        yield b'"}]}'

    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running"})
        resp = c.post(
            "/api/playground/chat",
            content=gen(),
            headers={"X-LocalColab-Request": "1", "content-type": "application/json"},
        )
        assert resp.status_code == 413


def test_playground_streaming_records_metrics_and_never_persists_or_logs_content(tmp_path, monkeypatch, caplog):
    prompt_canary = "SUPER_SECRET_USER_PROMPT_CANARY_987654"
    reply_canary = "SUPER_SECRET_MODEL_REPLY_CANARY_123456"
    seen_upstream: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen_upstream["body"] = json.loads(req.content.decode("utf-8"))
        sse = (
            f'data: {{"choices":[{{"delta":{{"content":"{reply_canary}"}}}}]}}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":8,"total_tokens":19},'
            '"timings":{"predicted_n":8,"predicted_per_second":16.4,"prompt_ms":38.2,"cache_n":5}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    store = _make_client(tmp_path, monkeypatch, handler)
    caplog.set_level(logging.DEBUG)

    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({
            "status": "running",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        })
        resp = c.post(
            "/api/playground/chat",
            json={"messages": [{"role": "user", "content": prompt_canary}], "stream": True},
            headers={"X-LocalColab-Request": "1"},
        )
        assert resp.status_code == 200
        assert reply_canary in resp.text
        assert seen_upstream["body"]["model"] == "Qwen3.5-9B-GGUF"
        assert seen_upstream["body"]["stream"] is True
        assert seen_upstream["body"]["stream_options"] == {"include_usage": True}

        # Metrics updated from usage/timings
        assert store.get("session", "request_count") == 1
        assert store.get("session", "token_count") == 19
        assert abs(float(store.get("session", "generation_speed")) - 16.4) < 0.05

        # Privacy canary: prompt & reply MUST NOT appear in any persisted file, event history, or logs
        for filename in ("state.json", "history.json", "notifications.json"):
            fpath = tmp_path / filename
            if fpath.exists():
                content = fpath.read_text(encoding="utf-8")
                assert prompt_canary not in content, f"Prompt leaked to {filename}"
                assert reply_canary not in content, f"Reply leaked to {filename}"

        events_dump = json.dumps(list(c.app.state.events.history))
        assert prompt_canary not in events_dump
        assert reply_canary not in events_dump
        assert prompt_canary not in caplog.text
        assert reply_canary not in caplog.text


def test_playground_disconnect_cancels_upstream_and_releases_slot(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    closed_flags = {"response": False, "client": False}

    class FakeAsyncStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":"part2"}}]}\n\n'

        async def aclose(self):
            closed_flags["response"] = True

    class FakeResponse:
        status_code = 200

        async def aiter_bytes(self):
            yield b'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n'
            yield b'data: {"choices":[{"delta":{"content":"part2"}}]}\n\n'

        async def aclose(self):
            closed_flags["response"] = True

    class FakeClient:
        def build_request(self, method, url, content=None, headers=None):
            return httpx.Request(method, url, content=content, headers=headers)

        async def send(self, req, stream=False):
            return FakeResponse()

        async def aclose(self):
            closed_flags["client"] = True

    async def fake_upstream(request):
        return FakeClient()

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)

    class DisconnectingRequest:
        def __init__(self, app):
            self.app = app
            self.headers = {"content-type": "application/json"}
            self.method = "POST"
            self._disconnected_checks = 0

        async def stream(self):
            yield b'{"messages":[{"role":"user","content":"stop me"}],"stream":true}'

        async def is_disconnected(self):
            self._disconnected_checks += 1
            return self._disconnected_checks >= 2

    async def run():
        with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
            c.app.state.store.replace_session({"status": "running", "repo_id": "owner/model"})
            fake_req = DisconnectingRequest(c.app)
            resp = await openai_module.playground_chat_completions(fake_req)
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk)
            assert len(chunks) == 1
            assert b"part1" in chunks[0]
            assert closed_flags["response"] is True
            assert closed_flags["client"] is True
            # Disconnected stream must NOT record a completed token/speed metric
            assert store.get("session", "token_count") == 0
            # Concurrency queue must be drained
            if openai_module._v1_queue is not None:
                assert openai_module._v1_queue.qsize() == 0

    asyncio.run(run())
