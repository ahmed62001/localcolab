import json

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.api.openai as openai_module
from app.core.state import StateStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    def fake_upstream(request):
        async def create_client():
            def handler(req):
                if req.url.path.endswith("/models"):
                    return httpx.Response(200, json={"object": "list", "data": [{"id": "mock-model"}]})
                return httpx.Response(200, json={
                    "id": "chatcmpl-mock", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "mock response"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
                })
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return create_client()
    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running"})
        yield c, store


def test_openai_api_rejects_missing_or_wrong_key(client):
    c, store = client
    payload = {"model": "mock-model", "messages": [{"role": "user", "content": "hello"}]}
    assert c.post("/v1/chat/completions", json=payload).status_code == 401
    assert c.post("/v1/chat/completions", json=payload,
                  headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_openai_api_proxies_with_valid_bearer_key(client):
    c, store = client
    payload = {"model": "mock-model", "messages": [{"role": "user", "content": "hello"}]}
    response = c.post("/v1/chat/completions", json=payload,
                      headers={"Authorization": f"Bearer {store.get('api_key')}"})
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "mock response"
    assert store.get("session", "request_count") == 1
    assert store.get("session", "token_count") == 7


def test_openai_models_endpoint(client):
    c, store = client
    response = c.get("/v1/models", headers={"x-api-key": store.get("api_key")})
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "mock-model"


def test_local_access_guard_rejects_untrusted_host(client):
    c, _ = client
    response = c.get("/api/state", headers={"host": "attacker.example"})
    assert response.status_code == 403


def test_local_access_guard_rejects_cross_origin_request(client):
    c, _ = client
    response = c.get("/api/state", headers={
        "origin": "https://attacker.example",
        "host": "127.0.0.1",
    })
    assert response.status_code == 403


def test_state_uses_the_accepted_host_for_connection_url(client):
    c, _ = client
    response = c.get("/api/state", headers={"host": "localhost:8765"})
    assert response.status_code == 200
    assert response.json()["connection"]["base_url"] == "http://localhost:8765/v1"


def test_health_and_static_ui_are_served(client):
    c, _ = client
    health = c.get("/healthz")
    page = c.get("/")
    script = c.get("/assets/app.js")
    assert health.status_code == 200
    assert page.status_code == 200 and "LocalColab" in page.text
    assert script.status_code == 200 and "translations" in script.text


def test_container_restart_marks_persisted_session_stale(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    store.replace_session({
        "status": "running", "session_name": "localcolab-test",
        "repo_id": "owner/model", "filename": "model.gguf",
    })
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        state = c.get("/api/state").json()
        assert state["session"]["status"] == "stale"
        assert "restarted" in state["session"]["message"].lower()
        assert state["session"]["session_name"] == "localcolab-test"


def test_state_masks_api_key_and_sets_security_headers(client):
    c, store = client
    state_resp = c.get("/api/state")
    assert state_resp.status_code == 200
    assert state_resp.json()["connection"]["api_key"] is None
    assert state_resp.json()["connection"]["api_key_configured"] is True
    assert state_resp.headers["x-content-type-options"] == "nosniff"
    assert state_resp.headers["x-frame-options"] == "DENY"
    assert state_resp.headers["referrer-policy"] == "no-referrer"
    assert state_resp.headers["cache-control"] == "no-store"
    assert "script-src 'self'" in state_resp.headers["content-security-policy"]
    assert "unsafe-inline" not in state_resp.headers["content-security-policy"]

    # Mutating control route requires X-LocalColab-Request header
    assert c.post("/api/key/reveal").status_code == 403
    reveal = c.post("/api/key/reveal", headers={"X-LocalColab-Request": "1"})
    assert reveal.status_code == 200
    assert reveal.json()["api_key"] == store.get("api_key")


def test_local_access_guard_rejects_userinfo_and_scheme_mismatch(client):
    c, _ = client
    assert c.get("/api/state", headers={"host": "evil@127.0.0.1:8765"}).status_code == 403
    assert c.get("/api/state", headers={"host": "127.0.0.1:8765/evil"}).status_code == 403
    assert c.get("/api/state", headers={"host": "127.0.0.1", "origin": "https://127.0.0.1"}).status_code == 403
    assert c.get("/api/state", headers={"host": "127.0.0.1", "sec-fetch-site": "cross-site"}).status_code == 403


def test_local_access_guard_rejects_duplicate_host_header(client):
    import asyncio
    from app.core.local_access import LocalAccessGuard

    async def dummy(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = []
    async def capture(msg):
        sent.append(msg)

    async def run():
        guard = LocalAccessGuard(dummy, {"127.0.0.1"})
        scope = {
            "type": "http",
            "scheme": "http",
            "path": "/api/state",
            "headers": [(b"host", b"evil.example"), (b"host", b"127.0.0.1")],
        }
        await guard(scope, None, capture)

    asyncio.run(run())
    assert sent[0]["status"] == 403


def test_admin_token_locks_api_and_websocket_until_unlocked(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.setenv("LOCALCOLAB_ADMIN_TOKEN", "test-admin-secret-token-123456")
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        assert c.get("/api/state").status_code == 401
        assert c.get("/api/events/history").status_code == 401
        assert c.post("/api/key/reveal", headers={"X-LocalColab-Request": "1"}).status_code == 401

        bad = c.post("/api/ui/unlock", json={"token": "wrong"}, headers={"X-LocalColab-Request": "1"})
        assert bad.status_code == 401

        good = c.post(
            "/api/ui/unlock",
            json={"token": "test-admin-secret-token-123456"},
            headers={"X-LocalColab-Request": "1"},
        )
        assert good.status_code == 200
        assert c.get("/api/state").status_code == 200
        assert c.post("/api/key/reveal", headers={"X-LocalColab-Request": "1"}).status_code == 200

        out = c.post("/api/ui/logout", headers={"X-LocalColab-Request": "1"})
        assert out.status_code == 200
        assert c.get("/api/state").status_code == 401

        # Direct bearer header works for non-browser automation
        assert c.get("/api/state", headers={"Authorization": "Bearer test-admin-secret-token-123456"}).status_code == 200


def test_non_loopback_host_requires_admin_token_on_startup(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.setenv("LOCALCOLAB_ALLOWED_HOSTS", "127.0.0.1,192.168.1.50")
    monkeypatch.delenv("LOCALCOLAB_ADMIN_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="LOCALCOLAB_ADMIN_TOKEN"):
        with TestClient(main_module.app, base_url="http://127.0.0.1"):
            pass


def _app_with_client(app, client: tuple[str, int]):
    async def _wrapped(scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            scope = {**scope, "client": client}
        await app(scope, receive, send)

    return _wrapped


def test_admin_header_brute_force_throttled_and_isolated_per_ip(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.setenv("LOCALCOLAB_ADMIN_TOKEN", "test-admin-secret-token-123456")

    with TestClient(_app_with_client(main_module.app, ("192.168.1.50", 50000)), base_url="http://127.0.0.1") as attacker:
        owner = TestClient(_app_with_client(main_module.app, ("192.168.1.10", 50000)), base_url="http://127.0.0.1")

        # Bare unauthenticated requests (no header credentials) return 401 and do not trigger lockout.
        for _ in range(main_module.MAX_AUTH_FAILURES_PER_WINDOW + 3):
            assert attacker.get("/api/state").status_code == 401

        # Header brute-force attempts across Bearer and X-LocalColab-Admin-Token share the per-IP limit.
        for i in range(main_module.MAX_AUTH_FAILURES_PER_WINDOW):
            if i % 2 == 0:
                resp = attacker.get("/api/state", headers={"Authorization": f"Bearer wrong-{i}"})
            else:
                resp = attacker.post(
                    "/api/key/reveal",
                    headers={"X-LocalColab-Request": "1", "X-LocalColab-Admin-Token": f"wrong-{i}"},
                )
            assert resp.status_code == 401

        # Once over the limit, header checks and unlock return 429 (even if the valid token is later guessed).
        assert attacker.get("/api/state", headers={"Authorization": "Bearer wrong-next"}).status_code == 429
        assert attacker.post(
            "/api/key/reveal",
            headers={"X-LocalColab-Request": "1", "X-LocalColab-Admin-Token": "test-admin-secret-token-123456"},
        ).status_code == 429
        assert attacker.post(
            "/api/ui/unlock",
            json={"token": "test-admin-secret-token-123456"},
            headers={"X-LocalColab-Request": "1"},
        ).status_code == 429
        with pytest.raises(Exception) as ws_exc:
            with attacker.websocket_connect(
                "/api/events",
                headers={
                    "Host": "127.0.0.1",
                    "Origin": "http://127.0.0.1",
                    "Authorization": "Bearer wrong-ws",
                },
            ):
                pass
        assert getattr(ws_exc.value, "code", None) == 1013

        # A different client IP (owner) is unaffected and can authenticate normally.
        assert owner.get(
            "/api/state",
            headers={"Authorization": "Bearer test-admin-secret-token-123456"},
        ).status_code == 200
        assert owner.post(
            "/api/key/reveal",
            headers={"X-LocalColab-Request": "1", "X-LocalColab-Admin-Token": "test-admin-secret-token-123456"},
        ).status_code == 200
        unlock = owner.post(
            "/api/ui/unlock",
            json={"token": "test-admin-secret-token-123456"},
            headers={"X-LocalColab-Request": "1"},
        )
        assert unlock.status_code == 200
        assert owner.get("/api/state").status_code == 200


def test_admin_csrf_header_and_ws_failures_share_rate_limit(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.setenv("LOCALCOLAB_ADMIN_TOKEN", "test-admin-secret-token-123456")

    with TestClient(_app_with_client(main_module.app, ("192.168.1.77", 50000)), base_url="http://127.0.0.1") as attacker:
        half = main_module.MAX_AUTH_FAILURES_PER_WINDOW // 2
        for i in range(half):
            resp = attacker.post("/api/ui/logout", headers={"Authorization": f"Bearer bad-logout-{i}"})
            assert resp.status_code == 403
        for i in range(main_module.MAX_AUTH_FAILURES_PER_WINDOW - half):
            with pytest.raises(Exception) as ws_exc:
                with attacker.websocket_connect(
                    "/api/events",
                    headers={
                        "Host": "127.0.0.1",
                        "Origin": "http://127.0.0.1",
                        "Authorization": f"Bearer bad-ws-{i}",
                    },
                ):
                    pass
            assert getattr(ws_exc.value, "code", None) == 1008

        assert attacker.post(
            "/api/ui/logout",
            headers={"Authorization": "Bearer test-admin-secret-token-123456"},
        ).status_code == 429
        assert attacker.get(
            "/api/state",
            headers={"Authorization": "Bearer test-admin-secret-token-123456"},
        ).status_code == 429
        assert attacker.post(
            "/api/ui/unlock",
            json={"token": "test-admin-secret-token-123456"},
            headers={"X-LocalColab-Request": "1"},
        ).status_code == 429


def test_openai_streaming_body_limit_blocks_chunked_overflow(client, monkeypatch):
    from types import SimpleNamespace
    c, store = client
    monkeypatch.setattr(openai_module, "settings", SimpleNamespace(
        max_request_bytes=32,
        request_timeout_seconds=10.0,
        local_api_host="127.0.0.1",
        local_api_port=18650,
    ))
    def gen():
        yield b'{"messages":[{"content":"'
        yield b"x" * 100
        yield b'"}]}'
    resp = c.post(
        "/v1/chat/completions",
        content=gen(),
        headers={"Authorization": f"Bearer {store.get('api_key')}", "content-type": "application/json"},
    )
    assert resp.status_code == 413


def test_upstream_400_context_error_surfaced_verbatim_non_streaming_and_streaming(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    upstream_msg = "request (18234 tokens) exceeds the available context size (16384 tokens), try increasing it"
    upstream_err = {
        "error": {
            "code": 400,
            "message": upstream_msg,
            "type": "exceed_context_size_error",
            "n_prompt_tokens": 18234,
            "n_ctx": 16384,
        }
    }

    async def fake_upstream(request):
        def handler(req):
            return httpx.Response(400, json=upstream_err)
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        r_non_stream = c.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            headers=headers,
        )
        assert r_non_stream.status_code == 400
        err_ns = r_non_stream.json()["error"]
        assert err_ns["code"] == "context_length_exceeded"
        assert err_ns["type"] == "invalid_request_error"
        assert err_ns["param"] == "messages"
        assert err_ns["n_prompt_tokens"] == 18234
        assert err_ns["n_ctx"] == 16384
        assert err_ns["upstream_type"] == "exceed_context_size_error"
        assert "maximum context length is 16384 tokens" in err_ns["message"]
        assert upstream_msg in err_ns["message"]

        r_stream = c.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            headers=headers,
        )
        assert r_stream.status_code == 400
        err_s = r_stream.json()["error"]
        assert err_s["code"] == "context_length_exceeded"
        assert err_s["type"] == "invalid_request_error"
        assert err_s["param"] == "messages"
        assert err_s["n_prompt_tokens"] == 18234
        assert err_s["n_ctx"] == 16384
        assert "maximum context length is 16384 tokens" in err_s["message"]
        assert upstream_msg in err_s["message"]

        log_messages = [e.get("message", "") for e in c.app.state.events.history if e.get("type") == "log"]
        assert any("HTTP 400" in m and upstream_msg in m for m in log_messages)


def test_context_overflow_400_owner_repro_no_trimming_and_non_context_400_untouched(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    owner_msg = "request (65612 tokens) exceeds the available context size (65536 tokens), try increasing it"
    captured_messages: list[list[dict]] = []
    mode = {"value": "json_overflow"}

    async def fake_upstream(request):
        def handler(req):
            body = json.loads(req.content.decode("utf-8"))
            captured_messages.append(body["messages"])
            if mode["value"] == "json_overflow":
                return httpx.Response(400, json={
                    "error": {
                        "code": 400,
                        "message": owner_msg,
                        "type": "exceed_context_size_error",
                        "n_prompt_tokens": 65612,
                        "n_ctx": 65536,
                    }
                })
            if mode["value"] == "plain_text_overflow":
                return httpx.Response(400, text=owner_msg)
            return httpx.Response(400, json={
                "error": {
                    "code": 400,
                    "message": "Invalid temperature value: must be >= 0",
                    "type": "invalid_request_error",
                }
            })
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    msgs = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "x" * 200},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "follow up"},
    ]
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        for m in ("json_overflow", "plain_text_overflow"):
            mode["value"] = m
            for stream_flag in (False, True):
                resp = c.post(
                    "/v1/chat/completions",
                    json={"model": "mock", "messages": msgs, "stream": stream_flag},
                    headers=headers,
                )
                assert resp.status_code == 400
                err = resp.json()["error"]
                assert err["code"] == "context_length_exceeded"
                assert err["type"] == "invalid_request_error"
                assert err["param"] == "messages"
                assert err["n_prompt_tokens"] == 65612
                assert err["n_ctx"] == 65536
                assert "65536" in err["message"]
                assert "65612" in err["message"]
                assert owner_msg in err["message"]

        # Gateway never trims or compresses messages (owner decision)
        assert len(captured_messages) == 4
        assert all(sent == msgs for sent in captured_messages)

        # Non-context 400 errors are NOT rewritten to context_length_exceeded
        mode["value"] = "other_400"
        other = c.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": msgs, "stream": False},
            headers=headers,
        )
        assert other.status_code == 400
        other_err = other.json()["error"]
        assert other_err["code"] == 400
        assert other_err["code"] != "context_length_exceeded"
        assert other_err["message"] == "Invalid temperature value: must be >= 0"


def test_cancelled_stream_closes_upstream_and_frees_slot(tmp_path, monkeypatch):
    import asyncio

    closed = {"count": 0}
    call_idx = {"n": 0}

    class TrackedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            await asyncio.sleep(0.05)
            yield b'data: [DONE]\n\n'

        async def aclose(self):
            closed["count"] += 1

    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    async def fake_upstream(request):
        def handler(req):
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                return httpx.Response(200, stream=TrackedStream(), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={
                "id": "chatcmpl-after-cancel",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        # Start streaming and cancel after first chunk
        with c.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            first = next(resp.iter_bytes())
            assert b"hi" in first
        assert closed["count"] >= 1
        assert openai_module._v1_queue is not None and openai_module._v1_queue.qsize() == 0

        # Subsequent request succeeds immediately
        after = c.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": [{"role": "user", "content": "next"}], "stream": False},
            headers=headers,
        )
        assert after.status_code == 200
        assert after.json()["choices"][0]["message"]["content"] == "ok"
        assert openai_module._v1_queue.qsize() == 0


def test_state_connection_includes_model_id(client):
    c, store = client
    store.replace_session({"repo_id": None})
    assert c.get("/api/state").json()["connection"]["model_id"] is None

    store.replace_session({"repo_id": "Qwen/Qwen3.5-9B-GGUF"})
    assert c.get("/api/state").json()["connection"]["model_id"] == "Qwen3.5-9B-GGUF"


def test_requests_during_reconnect_return_retryable_503(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "reconnecting"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        r_models = c.get("/v1/models", headers=headers)
        assert r_models.status_code == 503
        assert r_models.headers.get("retry-after") == "5"
        assert r_models.json()["detail"]["code"] == "tunnel_reconnecting"

        r_chat = c.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            headers=headers,
        )
        assert r_chat.status_code == 503
        assert r_chat.headers.get("retry-after") == "5"
        assert r_chat.json()["detail"]["code"] == "tunnel_reconnecting"

        r_stream = c.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            headers=headers,
        )
        assert r_stream.status_code == 503
        assert r_stream.headers.get("retry-after") == "5"
        assert r_stream.json()["detail"]["code"] == "tunnel_reconnecting"

        assert c.get("/api/state").json()["connection"]["tunnel_status"] == "reconnecting"


def test_inflight_cut_stream_surfaces_real_502_error(tmp_path, monkeypatch):
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n'
            raise httpx.ReadError("incomplete chunked read")

        async def aclose(self):
            pass

    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    async def fake_upstream(request):
        def handler(req):
            return httpx.Response(200, stream=BrokenStream(), headers={"content-type": "text/event-stream"})
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}
        resp = c.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.text
        assert "part1" in body
        assert "incomplete chunked read" in body
        assert '"code": 502' in body
        log_messages = [e.get("message", "") for e in c.app.state.events.history if e.get("type") == "log"]
        assert any("HTTP 502" in m and "incomplete chunked read" in m for m in log_messages)
