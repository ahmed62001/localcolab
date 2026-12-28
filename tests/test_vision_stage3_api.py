from __future__ import annotations

import base64
import json
import logging
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

import app.api.openai as openai_module
import app.main as main_module
from app.core.security import redact
from app.core.state import StateStore

# Valid 1x1 PNG bytes
_TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_TINY_PNG_URI = "data:image/png;base64," + base64.b64encode(_TINY_PNG_BYTES).decode("ascii")
_HTTPS_IMG_URL = "https://example.com/sample-chart.png"


def _make_vision_client(tmp_path, monkeypatch, captured_bodies: list[dict], *, vision: bool, upstream_status: int = 200, upstream_json: dict | None = None):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)

    async def fake_upstream(request):
        def handler(req: httpx.Request) -> httpx.Response:
            if req.content:
                captured_bodies.append(json.loads(req.content.decode("utf-8")))
            if upstream_status >= 400:
                return httpx.Response(upstream_status, json=upstream_json or {"error": {"message": "upstream fail"}})
            return httpx.Response(200, json=upstream_json or {
                "id": "chatcmpl-vis",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "I see a red pixel."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 6, "total_tokens": 126},
            })
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    ctx = TestClient(main_module.app, base_url="http://127.0.0.1")
    return ctx, store, vision


def test_gateway_passes_data_uri_and_https_image_url_unchanged(tmp_path, monkeypatch, caplog):
    captured: list[dict] = []
    ctx, store, vision = _make_vision_client(tmp_path, monkeypatch, captured, vision=True)
    caplog.set_level(logging.DEBUG)

    user_parts = [
        {"type": "text", "text": "Compare these two images."},
        {"type": "image_url", "image_url": {"url": _TINY_PNG_URI, "detail": "high"}},
        {"type": "image_url", "image_url": {"url": _HTTPS_IMG_URL}},
    ]
    payload = {
        "model": "Qwen3.5-9B-GGUF",
        "messages": [{"role": "user", "content": user_parts}],
    }

    with ctx as c:
        c.app.state.store.replace_session({"status": "running", "vision": vision, "repo_id": "unsloth/Qwen3.5-9B-GGUF"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}
        resp = c.post("/v1/chat/completions", json=payload, headers=headers)
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "I see a red pixel."
        assert len(captured) == 1
        assert captured[0]["messages"] == [{"role": "user", "content": user_parts}]

        # Image payload must never be logged or persisted
        b64_part = _TINY_PNG_URI.split(",", 1)[1]
        events_dump = json.dumps(list(c.app.state.events.history))
        assert b64_part not in events_dump
        assert b64_part not in caplog.text
        for fname in ("state.json", "history.json", "notifications.json"):
            fpath = tmp_path / fname
            if fpath.exists():
                assert b64_part not in fpath.read_text("utf-8")


def test_text_only_session_rejects_image_url_with_clear_400(tmp_path, monkeypatch):
    captured: list[dict] = []
    ctx, store, vision = _make_vision_client(tmp_path, monkeypatch, captured, vision=False)

    with ctx as c:
        c.app.state.store.replace_session({"status": "running", "vision": vision, "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        for url in (_TINY_PNG_URI, _HTTPS_IMG_URL):
            resp = c.post(
                "/v1/chat/completions",
                json={
                    "model": "Qwen2.5-Coder-7B-Instruct-GGUF",
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is this?"},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    }],
                },
                headers=headers,
            )
            assert resp.status_code == 400
            detail = resp.json()["detail"]
            assert detail["code"] == "vision_not_supported"
            assert "does not support images" in detail["message"].lower()

        assert captured == []
        assert store.get("session", "request_count") == 0


def test_image_size_count_and_scheme_limits_with_redaction(tmp_path, monkeypatch, caplog):
    captured: list[dict] = []
    ctx, store, vision = _make_vision_client(tmp_path, monkeypatch, captured, vision=True)
    monkeypatch.setattr(
        openai_module,
        "settings",
        SimpleNamespace(
            max_request_bytes=4 * 1024 * 1024,
            max_image_bytes=200,
            max_images_per_request=2,
            request_timeout_seconds=10.0,
            local_api_host="127.0.0.1",
            local_api_port=18650,
        ),
    )
    caplog.set_level(logging.DEBUG)

    oversized_b64 = base64.b64encode(b"\x89PNG" + b"A" * 512).decode("ascii")
    oversized_uri = f"data:image/png;base64,{oversized_b64}"

    with ctx as c:
        c.app.state.store.replace_session({"status": "running", "vision": vision, "repo_id": "unsloth/Qwen3.5-9B-GGUF"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}

        # 1. Oversized image -> 413 without echoing/logging payload
        r_big = c.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": oversized_uri}}]}],
            },
            headers=headers,
        )
        assert r_big.status_code == 413
        assert "maximum allowed size" in r_big.json()["detail"].lower()
        assert oversized_b64[:32] not in r_big.text
        assert oversized_b64[:32] not in caplog.text

        # 2. Too many images -> 400
        r_many = c.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _TINY_PNG_URI}},
                        {"type": "image_url", "image_url": {"url": _TINY_PNG_URI}},
                        {"type": "image_url", "image_url": {"url": _TINY_PNG_URI}},
                    ],
                }],
            },
            headers=headers,
        )
        assert r_many.status_code == 400
        assert "too many images" in r_many.json()["detail"].lower()

        # 3. Disallowed URL schemes / MIME types -> 400
        for bad_url in (
            "http://example.com/plain-http.png",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii"),
            "data:text/plain;base64," + base64.b64encode(b"hello").decode("ascii"),
        ):
            r_bad = c.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad_url}}]}],
                },
                headers=headers,
            )
            assert r_bad.status_code == 400, f"Expected 400 for {bad_url}"

        assert captured == []

    # Verify redact() strips data URI payloads from upstream errors
    echoed = f"Upstream rejected image: {_TINY_PNG_URI}"
    cleaned = redact(echoed)
    assert "[REDACTED_IMAGE_DATA]" in cleaned
    assert _TINY_PNG_URI.split(",", 1)[1] not in cleaned


def test_playground_endpoint_accepts_images_for_vision_and_rejects_text_only(tmp_path, monkeypatch):
    captured: list[dict] = []
    ctx, store, _ = _make_vision_client(tmp_path, monkeypatch, captured, vision=True)
    headers = {"X-LocalColab-Request": "1"}

    image_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this image"},
            {"type": "image_url", "image_url": {"url": _TINY_PNG_URI}},
        ],
    }

    with ctx as c:
        # Vision session -> passes through unchanged
        c.app.state.store.replace_session({"status": "running", "vision": True, "repo_id": "unsloth/Qwen3.5-9B-GGUF"})
        r_ok = c.post("/api/playground/chat", json={"messages": [image_msg], "stream": False}, headers=headers)
        assert r_ok.status_code == 200
        assert captured[0]["messages"] == [image_msg]

        # Image-only message (no text part) is also accepted on vision session
        img_only_msg = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _TINY_PNG_URI}}]}
        r_only = c.post("/api/playground/chat", json={"messages": [img_only_msg], "stream": False}, headers=headers)
        assert r_only.status_code == 200
        assert captured[1]["messages"] == [img_only_msg]

        # Text-only session -> clear 400
        c.app.state.store.replace_session({"status": "running", "vision": False, "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"})
        r_txt = c.post("/api/playground/chat", json={"messages": [image_msg], "stream": False}, headers=headers)
        assert r_txt.status_code == 400
        assert r_txt.json()["detail"]["code"] == "vision_not_supported"
        assert len(captured) == 2

        # Upstream error echoing data URI gets redacted in event log
        secret_uri = _TINY_PNG_URI
        assert secret_uri.split(",", 1)[1] not in json.dumps(list(c.app.state.events.history))
