from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

import app.api.openai as openai_module
import app.main as main_module
from app.core.events import EventBus
from app.core.state import StateStore
from app.services.session_manager import SessionManager

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"


def _load_bootstrap(config: dict | None = None) -> dict:
    cfg = config or {"repo_id": "Qwen/Qwen3.5-9B-GGUF", "context_size": "AUTO", "parallel_requests": "AUTO"}
    rendered = TEMPLATE_PATH.read_text("utf-8").replace("__CONFIG_JSON__", repr(json.dumps(cfg)))
    ns: dict = {}
    exec(compile(rendered, str(TEMPLATE_PATH), "exec"), ns)
    return ns


def test_server_launch_args_include_verified_tuning_and_no_disk_slot_cache(tmp_path):
    ns = _load_bootstrap()
    t4_tuning = ns["select_server_tuning"]("Tesla T4", 15.0)
    cmd_t4 = ns["build_llama_server_command"](
        Path("/usr/bin/llama-server"),
        tmp_path / "model.gguf",
        98304,
        1,
        "Qwen3.5-9B-GGUF",
        t4_tuning,
    )
    assert "--cache-prompt" in cmd_t4
    assert cmd_t4[cmd_t4.index("--cache-reuse") + 1] == "256"
    assert cmd_t4[cmd_t4.index("--cache-ram") + 1] == "4096"
    assert cmd_t4[cmd_t4.index("--slot-prompt-similarity") + 1] == "0.5"
    assert cmd_t4[cmd_t4.index("--flash-attn") + 1] == "on"
    assert cmd_t4[cmd_t4.index("--cache-type-k") + 1] == "q8_0"
    assert cmd_t4[cmd_t4.index("--cache-type-v") + 1] == "q8_0"
    assert cmd_t4[cmd_t4.index("--batch-size") + 1] == "2048"
    assert cmd_t4[cmd_t4.index("--ubatch-size") + 1] == "1024"
    # Never persist prompt cache to disk across sessions
    assert "--slot-save-path" not in cmd_t4

    l4_tuning = ns["select_server_tuning"]("NVIDIA L4", 24.0)
    cmd_l4 = ns["build_llama_server_command"](
        Path("/usr/bin/llama-server"),
        tmp_path / "model.gguf",
        131072,
        2,
        "Qwen3.5-9B-GGUF",
        l4_tuning,
    )
    assert cmd_l4[cmd_l4.index("--batch-size") + 1] == "4096"
    assert cmd_l4[cmd_l4.index("--ubatch-size") + 1] == "1024"

    # FA off forces f16 KV cache (no --cache-type-k/v)
    no_fa_tuning = ns["select_server_tuning"]("Tesla T4", 15.0, flash_attn=False)
    assert no_fa_tuning["kv_cache_type"] == "f16"
    cmd_no_fa = ns["build_llama_server_command"](
        Path("/usr/bin/llama-server"), tmp_path / "model.gguf", 49152, 1, "m", no_fa_tuning,
    )
    assert cmd_no_fa[cmd_no_fa.index("--flash-attn") + 1] == "off"
    assert "--cache-type-k" not in cmd_no_fa
    assert "--cache-type-v" not in cmd_no_fa


def test_flash_attention_fallback_logs_recomputes_f16_and_retries(tmp_path, monkeypatch):
    ns = _load_bootstrap()
    server_log = tmp_path / "llama-server.log"
    ns["SERVER_LOG"] = server_log
    events: list[dict] = []
    ns["emit"] = lambda phase, message, progress=None, step_progress=None: events.append(
        {"phase": phase, "message": message}
    )

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, pid: int, code: int | None):
            self.pid = pid
            self._code = code

        def poll(self):
            return self._code

    def _fake_popen(cmd, stdout=None, **kwargs):
        seen_cmds.append(list(cmd))
        if len(seen_cmds) == 1:
            stdout.write(b"error: flash-attn is not supported for this model\n")
            stdout.flush()
            stdout.close()
            return _FakeProc(101, 1)
        stdout.close()
        return _FakeProc(202, None)

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(ns["subprocess"], "Popen", _fake_popen)
    monkeypatch.setattr(ns["urllib"].request, "urlopen", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(ns["time"], "sleep", lambda _s: None)

    tuning = ns["select_server_tuning"]("Tesla T4", 15.0)
    proc, final_ctx, final_par, oom_retries = ns["start_llama_server"](
        Path("/usr/bin/llama-server"),
        tmp_path / "model.gguf",
        98304,
        1,
        tuning=tuning,
        auto_context_recompute=lambda kv: (49152, 1) if kv == "f16" else (98304, 1),
        poll_interval=0.0,
        max_polls=2,
    )
    assert proc.pid == 202
    assert oom_retries == 0
    assert final_ctx == 49152
    assert final_par == 1
    assert tuning["flash_attn"] is False
    assert tuning["kv_cache_type"] == "f16"
    assert len(seen_cmds) == 2
    assert "--flash-attn" in seen_cmds[0] and seen_cmds[0][seen_cmds[0].index("--flash-attn") + 1] == "on"
    assert seen_cmds[1][seen_cmds[1].index("--flash-attn") + 1] == "off"
    assert "--cache-type-k" not in seen_cmds[1]
    assert any("falling back to --flash-attn off" in e["message"] for e in events)


def test_kv_cache_type_consistency_in_fallback_math(tmp_path):
    ns = _load_bootstrap()
    blob = tmp_path / "opaque.gguf"
    with blob.open("wb") as fh:
        fh.seek(int(5.68 * 1024 ** 3) - 1)
        fh.write(b"\0")
    q8 = ns["choose_runtime_details"](blob, 15.0, 14.5, kv_cache_type="q8_0")
    f16 = ns["choose_runtime_details"](blob, 15.0, 14.5, kv_cache_type="f16")
    assert q8["kv_bytes_per_token"] == 131_072.0 * (1.0625 / 2.0)
    assert f16["kv_bytes_per_token"] == 131_072.0
    assert q8["context"] > f16["context"]


def test_gateway_injects_cache_prompt_and_records_metrics_non_stream_and_stream(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "state.json")
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    captured_payloads: list[dict] = []

    def fake_upstream(request):
        async def create_client():
            def handler(req):
                body = json.loads(req.content.decode("utf-8"))
                captured_payloads.append(body)
                if body.get("stream"):
                    sse = (
                        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
                        b'data: {"id":"c1","choices":[],"usage":{"prompt_tokens":10000,"completion_tokens":50,'
                        b'"total_tokens":10050,"prompt_tokens_details":{"cached_tokens":9200}},'
                        b'"timings":{"cache_n":9200,"prompt_n":800,"prompt_ms":350.5,"predicted_n":50,'
                        b'"predicted_per_second":31.2}}\n\n'
                        b'data: [DONE]\n\n'
                    )
                    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
                return httpx.Response(200, json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 12000,
                        "completion_tokens": 100,
                        "total_tokens": 12100,
                        "prompt_tokens_details": {"cached_tokens": 11400},
                    },
                    "timings": {
                        "cache_n": 11400,
                        "prompt_n": 600,
                        "prompt_ms": 420.0,
                        "predicted_n": 100,
                        "predicted_per_second": 28.4,
                    },
                })
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return create_client()

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    with TestClient(main_module.app, base_url="http://127.0.0.1") as c:
        c.app.state.store.replace_session({"status": "running"})
        headers = {"Authorization": f"Bearer {store.get('api_key')}"}
        msgs = [{"role": "system", "content": "big system prompt"}, {"role": "user", "content": "do task"}]

        # Non-streaming request
        r1 = c.post("/v1/chat/completions", json={"model": "m", "messages": msgs}, headers=headers)
        assert r1.status_code == 200
        assert captured_payloads[0]["cache_prompt"] is True
        assert captured_payloads[0]["messages"] == msgs  # never compressed or altered

        s1 = store.get("session")
        assert s1["last_prompt_tokens"] == 12000
        assert s1["last_cached_tokens"] == 11400
        assert s1["total_cached_tokens"] == 11400
        assert s1["last_prefill_ms"] == 420.0
        assert s1["generation_speed"] == 28.4

        # Streaming request captures usage + timings passively
        r2 = c.post("/v1/chat/completions", json={"model": "m", "messages": msgs, "stream": True}, headers=headers)
        assert r2.status_code == 200
        assert captured_payloads[1]["cache_prompt"] is True
        assert captured_payloads[1]["stream_options"]["include_usage"] is True
        assert "hi" in r2.text

        s2 = store.get("session")
        assert s2["last_prompt_tokens"] == 10000
        assert s2["last_cached_tokens"] == 9200
        assert s2["total_cached_tokens"] == 20600
        assert s2["last_prefill_ms"] == 350.5
        assert s2["generation_speed"] == 31.2

        # Respects explicit caller cache_prompt=false
        r3 = c.post("/v1/chat/completions", json={"model": "m", "messages": msgs, "cache_prompt": False}, headers=headers)
        assert r3.status_code == 200
        assert captured_payloads[2]["cache_prompt"] is False

        # Log events contain cache hit & prefill numbers
        logs = [e["message"] for e in c.app.state.events.history if e.get("type") == "log"]
        assert any("prompt 12000 tok (cached 11400, 95% hit), prefill 420 ms, gen 28.4 tok/s" in m for m in logs)
        assert any("prompt 10000 tok (cached 9200, 92% hit), prefill 350 ms, gen 31.2 tok/s" in m for m in logs)


def test_session_stop_invalidates_cache_key_and_metrics(tmp_path):
    class _FakeTunnel:
        async def stop(self):
            return None

    store = StateStore(tmp_path / "state.json")
    store.replace_session({
        "status": "running",
        "session_name": None,
        "repo_id": "Qwen/Qwen3.5-9B-GGUF",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "cache_key": "sess-1:Qwen/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q4_K_M.gguf",
        "last_prompt_tokens": 5000,
        "last_cached_tokens": 4500,
        "last_prefill_ms": 210.0,
        "total_cached_tokens": 9000,
    })
    manager = SessionManager(object(), object(), _FakeTunnel(), store, EventBus())
    asyncio.run(manager.stop())
    after = store.get("session")
    assert after["cache_key"] is None
    assert after["last_prompt_tokens"] == 0
    assert after["last_cached_tokens"] == 0
    assert after["last_prefill_ms"] == 0.0
    assert after["total_cached_tokens"] == 0
