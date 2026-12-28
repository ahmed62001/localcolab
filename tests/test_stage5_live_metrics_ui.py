from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import httpx
import pytest
import uvicorn
import websockets

import app.api.openai as openai_module
import app.main as main_module
from app.core.state import StateStore


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_stage5_live_metrics_push_and_no_range_selector(tmp_path, monkeypatch):
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    store = StateStore(tmp_path / "state.json")
    api_key = store.get("api_key")
    started = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    store.update("auth", {"authenticated": True, "status": "authenticated", "email": "dev@example.com"})

    def fake_upstream(request):
        async def create_client():
            def handler(req):
                body = req.read().decode("utf-8")
                if '"stream": true' in body or '"stream":true' in body:
                    sse = (
                        'data: {"choices":[{"delta":{"content":"Streaming "}}]}\n\n'
                        'data: {"choices":[{"delta":{"content":"reply"}}]}\n\n'
                        'data: {"choices":[],"usage":{"prompt_tokens":60,"completion_tokens":30,"total_tokens":90},"timings":{"predicted_n":30,"predicted_per_second":29.2,"cache_n":45,"prompt_n":15,"prompt_ms":90.0}}\n\n'
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
                return httpx.Response(200, json={
                    "id": "live-1",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "total_tokens": 150,
                        "prompt_tokens_details": {"cached_tokens": 80},
                    },
                    "timings": {
                        "predicted_n": 50,
                        "predicted_per_second": 24.5,
                        "cache_n": 80,
                        "prompt_n": 20,
                        "prompt_ms": 120.0,
                    },
                })
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return create_client()

    monkeypatch.setattr(openai_module, "_upstream", fake_upstream)
    monkeypatch.setattr(main_module, "StateStore", lambda: store)
    monkeypatch.delenv("LOCALCOLAB_ADMIN_TOKEN", raising=False)

    orig_store = getattr(main_module.app.state, "store", None)
    orig_events = getattr(main_module.app.state, "events", None)
    orig_auth = getattr(main_module.app.state, "require_ui_auth", None)
    orig_token = getattr(main_module.app.state, "admin_token", None)

    port = _free_port()
    config = uvicorn.Config(main_module.app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    cdp_port = _free_port()
    chrome = None
    try:
        # Wait for server ready (lifespan has run and reset any persisted running status to stale)
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.05)

        main_module.app.state.require_ui_auth = False
        main_module.app.state.admin_token = ""
        store.replace_session({
            "status": "running",
            "session_name": "localcolab-live5",
            "gpu": "T4",
            "gpu_name": "Tesla T4",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "vision": True,
            "mmproj_filename": "mmproj-F16.gguf",
            "mmproj_size_bytes": 918166080,
            "started_at": started,
            "last_activity": datetime.now(timezone.utc).isoformat(),
            "progress": 100,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
            "message": "Model server is ready.",
            "vram_total_gb": 15.0,
            "vram_free_gb": 5.2,
            "context": 65536,
            "parallel": 1,
            "per_slot_context": 65536,
            "generation_speed": 0.0,
            "request_count": 0,
            "token_count": 0,
        })

        chrome = subprocess.Popen(
            [
                chromium,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--window-size=1360,920",
                f"--remote-debugging-port={cdp_port}",
                "about:blank",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        async def run_browser():
            targets = None
            for _ in range(40):
                try:
                    targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list").read())
                    if targets:
                        break
                except Exception:
                    await asyncio.sleep(0.1)
            assert targets, "CDP targets not available"
            ws_url = targets[0]["webSocketDebuggerUrl"]

            log_errors: list[str] = []
            async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
                msg_id = 0

                async def cdp(method, params=None):
                    nonlocal msg_id
                    msg_id += 1
                    cur = msg_id
                    await ws.send(json.dumps({"id": cur, "method": method, "params": params or {}}))
                    while True:
                        raw = json.loads(await ws.recv())
                        if raw.get("method") == "Runtime.exceptionThrown":
                            log_errors.append(str(raw.get("params")))
                        elif raw.get("method") == "Log.entryAdded":
                            entry = raw.get("params", {}).get("entry", {})
                            if entry.get("level") == "error":
                                entry_url = str(entry.get("url", ""))
                                if not entry_url.endswith("/favicon.ico"):
                                    log_errors.append(f"{entry.get('text', '')} ({entry_url})")
                        if raw.get("id") == cur:
                            return raw.get("result", {})

                async def eval_js(expr):
                    res = await cdp("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
                    assert "exceptionDetails" not in res, res.get("exceptionDetails")
                    return res.get("result", {}).get("value")

                await cdp("Page.enable")
                await cdp("Runtime.enable")
                await cdp("Log.enable")
                await cdp("Emulation.setDeviceMetricsOverride", {"width": 1360, "height": 920, "deviceScaleFactor": 1, "mobile": False})
                await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#dashboard"})

                # Wait for WebSocket streamConnected === true
                connected = False
                for _ in range(80):
                    state = await eval_js("({connected: typeof streamConnected !== 'undefined' && streamConnected, hasState: typeof lastStateData !== 'undefined' && !!lastStateData})")
                    if state and state["connected"] and state["hasState"]:
                        connected = True
                        break
                    await asyncio.sleep(0.05)
                assert connected, "WebSocket /api/events did not connect in time"

                # 1. Initial checks: no range selector, honest CU labels, zeros
                initial = await eval_js("""(() => {
                    const panel = document.querySelector('.metrics-panel');
                    const headerText = panel.querySelector('.panel-header')?.textContent || '';
                    return {
                        rangeButtons: document.querySelectorAll('[data-metrics-window]').length,
                        hasSegGroup: !!panel.querySelector('.seg-group'),
                        headerText,
                        panelText: panel.innerText,
                        requests: document.getElementById('stat-requests').textContent,
                        tokens: document.getElementById('stat-tokens').textContent,
                        speed: document.getElementById('stat-speed').textContent,
                        callout: document.getElementById('metrics-callout').textContent,
                        livePill: document.getElementById('metrics-live-pill').textContent,
                        metricsLine: document.getElementById('metrics-line').getAttribute('d'),
                        sparkLine: document.getElementById('speed-sparkline-line').getAttribute('d'),
                    };
                })()""")
                assert initial["rangeButtons"] == 0
                assert initial["hasSegGroup"] is False
                assert "Live" in initial["livePill"]
                for removed in ("1m", "5m", "1h"):
                    assert removed not in initial["headerText"]
                assert "EST. COMPUTE UNITS" in initial["panelText"].upper()
                assert "Rough est." in initial["panelText"]
                assert "Colab does not report exact units" in initial["panelText"]
                assert initial["requests"] == "0"
                assert initial["tokens"] == "0"
                assert initial["speed"] == "0.0"

                # 2. Fire a real non-streaming request (NO page reload, NO refreshState call)
                def post_non_stream():
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps({"model": "unsloth/Qwen3.5-9B-GGUF", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        assert resp.status == 200

                await asyncio.to_thread(post_non_stream)

                updated = None
                for _ in range(40):
                    snap = await eval_js("""({
                        requests: document.getElementById('stat-requests').textContent,
                        tokens: document.getElementById('stat-tokens').textContent,
                        speed: document.getElementById('stat-speed').textContent,
                        callout: document.getElementById('metrics-callout').textContent,
                        promptFoot: document.getElementById('stat-prompt-cache').textContent,
                        metricsLine: document.getElementById('metrics-line').getAttribute('d'),
                        sparkLine: document.getElementById('speed-sparkline-line').getAttribute('d'),
                    })""")
                    if snap["requests"] == "1" and snap["tokens"] == "150" and snap["speed"] == "24.5":
                        updated = snap
                        break
                    await asyncio.sleep(0.05)

                assert updated is not None, f"Live metrics did not update via WebSocket push: {snap}"
                assert updated["callout"] == "24.5 tok/s"
                assert "80%" in updated["promptFoot"]
                assert updated["metricsLine"] != initial["metricsLine"]
                assert updated["sparkLine"] != initial["sparkLine"]

                # 3. Fire a streaming request and verify live update to 2 requests / 240 tokens without reload
                def post_stream():
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps({"model": "unsloth/Qwen3.5-9B-GGUF", "stream": True, "messages": [{"role": "user", "content": "stream"}]}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        assert resp.status == 200
                        _ = resp.read()

                await asyncio.to_thread(post_stream)

                after_stream = None
                for _ in range(40):
                    snap = await eval_js("""({
                        requests: document.getElementById('stat-requests').textContent,
                        tokens: document.getElementById('stat-tokens').textContent,
                        speed: document.getElementById('stat-speed').textContent,
                        callout: document.getElementById('metrics-callout').textContent,
                    })""")
                    if snap["requests"] == "2" and snap["tokens"] == "240" and snap["speed"] == "29.2":
                        after_stream = snap
                        break
                    await asyncio.sleep(0.05)

                assert after_stream is not None, f"Streaming live metrics did not push: {snap}"
                assert after_stream["callout"] == "29.2 tok/s"

                # 4. Layout & button label checks in EN/AR dark/light
                for lang, theme in (("en", "dark"), ("en", "light"), ("ar", "dark"), ("ar", "light")):
                    check = await eval_js(f"""(() => {{
                        applyLanguage({json.dumps(lang)});
                        applyTheme({json.dumps(theme)});
                        const emptyBtns = Array.from(document.querySelectorAll('button'))
                            .filter(b => b.offsetParent !== null && !b.innerText.trim())
                            .map(b => b.id || b.className);
                        const panel = document.querySelector('.metrics-panel');
                        const rangeBtns = document.querySelectorAll('[data-metrics-window]').length;
                        return {{
                            overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                            emptyBtns,
                            rangeBtns,
                            costVisible: !!(document.getElementById('detail-cost-estimate')?.textContent || '').includes('CU'),
                        }};
                    }})()""")
                    assert check["overflowX"] is False, (lang, theme, check)
                    assert check["emptyBtns"] == [], (lang, theme, check)
                    assert check["rangeBtns"] == 0, (lang, theme, check)
                    assert check["costVisible"] is True, (lang, theme, check)

                assert log_errors == [], f"Unexpected browser errors: {log_errors}"

        asyncio.run(run_browser())
    finally:
        if chrome is not None:
            chrome.terminate()
            chrome.wait(timeout=5)
        server.should_exit = True
        thread.join(timeout=5)
        main_module.app.state.store = orig_store
        main_module.app.state.events = orig_events
        main_module.app.state.require_ui_auth = orig_auth
        main_module.app.state.admin_token = orig_token
