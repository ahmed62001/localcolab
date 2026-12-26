from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import threading
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import websockets

from app.core.local_access import _CSP

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage3_session_and_connection_views_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    now = datetime.now(timezone.utc)
    idle_state = {
        "auth": {"authenticated": False, "status": "signed_out", "email": None, "storage_writable": True, "storage_error": None},
        "session": {
            "status": "idle", "session_name": None, "gpu": None, "gpu_name": None,
            "repo_id": None, "filename": None, "started_at": None, "progress": 0,
            "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
            "message": "Ready", "idle_warning": False, "vram_total_gb": None, "vram_free_gb": None,
            "context": None, "parallel": None, "generation_speed": 0.0,
            "request_count": 0, "token_count": 0, "last_prefill_ms": 0.0,
            "total_prompt_tokens": 0, "total_cached_tokens": 0, "last_cache_reported": False,
        },
        "settings": {
            "upload_build_to_drive": False, "theme": "dark", "language": "en",
            "gpu_selection": "AUTO", "context_size": "AUTO", "parallel_requests": "AUTO",
            "usage_preset": "agent", "prompt_caching": True,
            "idle_auto_stop_enabled": False, "idle_auto_stop_minutes": 30,
        },
        "connection": {
            "base_url": "http://127.0.0.1:8765/v1", "model_id": None,
            "api_key": None, "api_key_configured": True, "tunnel_status": "disconnected",
        },
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [], "cli_available": True, "ui_auth_required": False,
    }

    running_state = {
        **idle_state,
        "auth": {"authenticated": True, "status": "authenticated", "email": "dev@example.com", "storage_writable": True, "storage_error": None},
        "session": {
            "status": "running", "session_name": "localcolab-314ed427",
            "gpu": "T4", "gpu_name": "Tesla T4",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF", "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "started_at": (now - timedelta(minutes=42, seconds=17)).isoformat(),
            "last_activity": now.isoformat(), "progress": 100,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
            "message": "Model is ready.", "idle_warning": False,
            "vram_total_gb": 15.0, "vram_free_gb": 5.4,
            "context": 131072, "parallel": 2, "per_slot_context": 65536,
            "generation_speed": 14.8, "request_count": 128, "token_count": 12847,
            "last_prefill_ms": 42.3, "last_prompt_tokens": 4000, "last_cached_tokens": 3480,
            "total_prompt_tokens": 20000, "total_cached_tokens": 17400, "last_cache_reported": True,
        },
        "connection": {
            "base_url": "http://127.0.0.1:8765/v1", "model_id": "Qwen3.5-9B-GGUF",
            "api_key": None, "api_key_configured": True, "tunnel_status": "connected",
        },
    }

    state_box = {"value": idle_state}
    patch_log: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path == "/":
                body, ctype = (_REPO_ROOT / "frontend" / "index.html").read_bytes(), "text/html; charset=utf-8"
            elif path == "/assets/app.js":
                body, ctype = (_REPO_ROOT / "frontend" / "app.js").read_bytes(), "application/javascript; charset=utf-8"
            elif path == "/assets/styles.css":
                body, ctype = (_REPO_ROOT / "frontend" / "styles.css").read_bytes(), "text/css; charset=utf-8"
            elif path == "/api/state":
                body, ctype = json.dumps(state_box["value"]).encode("utf-8"), "application/json"
            elif path == "/api/recommendations":
                body, ctype = json.dumps({"requested_tier": "AUTO", "effective_tier": "T4", "vram_gb": 15.0, "verified_date": "2026-12-22", "items": [], "catalog": []}).encode("utf-8"), "application/json"
            elif path == "/api/notifications":
                body, ctype = b'{"items":[],"unread_count":0}', "application/json"
            elif path == "/api/history":
                body, ctype = b'{"items":[]}', "application/json"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Security-Policy", _CSP)
            self.end_headers()
            self.wfile.write(body)

        def do_PATCH(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
            patch_log.append(raw)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"settings": raw}).encode("utf-8"))

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/key/reveal":
                body = b'{"api_key":"lc-test-secret-key-4f2a"}'
            else:
                body = b'{"ok":true,"unread_count":0}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    cdp_sock = socket.socket()
    cdp_sock.bind(("127.0.0.1", 0))
    cdp_port = cdp_sock.getsockname()[1]
    cdp_sock.close()

    chrome = subprocess.Popen(
        [
            chromium, "--headless=new", "--no-sandbox", "--disable-gpu",
            "--window-size=1280,900", f"--remote-debugging-port={cdp_port}", "about:blank",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    async def run_checks():
        targets = None
        for _ in range(30):
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list").read())
                if targets:
                    break
            except Exception:
                await asyncio.sleep(0.1)
        assert targets, "Chromium CDP target did not start"
        ws_url = targets[0]["webSocketDebuggerUrl"]

        console_errors: list[str] = []
        js_exceptions: list[str] = []
        log_errors: list[str] = []

        async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
            msg_id = 0

            async def cdp(method: str, params: dict | None = None):
                nonlocal msg_id
                msg_id += 1
                cur = msg_id
                await ws.send(json.dumps({"id": cur, "method": method, "params": params or {}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == cur:
                        return msg.get("result", {})
                    m = msg.get("method")
                    p = msg.get("params", {})
                    if m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                        console_errors.append(json.dumps(p))
                    elif m == "Runtime.exceptionThrown":
                        js_exceptions.append(json.dumps(p))
                    elif m == "Log.entryAdded" and p.get("entry", {}).get("level") == "error":
                        log_errors.append(json.dumps(p))

            async def eval_js(expr: str):
                res = await cdp("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
                assert "exceptionDetails" not in res, res.get("exceptionDetails")
                return res.get("result", {}).get("value")

            await cdp("Page.enable")
            await cdp("Runtime.enable")
            await cdp("Log.enable")
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#session"})
            await asyncio.sleep(0.7)

            # 1. Idle honest state on Session & Connection
            idle_sess = await eval_js("""(() => ({
                heroTitle: document.getElementById('session-hero-title').textContent,
                sessionId: document.getElementById('session-id-value').textContent,
                copyIdDisabled: document.getElementById('copy-session-id').disabled,
                stopDisabled: document.getElementById('stop-session').disabled,
                restartDisabled: document.getElementById('quick-restart').disabled,
                elapsed: document.getElementById('session-elapsed').textContent,
                cost: document.getElementById('session-cost-estimate').textContent,
                idleDurDisabled: document.querySelector('[data-idle-minutes="30"]').disabled,
                stepCount: document.querySelectorAll('[data-sess-step]').length,
            }))()""")
            assert idle_sess["heroTitle"] == "No active session"
            assert idle_sess["sessionId"] == "—"
            assert idle_sess["copyIdDisabled"] is True
            assert idle_sess["stopDisabled"] is True
            assert idle_sess["restartDisabled"] is True
            assert idle_sess["elapsed"] == "—"
            assert idle_sess["cost"] == "—"
            assert idle_sess["idleDurDisabled"] is True
            assert idle_sess["stepCount"] == 7

            idle_conn = await eval_js("""(() => {
                showTab('connection', false);
                return {
                    latency: document.getElementById('conn-latency').textContent,
                    requests: document.getElementById('conn-requests').textContent,
                    cacheRate: document.getElementById('conn-cache-rate').textContent,
                    copyModelDisabled: document.getElementById('copy-model-id').disabled,
                };
            })()""")
            assert idle_conn["latency"] == "—"
            assert idle_conn["requests"] == "0"
            assert idle_conn["cacheRate"] == "—"
            assert idle_conn["copyModelDisabled"] is True

            # 2. Running state on Session (logs mirror + idle auto-stop PATCH)
            state_box["value"] = running_state
            live_sess = await eval_js("""(async () => {
                showTab('session', false);
                await refreshState();
                appendLog('Private SSH tunnel restored. Model is ready.', 'success');
                document.getElementById('session-idle-enabled').click();
                document.querySelector('[data-idle-minutes="15"]').click();
                await new Promise(r => setTimeout(r, 100));
                return {
                    heroTitle: document.getElementById('session-hero-title').textContent,
                    sessionId: document.getElementById('session-id-value').textContent,
                    copyIdDisabled: document.getElementById('copy-session-id').disabled,
                    stopDisabled: document.getElementById('stop-session').disabled,
                    restartDisabled: document.getElementById('quick-restart').disabled,
                    elapsed: document.getElementById('session-elapsed').textContent,
                    cost: document.getElementById('session-cost-estimate').textContent,
                    rtGpu: document.getElementById('detail-gpu').textContent,
                    rtVram: document.getElementById('session-rt-vram').textContent,
                    rtQuant: document.getElementById('session-rt-quant').textContent,
                    rtCtx: document.getElementById('session-rt-ctx').textContent,
                    rtTunnel: document.getElementById('session-rt-tunnel').textContent,
                    idleState: document.getElementById('session-idle-state').textContent,
                    dur15Active: document.querySelector('[data-idle-minutes="15"]').classList.contains('active'),
                    sessLogCount: document.getElementById('session-log-count').textContent,
                    sessLogText: document.getElementById('session-log-list').innerText,
                };
            })()""")
            assert live_sess["heroTitle"] == "Model server is ready"
            assert live_sess["sessionId"] == "#localcolab-314ed427"
            assert live_sess["copyIdDisabled"] is False
            assert live_sess["stopDisabled"] is False
            assert live_sess["restartDisabled"] is False
            assert ":" in live_sess["elapsed"]
            assert "CU" in live_sess["cost"]
            assert live_sess["rtGpu"] == "Tesla T4"
            assert live_sess["rtVram"] == "15 GB"
            assert live_sess["rtQuant"] == "Q4_K_M"
            assert live_sess["rtCtx"] == "131,072"
            assert live_sess["rtTunnel"] == "Connected"
            assert live_sess["idleState"] == "On"
            assert live_sess["dur15Active"] is True
            assert "1" in live_sess["sessLogCount"]
            assert "Private SSH tunnel restored" in live_sess["sessLogText"]
            assert any(p.get("idle_auto_stop_enabled") is True and p.get("idle_auto_stop_minutes") == 15 for p in patch_log)

            # 3. Connection view: reveal key, tool snippets switch, tunnel strip real data
            live_conn = await eval_js("""(async () => {
                showTab('connection', false);
                const maskedKey = document.getElementById('api-key').textContent;
                document.getElementById('reveal-key').click();
                await new Promise(r => setTimeout(r, 150));
                const revealedKey = document.getElementById('api-key').textContent;
                const kiloSnippet = document.getElementById('tool-snippet-code').textContent;
                document.querySelector('.tool-card[data-tool="continue"]').click();
                const continueFile = document.getElementById('tool-snippet-file').textContent;
                const continueSnippet = document.getElementById('tool-snippet-code').textContent;
                document.querySelector('.tool-card[data-tool="openwebui"]').click();
                const owFile = document.getElementById('tool-snippet-file').textContent;
                const owSnippet = document.getElementById('tool-snippet-code').textContent;
                return {
                    maskedKey,
                    revealedKey,
                    kiloSnippet,
                    continueFile,
                    continueSnippet,
                    owFile,
                    owSnippet,
                    modelId: document.getElementById('model-id').textContent,
                    latency: document.getElementById('conn-latency').textContent,
                    requests: document.getElementById('conn-requests').textContent,
                    cacheRate: document.getElementById('conn-cache-rate').textContent,
                    tunnelTitle: document.getElementById('tunnel-status').textContent,
                };
            })()""")
            assert "•" in live_conn["maskedKey"]
            assert live_conn["revealedKey"] == "lc-test-secret-key-4f2a"
            assert "Qwen3.5-9B-GGUF" in live_conn["kiloSnippet"]
            assert "lc-test-secret-key-4f2a" in live_conn["kiloSnippet"]
            assert live_conn["continueFile"] == "config.yaml"
            assert "apiBase: http://127.0.0.1:8765/v1" in live_conn["continueSnippet"]
            assert live_conn["owFile"] == "open-webui-env.txt"
            assert "OPENAI_API_BASE_URL=http://127.0.0.1:8765/v1" in live_conn["owSnippet"]
            assert live_conn["modelId"] == "Qwen3.5-9B-GGUF"
            assert live_conn["latency"] == "42 ms"
            assert live_conn["requests"] == "128"
            assert live_conn["cacheRate"] == "87%"
            assert "connected" in live_conn["tunnelTitle"].lower()

            # 4. EN light, AR dark (RTL), AR light (RTL) on both Session and Connection
            for view in ("session", "connection"):
                for lang, theme in (("en", "light"), ("ar", "dark"), ("ar", "light")):
                    res = await eval_js(f"""(() => {{
                        showTab({json.dumps(view)}, false);
                        applyLanguage({json.dumps(lang)});
                        applyTheme({json.dumps(theme)});
                        const sidebarRect = document.querySelector('.sidebar').getBoundingClientRect();
                        const brandRect = document.querySelector('.brand').getBoundingClientRect();
                        const topbarRect = document.querySelector('.topbar').getBoundingClientRect();
                        const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                        const buttonsWithoutLabel = Array.from(document.querySelectorAll('button'))
                            .filter(b => {{
                                const r = b.getBoundingClientRect();
                                return r.width > 0 && r.height > 0 && b.innerText.trim().length === 0;
                            }})
                            .map(b => b.id || b.className);
                        return {{
                            dir: document.documentElement.dir,
                            theme: document.documentElement.dataset.theme,
                            heroTitle: document.getElementById('session-hero-title').textContent,
                            rtTunnel: document.getElementById('session-rt-tunnel').textContent,
                            connAuth: document.getElementById('connection-auth').textContent,
                            connTunnel: document.getElementById('tunnel-status').textContent,
                            brandOverlapsTopbar: overlaps(brandRect, topbarRect),
                            brandInsideSidebar: brandRect.left >= sidebarRect.left - 1 && brandRect.right <= sidebarRect.right + 1,
                            buttonsWithoutLabel,
                            overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                        }};
                    }})()""")
                    assert res["dir"] == ("rtl" if lang == "ar" else "ltr")
                    assert res["theme"] == theme
                    if lang == "en":
                        assert res["heroTitle"] == "Model server is ready"
                        assert res["rtTunnel"] == "Connected"
                        assert res["connAuth"] == "Authenticated"
                        assert "connected" in res["connTunnel"].lower()
                    else:
                        assert res["heroTitle"] == "خادم النموذج جاهز"
                        assert res["rtTunnel"] == "متصل"
                        assert res["connAuth"] == "تم تسجيل الدخول"
                        assert "متصل" in res["connTunnel"]
                    assert res["brandOverlapsTopbar"] is False
                    assert res["brandInsideSidebar"] is True
                    assert res["buttonsWithoutLabel"] == []
                    assert res["overflowX"] is False

            # 5. Responsive 800x900
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await asyncio.sleep(0.2)
            for view in ("session", "connection"):
                ov = await eval_js(f"""(() => {{
                    applyLanguage('en'); applyTheme('dark'); showTab({json.dumps(view)}, false);
                    return document.documentElement.scrollWidth > window.innerWidth + 1;
                }})()""")
                assert ov is False, f"horizontal overflow at 800px on {view}"

            assert console_errors == [], f"Console errors: {console_errors}"
            assert js_exceptions == [], f"JS exceptions: {js_exceptions}"
            unexpected_log_errors = [e for e in log_errors if "/api/events" not in e]
            assert unexpected_log_errors == [], f"Browser log/CSP errors: {unexpected_log_errors}"

    try:
        asyncio.run(run_checks())
    finally:
        chrome.terminate()
        chrome.wait(timeout=5)
        server.shutdown()
