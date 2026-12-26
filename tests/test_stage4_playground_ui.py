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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import websockets

from app.core.local_access import _CSP

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_base_state(status: str = "idle", *, progress: int = 0, message: str = "Ready", now: datetime | None = None):
    ts = now or datetime.now(timezone.utc)
    running = status == "running"
    return {
        "auth": {
            "authenticated": running,
            "status": "authenticated" if running else "signed_out",
            "email": "dev@example.com" if running else None,
            "storage_writable": True,
            "storage_error": None,
        },
        "session": {
            "status": status,
            "session_name": "localcolab-314ed427" if running else None,
            "gpu": "T4" if running else None,
            "gpu_name": "Tesla T4" if running else None,
            "repo_id": "unsloth/Qwen3.5-9B-GGUF" if status != "idle" else None,
            "filename": "Qwen3.5-9B-Q4_K_M.gguf" if status != "idle" else None,
            "started_at": (ts - timedelta(minutes=12)).isoformat() if running else None,
            "last_activity": ts.isoformat() if running else None,
            "progress": 100 if running else progress,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100}
            if running
            else {"provision": progress, "build": 0, "model": 0, "tunnel": 0},
            "message": message,
            "idle_warning": False,
            "vram_total_gb": 15.0 if running else None,
            "vram_free_gb": 5.4 if running else None,
            "context": 131072 if running else None,
            "parallel": 2 if running else None,
            "per_slot_context": 65536 if running else None,
            "generation_speed": 14.8 if running else 0.0,
            "request_count": 4 if running else 0,
            "token_count": 820 if running else 0,
        },
        "settings": {
            "upload_build_to_drive": False,
            "theme": "dark",
            "language": "en",
            "gpu_selection": "AUTO",
            "context_size": "AUTO",
            "parallel_requests": "AUTO",
            "usage_preset": "agent",
            "prompt_caching": True,
            "idle_auto_stop_enabled": False,
            "idle_auto_stop_minutes": 30,
        },
        "connection": {
            "base_url": "http://127.0.0.1:8765/v1",
            "model_id": "Qwen3.5-9B-GGUF" if running else None,
            "api_key": None,
            "api_key_configured": True,
            "tunnel_status": "connected" if running else ("reconnecting" if status == "reconnecting" else "disconnected"),
        },
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [],
        "cli_available": True,
        "ui_auth_required": False,
    }


def _start_mock_server(state_box: dict, chat_mode_box: dict, chat_log: list[dict], notif_log: list[dict]):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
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
                body, ctype = json.dumps({
                    "requested_tier": "AUTO", "effective_tier": "T4", "vram_gb": 15.0,
                    "verified_date": "2026-12-22", "items": [], "catalog": [],
                }).encode("utf-8"), "application/json"
            elif path == "/api/notifications":
                body, ctype = b'{"items":[],"unread_count":0}', "application/json"
            elif path == "/api/history":
                body, ctype = b'{"items":[]}', "application/json"
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", _CSP)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_PATCH(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
            body = json.dumps({"settings": raw}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
            if path == "/api/notifications":
                notif_log.append(raw)
                body = b'{"notification":{"id":"n1"},"unread_count":1}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/playground/chat":
                chat_log.append({"headers": dict(self.headers), "body": raw})
                mode = chat_mode_box["mode"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_sse(obj):
                    payload = f"data: {json.dumps(obj)}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()

                if mode == "python_csv":
                    chunks = [
                        "Here's a clean, reusable function using Python's built-in `csv` module. It returns a list of dictionaries, one per row:\n\n",
                        "```python\nimport csv\n\ndef read_csv(filepath, delimiter=','):\n",
                        '    """Read a CSV file and return a list of dictionaries."""\n',
                        "    rows = []\n",
                        "    with open(filepath, newline='', encoding='utf-8') as f:\n",
                        "        reader = csv.DictReader(f, delimiter=delimiter)\n",
                        "        for row in reader:\n",
                        "            rows.append(row)\n",
                        "    return rows\n\n",
                        "# Example usage\ndata = read_csv('data.csv')\nprint(f'Loaded {len(data)} rows')\n```",
                    ]
                    for ch in chunks:
                        send_sse({"choices": [{"delta": {"content": ch}}]})
                        time.sleep(0.02)
                    send_sse({
                        "choices": [],
                        "usage": {"prompt_tokens": 18, "completion_tokens": 212, "total_tokens": 230},
                        "timings": {"predicted_n": 212, "predicted_per_second": 14.8, "prompt_ms": 38.0},
                    })
                elif mode == "xss":
                    xss_text = (
                        "Safe check: <script>window.__xss=1</script> "
                        "<img src=x onerror=\"window.__xss=2\"> "
                        "<svg onload=\"window.__xss=3\"></svg> "
                        "<div style=\"color:red\">styled</div> "
                        "[bad1](javascript:window.__xss=4) "
                        "[bad2](data:text/html,<script>window.__xss=5</script>) "
                        "[good](https://example.com/docs)\n\n"
                        "```python\" onmouseover=\"window.__xss=6\nprint('<img src=x onerror=alert(1)>')\n```"
                    )
                    send_sse({"choices": [{"delta": {"content": xss_text}}]})
                    send_sse({"choices": [], "usage": {"completion_tokens": 42, "total_tokens": 50}})
                elif mode == "slow":
                    try:
                        for i in range(40):
                            send_sse({"choices": [{"delta": {"content": f"tok{i} "}}]})
                            time.sleep(0.08)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        chat_mode_box["aborted"] = True
                        return
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_stage4_playground_ui_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    state_box = {"value": _make_base_state("idle")}
    chat_mode_box = {"mode": "python_csv", "aborted": False}
    chat_log: list[dict] = []
    notif_log: list[dict] = []
    server = _start_mock_server(state_box, chat_mode_box, chat_log, notif_log)
    port = server.server_address[1]

    cdp_sock = socket.socket()
    cdp_sock.bind(("127.0.0.1", 0))
    cdp_port = cdp_sock.getsockname()[1]
    cdp_sock.close()

    chrome = subprocess.Popen(
        [
            chromium,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--window-size=1280,1100",
            f"--remote-debugging-port={cdp_port}",
            "about:blank",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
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
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#playground"})
            await asyncio.sleep(0.8)

            # 1. Explicit non-ready states disable composer with clear reason text
            for status, progress, expected_word in (
                ("idle", 0, "No session"),
                ("downloading_model", 45, "Starting"),
                ("reconnecting", 0, "Reconnecting"),
                ("error", 0, "Stopped"),
            ):
                state_box["value"] = _make_base_state(status, progress=progress, message="Downloading weights" if status == "downloading_model" else "Error")
                res = await eval_js("""(async () => {
                    await refreshState();
                    return {
                        pill: document.getElementById('playground-status-pill').innerText.trim(),
                        inputDisabled: document.getElementById('playground-input').disabled,
                        sendDisabled: document.getElementById('playground-send').disabled,
                        hint: document.getElementById('playground-composer-hint').innerText.trim(),
                        emptyTitle: document.getElementById('playground-empty-title').innerText.trim(),
                    };
                })()""")
                assert expected_word in res["pill"], f"Expected {expected_word} in {res['pill']}"
                assert res["inputDisabled"] is True
                assert res["sendDisabled"] is True
                assert len(res["hint"]) > 10

            # 2. Ready state enables composer, streams markdown + code block + tok/s footer
            state_box["value"] = _make_base_state("running")
            chat_mode_box["mode"] = "python_csv"
            stream_res = await eval_js("""(async () => {
                await refreshState();
                const input = document.getElementById('playground-input');
                const pill = document.getElementById('playground-status-pill').innerText.trim();
                const enabled = !input.disabled;
                input.value = 'Write a Python function to read a CSV file';
                input.dispatchEvent(new Event('input'));
                const sendBtn = document.getElementById('playground-send');
                const sendEnabled = !sendBtn.disabled;
                sendBtn.click();
                // Wait for streaming to finish
                for (let i = 0; i < 60; i++) {
                    if (!playgroundStreaming) break;
                    await new Promise(r => setTimeout(r, 50));
                }
                const codeHeadCopy = document.querySelector('.pg-code-head .pg-copy-btn')?.innerText?.trim();
                const codeText = document.querySelector('.pg-code-pre code')?.textContent || '';
                const botFoot = document.querySelector('.pg-bot-foot')?.innerText?.trim() || '';
                const userBubble = document.querySelector('.pg-user-bubble')?.textContent || '';
                const msgCount = document.querySelectorAll('#playground-messages > div').length;
                const localStorageKeys = Object.keys(localStorage);
                const sessionStorageKeys = Object.keys(sessionStorage);
                return {
                    pill, enabled, sendEnabled, msgCount, userBubble, codeHeadCopy,
                    hasReadCsv: codeText.includes('def read_csv'),
                    botFoot, localStorageKeys, sessionStorageKeys,
                    overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                };
            })()""")

            assert "Ready" in stream_res["pill"]
            assert "Qwen3.5-9B" in stream_res["pill"]
            assert "T4" in stream_res["pill"]
            assert stream_res["enabled"] is True
            assert stream_res["sendEnabled"] is True
            assert stream_res["msgCount"] == 2
            assert "read a CSV file" in stream_res["userBubble"]
            assert stream_res["codeHeadCopy"] == "Copy"
            assert stream_res["hasReadCsv"] is True
            assert "14.8 tok/s" in stream_res["botFoot"]
            assert "212 tokens" in stream_res["botFoot"]
            assert stream_res["overflowX"] is False
            assert stream_res["localStorageKeys"] == []
            assert stream_res["sessionStorageKeys"] == []
            # Verify CSRF header was sent and no /v1 Authorization header leaked
            assert chat_log[-1]["headers"].get("X-LocalColab-Request") == "1"
            assert "Authorization" not in chat_log[-1]["headers"]

            # 3. Verify EN dark, EN light, AR dark (RTL), AR light (RTL) — zero icon-only buttons, LTR code block
            for lang, theme in (("en", "dark"), ("en", "light"), ("ar", "dark"), ("ar", "light")):
                chk = await eval_js(f"""(() => {{
                    applyLanguage({json.dumps(lang)});
                    applyTheme({json.dumps(theme)});
                    const buttonsWithoutLabel = Array.from(document.querySelectorAll('button'))
                        .filter(b => {{
                            const r = b.getBoundingClientRect();
                            return r.width > 0 && r.height > 0 && b.innerText.trim().length === 0;
                        }})
                        .map(b => b.id || b.className);
                    return {{
                        dir: document.documentElement.dir,
                        codeDir: getComputedStyle(document.querySelector('.pg-code-block')).direction,
                        copyLbl: document.querySelector('.pg-code-head .pg-copy-btn')?.innerText?.trim(),
                        newChatLbl: document.getElementById('playground-new-chat')?.innerText?.trim(),
                        sendLbl: document.getElementById('playground-send')?.innerText?.trim(),
                        buttonsWithoutLabel,
                        overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                    }};
                }})()""")
                assert chk["dir"] == ("rtl" if lang == "ar" else "ltr")
                assert chk["codeDir"] == "ltr"
                assert chk["copyLbl"] == ("نسخ" if lang == "ar" else "Copy")
                assert chk["newChatLbl"] == ("محادثة جديدة" if lang == "ar" else "New chat")
                assert chk["sendLbl"] == ("إرسال" if lang == "ar" else "Send")
                assert chk["buttonsWithoutLabel"] == []
                assert chk["overflowX"] is False

            # 4. XSS / untrusted model output escaping check
            chat_mode_box["mode"] = "xss"
            xss_res = await eval_js("""(async () => {
                applyLanguage('en');
                applyTheme('dark');
                window.__xss = 0;
                const input = document.getElementById('playground-input');
                input.value = 'test xss';
                input.dispatchEvent(new Event('input'));
                document.getElementById('playground-send').click();
                for (let i = 0; i < 60; i++) {
                    if (!playgroundStreaming) break;
                    await new Promise(r => setTimeout(r, 50));
                }
                const lastProse = Array.from(document.querySelectorAll('.pg-prose')).pop();
                const badScripts = lastProse.querySelectorAll('script, img, svg[onload]').length;
                const badStyles = lastProse.querySelectorAll('[style]').length;
                const badLinks = Array.from(lastProse.querySelectorAll('a'))
                    .map(a => a.getAttribute('href') || '')
                    .filter(h => !h.startsWith('https://') && !h.startsWith('http://'));
                const goodLink = lastProse.querySelector('a[href="https://example.com/docs"]');
                return {
                    xssFlag: window.__xss,
                    badScripts,
                    badStyles,
                    badLinks,
                    hasGoodLink: !!goodLink && goodLink.getAttribute('rel') === 'noopener noreferrer',
                    escapedTextPresent: lastProse.textContent.includes('<script>'),
                };
            })()""")
            assert xss_res["xssFlag"] == 0
            assert xss_res["badScripts"] == 0
            assert xss_res["badStyles"] == 0
            assert xss_res["badLinks"] == []
            assert xss_res["hasGoodLink"] is True
            assert xss_res["escapedTextPresent"] is True

            # 5. Stop / cancel generation mid-stream
            chat_mode_box["mode"] = "slow"
            chat_mode_box["aborted"] = False
            stop_res = await eval_js("""(async () => {
                const input = document.getElementById('playground-input');
                input.value = 'stream slowly';
                input.dispatchEvent(new Event('input'));
                document.getElementById('playground-send').click();
                await new Promise(r => setTimeout(r, 220));
                const stopBtn = document.getElementById('playground-stop');
                const stopVisible = !stopBtn.hidden;
                stopBtn.click();
                for (let i = 0; i < 40; i++) {
                    if (!playgroundStreaming) break;
                    await new Promise(r => setTimeout(r, 40));
                }
                const lastFoot = Array.from(document.querySelectorAll('.pg-bot-foot')).pop().innerText;
                return { stopVisible, streamingAfter: playgroundStreaming, lastFoot };
            })()""")
            assert stop_res["stopVisible"] is True
            assert stop_res["streamingAfter"] is False
            assert "Stopped" in stop_res["lastFoot"]

            # 6. New chat clears in-memory history; notifications never contain prompt content
            clear_res = await eval_js("""(() => {
                document.getElementById('playground-new-chat').click();
                return {
                    msgCount: playgroundMessages.length,
                    domCount: document.querySelectorAll('#playground-messages > div').length,
                    emptyVisible: !document.getElementById('playground-empty-state').hidden,
                };
            })()""")
            assert clear_res["msgCount"] == 0
            assert clear_res["domCount"] == 0
            assert clear_res["emptyVisible"] is True
            assert notif_log == []

            # 7. Responsive 800x900 check
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await asyncio.sleep(0.2)
            resp = await eval_js("document.documentElement.scrollWidth > window.innerWidth + 1")
            assert resp is False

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
