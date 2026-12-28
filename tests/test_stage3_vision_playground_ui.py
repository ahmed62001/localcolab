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


def _make_state(status: str = "running", *, vision: bool = True, progress: int = 100):
    ts = datetime.now(timezone.utc)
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
            "session_name": "localcolab-vis3" if running else None,
            "gpu": "T4" if running else None,
            "gpu_name": "Tesla T4" if running else None,
            "repo_id": ("unsloth/Qwen3.5-9B-GGUF" if vision else "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF") if status != "idle" else None,
            "filename": ("Qwen3.5-9B-Q4_K_M.gguf" if vision else "qwen2.5-coder-7b-instruct-q4_k_m.gguf") if status != "idle" else None,
            "vision": vision if status != "idle" else False,
            "mmproj_filename": "mmproj-F16.gguf" if (status != "idle" and vision) else None,
            "mmproj_size_bytes": 918166080 if (status != "idle" and vision) else None,
            "started_at": (ts - timedelta(minutes=5)).isoformat() if running else None,
            "last_activity": ts.isoformat() if running else None,
            "progress": 100 if running else progress,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100}
            if running
            else {"provision": progress, "build": 0, "model": 0, "tunnel": 0},
            "message": "Model server is ready." if running else "Ready",
            "idle_warning": False,
            "vram_total_gb": 15.0 if running else None,
            "vram_free_gb": 5.2 if running else None,
            "context": 65536 if running else None,
            "parallel": 1 if running else None,
            "per_slot_context": 65536 if running else None,
            "generation_speed": 18.2 if running else 0.0,
            "request_count": 2 if running else 0,
            "token_count": 320 if running else 0,
        },
        "settings": {
            "upload_build_to_drive": False, "theme": "dark", "language": "en",
            "gpu_selection": "AUTO", "context_size": "AUTO", "parallel_requests": "AUTO",
            "usage_preset": "agent", "prompt_caching": True,
            "idle_auto_stop_enabled": True, "idle_auto_stop_minutes": 30,
        },
        "connection": {
            "base_url": "http://127.0.0.1:8765/v1",
            "model_id": "Qwen3.5-9B-GGUF" if running else None,
            "api_key": None, "api_key_configured": True,
            "tunnel_status": "connected" if running else ("reconnecting" if status == "reconnecting" else "disconnected"),
        },
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [], "cli_available": True, "ui_auth_required": False,
    }


def _start_server(state_box: dict, chat_log: list[dict]):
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
                body, ctype = b'{"requested_tier":"AUTO","effective_tier":"T4","vram_gb":15.0,"verified_date":"2026-12-22","items":[],"catalog":[]}', "application/json"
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
            self.wfile.write(body)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
            if path == "/api/playground/chat":
                chat_log.append(raw)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for obj in (
                    {"choices": [{"delta": {"content": "That is a bright lime-and-slate test graphic."}}]},
                    {"choices": [], "usage": {"prompt_tokens": 90, "completion_tokens": 12, "total_tokens": 102}, "timings": {"predicted_n": 12, "predicted_per_second": 19.5}},
                ):
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.01)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "22")
            self.end_headers()
            self.wfile.write(b'{"ok":true,"count":0}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_stage3_playground_image_attach_flow_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    state_box = {"value": _make_state("idle", vision=False)}
    chat_log: list[dict] = []
    server = _start_server(state_box, chat_log)
    port = server.server_address[1]

    cdp_sock = socket.socket()
    cdp_sock.bind(("127.0.0.1", 0))
    cdp_port = cdp_sock.getsockname()[1]
    cdp_sock.close()

    chrome = subprocess.Popen(
        [chromium, "--headless=new", "--no-sandbox", "--disable-gpu", "--window-size=1280,1000", f"--remote-debugging-port={cdp_port}", "about:blank"],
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
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#playground"})
            await asyncio.sleep(0.8)

            # 1. Disabled states with visible reasons (no session, starting, reconnecting, stopped, text-only running)
            for status, vis, expected_substr in (
                ("idle", False, "vision model"),
                ("downloading_model", True, "ready"),
                ("reconnecting", True, "reconnecting"),
                ("error", False, "stopped"),
                ("running", False, "Text-only"),
            ):
                state_box["value"] = _make_state(status, vision=vis, progress=45)
                res = await eval_js("""(async () => {
                    await refreshState();
                    return {
                        disabled: document.getElementById('playground-attach-btn').disabled,
                        reasonHidden: document.getElementById('playground-attach-reason').hidden,
                        reasonText: document.getElementById('playground-attach-reason').textContent.trim(),
                    };
                })()""")
                assert res["disabled"] is True, f"attach should be disabled for {status}/vision={vis}"
                assert res["reasonHidden"] is False
                assert expected_substr.lower() in res["reasonText"].lower(), f"Expected {expected_substr!r} in {res['reasonText']!r}"

            # 2. Running vision model enables attach button and hides disabled reason
            state_box["value"] = _make_state("running", vision=True)
            vis_res = await eval_js("""(async () => {
                await refreshState();
                return {
                    disabled: document.getElementById('playground-attach-btn').disabled,
                    reasonHidden: document.getElementById('playground-attach-reason').hidden,
                };
            })()""")
            assert vis_res == {"disabled": False, "reasonHidden": True}

            # 3. Unsupported file type shows inline error
            bad_res = await eval_js("""(async () => {
                const bad = new File(['hello'], 'notes.txt', {type: 'text/plain'});
                await handlePlaygroundImageFiles([bad]);
                return {
                    errHidden: document.getElementById('playground-attach-error').hidden,
                    errText: document.getElementById('playground-attach-error').textContent.trim(),
                    count: playgroundPendingImages.length,
                };
            })()""")
            assert bad_res["errHidden"] is False
            assert "unsupported" in bad_res["errText"].lower()
            assert bad_res["count"] == 0

            # 4. Attach small image -> thumbnail preview -> remove before send
            rem_res = await eval_js("""(async () => {
                const c = document.createElement('canvas');
                c.width = 200; c.height = 120;
                const ctx = c.getContext('2d');
                ctx.fillStyle = '#a6f04a'; ctx.fillRect(0, 0, 200, 120);
                const blob = await new Promise(r => c.toBlob(r, 'image/png'));
                const file = new File([blob], 'sample-small.png', {type: 'image/png'});
                await handlePlaygroundImageFiles([file]);
                const shown = !document.getElementById('playground-attachments-preview').hidden;
                const thumbSrc = document.querySelector('.pg-attach-thumb')?.src || '';
                const sendEnabledWithImg = !document.getElementById('playground-send').disabled;
                document.querySelector('.pg-attach-remove').click();
                return {
                    shown,
                    hasDataUri: thumbSrc.startsWith('data:image/png;base64,'),
                    sendEnabledWithImg,
                    hiddenAfterRemove: document.getElementById('playground-attachments-preview').hidden,
                    countAfterRemove: playgroundPendingImages.length,
                };
            })()""")
            assert rem_res == {
                "shown": True,
                "hasDataUri": True,
                "sendEnabledWithImg": True,
                "hiddenAfterRemove": True,
                "countAfterRemove": 0,
            }

            # 5. Attach oversized image (2200x1400) -> downscaled client-side -> send with text -> shown in conversation
            send_res = await eval_js("""(async () => {
                const c = document.createElement('canvas');
                c.width = 2200; c.height = 1400;
                const ctx = c.getContext('2d');
                ctx.fillStyle = '#111827'; ctx.fillRect(0, 0, 2200, 1400);
                ctx.fillStyle = '#a6f04a'; ctx.fillRect(200, 200, 800, 600);
                const blob = await new Promise(r => c.toBlob(r, 'image/png'));
                const bigFile = new File([blob], 'oversized-diagram.png', {type: 'image/png'});
                await handlePlaygroundImageFiles([bigFile]);
                const pending = playgroundPendingImages[0];
                const previewResizedTag = !!document.querySelector('.pg-attach-resized-tag');
                const input = document.getElementById('playground-input');
                input.value = 'Describe this image please';
                input.dispatchEvent(new Event('input'));
                document.getElementById('playground-send').click();
                for (let i = 0; i < 60; i++) {
                    if (!playgroundStreaming) break;
                    await new Promise(r => setTimeout(r, 40));
                }
                const convImg = document.querySelector('.pg-user-image');
                return {
                    downscaled: pending.downscaled,
                    outW: pending.width,
                    outH: pending.height,
                    origW: pending.origWidth,
                    previewResizedTag,
                    previewHiddenAfterSend: document.getElementById('playground-attachments-preview').hidden,
                    hasConvImg: !!convImg && convImg.src.startsWith('data:image/'),
                    localStorageLen: Object.keys(localStorage).length,
                    sessionStorageLen: Object.keys(sessionStorage).length,
                };
            })()""")
            assert send_res["downscaled"] is True
            assert send_res["origW"] == 2200
            assert max(send_res["outW"], send_res["outH"]) <= 1280
            assert send_res["previewResizedTag"] is True
            assert send_res["previewHiddenAfterSend"] is True
            assert send_res["hasConvImg"] is True
            assert send_res["localStorageLen"] == 0
            assert send_res["sessionStorageLen"] == 0

            assert len(chat_log) == 1
            sent_content = chat_log[0]["messages"][0]["content"]
            assert isinstance(sent_content, list)
            assert sent_content[0] == {"type": "text", "text": "Describe this image please"}
            assert sent_content[1]["type"] == "image_url"
            assert sent_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

            # 6. EN/AR dark/light + zero icon-only buttons + 800px overflow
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
                        buttonsWithoutLabel,
                        overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                    }};
                }})()""")
                assert chk["dir"] == ("rtl" if lang == "ar" else "ltr")
                assert chk["buttonsWithoutLabel"] == []
                assert chk["overflowX"] is False

            await cdp("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await asyncio.sleep(0.15)
            ov = await eval_js("applyLanguage('en'); applyTheme('dark'); document.documentElement.scrollWidth > window.innerWidth + 1;")
            assert ov is False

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
