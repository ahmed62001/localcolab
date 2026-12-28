from __future__ import annotations

import asyncio
import base64
import json
import shutil
import socket
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import websockets

from app.core.local_access import _CSP

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ARTIFACT_DIR = Path("/home/kali/.gemini/antigravity/brain/46442830-2b5f-4070-a085-59911295a44f")


def test_public_api_settings_toggle_and_en_ar_screenshots():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    current_settings = {
        "upload_build_to_drive": False,
        "theme": "dark",
        "language": "en",
        "gpu_selection": "L4",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
        "usage_preset": "agent",
        "prompt_caching": True,
        "idle_auto_stop_enabled": True,
        "idle_auto_stop_minutes": 30,
        "use_colab_public_api": False,
        "gcp_quota_project": "",
    }
    api_calls: list[tuple[str, str, dict | None]] = []

    def make_state():
        return {
            "auth": {
                "authenticated": True,
                "status": "authenticated",
                "email": "owner@example.com",
                "storage_writable": True,
                "storage_error": None,
                "has_colaboratory_scope": False,
            },
            "session": {
                "status": "idle",
                "session_name": None,
                "gpu": None,
                "progress": 0,
                "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
                "message": "Ready",
            },
            "settings": dict(current_settings),
            "connection": {
                "base_url": "http://127.0.0.1:8765/v1",
                "model_id": None,
                "api_key": None,
                "api_key_configured": True,
                "tunnel_status": "disconnected",
            },
            "cache": {"build_cached": False, "build_cache_bytes": 0},
            "builds": [],
            "cli_available": True,
            "cli_version": "0.8.1",
            "cli_supported_range": ">=0.8.0,<1.0.0",
            "ui_auth_required": False,
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", _CSP)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/favicon.ico":
                self._send(204, b"", "text/plain")
                return
            if path == "/":
                self._send(200, (_REPO_ROOT / "frontend" / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/assets/app.js":
                self._send(200, (_REPO_ROOT / "frontend" / "app.js").read_bytes(), "application/javascript; charset=utf-8")
            elif path == "/assets/styles.css":
                self._send(200, (_REPO_ROOT / "frontend" / "styles.css").read_bytes(), "text/css; charset=utf-8")
            elif path == "/api/state":
                self._send(200, json.dumps(make_state()).encode("utf-8"), "application/json")
            elif path == "/api/history":
                self._send(200, b'{"items":[]}', "application/json")
            elif path == "/api/notifications":
                self._send(200, b'{"items":[],"unread_count":0}', "application/json")
            elif path == "/api/builds":
                self._send(200, b'{"builds":[]}', "application/json")
            elif path == "/api/recommendations":
                self._send(200, b'{"items":[]}', "application/json")
            else:
                self._send(404, b"{}", "application/json")

        def do_PATCH(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
            api_calls.append(("PATCH", self.path, raw))
            current_settings.update(raw)
            self._send(200, json.dumps({"settings": dict(current_settings)}).encode("utf-8"), "application/json")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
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
            "--window-size=1280,1000",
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

            async def eval_js(expr: str):
                res = await cdp("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
                assert "exceptionDetails" not in res, res.get("exceptionDetails")
                return res.get("result", {}).get("value")

            async def capture_card(filename: str):
                clip = await eval_js("""(() => {
                    window.scrollTo(0, 0);
                    const el = document.getElementById('settings-account-card');
                    const r = el.getBoundingClientRect();
                    return {x: Math.max(0, r.x - 16), y: Math.max(0, r.y - 16), width: Math.min(1280, r.width + 32), height: Math.min(1000, r.height + 32), scale: 1};
                })()""")
                await asyncio.sleep(0.15)
                shot = await cdp("Page.captureScreenshot", {"format": "png", "clip": clip})
                out_path = _ARTIFACT_DIR / filename
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(base64.b64decode(shot["data"]))

            await cdp("Page.enable")
            await cdp("Runtime.enable")
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#settings"})
            await asyncio.sleep(0.8)

            # Default OFF check
            initial = await eval_js("""(() => ({
                checked: document.getElementById('settings-use-public-api').checked,
                warnHidden: document.getElementById('settings-public-api-scope-warn').hidden,
                guideText: document.getElementById('settings-public-api-guide').textContent,
                overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth,
            }))()""")
            assert initial["checked"] is False
            assert initial["warnHidden"] is True
            assert "colaboratory.googleapis.com" in initial["guideText"]
            assert initial["overflow"] is False

            # Toggle ON & save GCP quota project
            await eval_js("""(() => {
                const cb = document.getElementById('settings-use-public-api');
                cb.checked = true;
                cb.dispatchEvent(new Event('change', {bubbles: true}));
            })()""")
            await asyncio.sleep(0.2)
            await eval_js("""(() => {
                document.getElementById('settings-gcp-quota-project').value = 'my-colab-proj-1';
                document.getElementById('settings-gcp-quota-project-save').click();
            })()""")
            await asyncio.sleep(0.25)

            en_state = await eval_js("""(() => ({
                dir: document.documentElement.dir,
                warnHidden: document.getElementById('settings-public-api-scope-warn').hidden,
                guideActive: document.getElementById('settings-public-api-guide').classList.contains('is-active'),
                title: document.querySelector('[data-i18n="publicApiToggleTitle"]').textContent,
                overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth,
            }))()""")
            assert en_state["dir"] == "ltr"
            assert en_state["warnHidden"] is False
            assert en_state["guideActive"] is True
            assert "Provision via official Colab API" in en_state["title"]
            assert en_state["overflow"] is False
            assert any(p == "/api/settings" and b == {"use_colab_public_api": True} for _, p, b in api_calls)
            assert any(p == "/api/settings" and b == {"gcp_quota_project": "my-colab-proj-1"} for _, p, b in api_calls)

            await capture_card("public_api_settings_en.png")

            # Switch to Arabic RTL and capture screenshot
            await eval_js("""(() => {
                document.querySelector('[data-settings-lang="ar"]').click();
            })()""")
            await asyncio.sleep(0.35)
            ar_state = await eval_js("""(() => ({
                dir: document.documentElement.dir,
                checked: document.getElementById('settings-use-public-api').checked,
                quotaVal: document.getElementById('settings-gcp-quota-project').value,
                warnHidden: document.getElementById('settings-public-api-scope-warn').hidden,
                title: document.querySelector('[data-i18n="publicApiToggleTitle"]').textContent,
                warnTitle: document.querySelector('[data-i18n="publicApiScopeWarnTitle"]').textContent,
                overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth,
            }))()""")
            assert ar_state["dir"] == "rtl"
            assert ar_state["checked"] is True
            assert ar_state["quotaVal"] == "my-colab-proj-1"
            assert ar_state["warnHidden"] is False
            assert "واجهة Colab الرسمية" in ar_state["title"]
            assert "colaboratory" in ar_state["warnTitle"]
            assert ar_state["overflow"] is False

            await capture_card("public_api_settings_ar.png")

        assert not console_errors, f"Console errors: {console_errors}"
        assert not js_exceptions, f"JS exceptions: {js_exceptions}"

    try:
        asyncio.run(run_checks())
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=5)
        except subprocess.TimeoutExpired:
            chrome.kill()
        server.shutdown()
