from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import threading
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import websockets

from app.core.local_access import _CSP
from app.services.recommendations import get_recommendations_for_tier

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage1_vision_markers_across_views_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    recs_t4 = get_recommendations_for_tier("T4")
    now = datetime.now(timezone.utc).isoformat()

    vision_session_state = {
        "auth": {"authenticated": True, "status": "authenticated", "email": "dev@example.com", "storage_writable": True, "storage_error": None},
        "session": {
            "status": "running", "session_name": "localcolab-vis1", "gpu": "T4", "gpu_name": "Tesla T4",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF", "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "vision": True, "mmproj_filename": "mmproj-F16.gguf", "mmproj_size_bytes": 918166080,
            "started_at": now, "last_activity": now, "progress": 100,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
            "message": "Model server is ready.", "idle_warning": False, "vram_total_gb": 15.0, "vram_free_gb": 5.2,
            "context": 65536, "parallel": 1, "per_slot_context": 65536,
            "generation_speed": 18.4, "request_count": 3, "token_count": 412,
        },
        "settings": {
            "upload_build_to_drive": False, "theme": "dark", "language": "en",
            "gpu_selection": "AUTO", "context_size": "AUTO", "parallel_requests": "AUTO",
            "usage_preset": "agent", "prompt_caching": True,
        },
        "connection": {"base_url": "http://127.0.0.1:8765/v1", "model_id": "Qwen3.5-9B-GGUF", "api_key": None, "api_key_configured": True, "tunnel_status": "connected"},
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [], "cli_available": True, "ui_auth_required": False,
    }

    text_only_misleading_state = {
        **vision_session_state,
        "session": {
            **vision_session_state["session"],
            "repo_id": "owner/super-vision-vl-7b-GGUF",
            "filename": "super-vision-vl-7b-Q4_K_M.gguf",
            "vision": False,
            "mmproj_filename": None,
            "mmproj_size_bytes": None,
        },
    }

    state_box = {"value": vision_session_state}

    files_by_repo = {
        "unsloth/Qwen3.5-9B-GGUF": {
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "files": [{"filename": "Qwen3.5-9B-Q4_K_M.gguf", "size_bytes": 5680522464}],
            "recommended": {"filename": "Qwen3.5-9B-Q4_K_M.gguf", "q4_k_m_found": True, "quant": "Q4_K_M"},
            "vision": True,
            "mmproj": {"filename": "mmproj-F16.gguf", "size_bytes": 918166080},
            "mmproj_filename": "mmproj-F16.gguf",
            "mmproj_size_bytes": 918166080,
            "mmproj_files": [{"filename": "mmproj-F16.gguf", "size_bytes": 918166080}],
        },
        "owner/super-vision-vl-7b-GGUF": {
            "repo_id": "owner/super-vision-vl-7b-GGUF",
            "files": [{"filename": "super-vision-vl-7b-Q4_K_M.gguf", "size_bytes": 4683073536}],
            "recommended": {"filename": "super-vision-vl-7b-Q4_K_M.gguf", "q4_k_m_found": True, "quant": "Q4_K_M"},
            "vision": False,
            "mmproj": None,
            "mmproj_filename": None,
            "mmproj_size_bytes": None,
            "mmproj_files": [],
        },
    }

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
                body, ctype = json.dumps(recs_t4).encode("utf-8"), "application/json"
            elif path.startswith("/api/hf/models/") and path.endswith("/files"):
                repo_encoded = path[len("/api/hf/models/"):-len("/files")]
                repo_id = urllib.request.unquote(repo_encoded)
                payload = files_by_repo.get(repo_id, {
                    "repo_id": repo_id,
                    "files": [{"filename": "model-Q4_K_M.gguf", "size_bytes": 4683073536}],
                    "recommended": {"filename": "model-Q4_K_M.gguf", "q4_k_m_found": True, "quant": "Q4_K_M"},
                    "vision": False, "mmproj": None, "mmproj_filename": None, "mmproj_size_bytes": None, "mmproj_files": [],
                })
                body, ctype = json.dumps(payload).encode("utf-8"), "application/json"
            elif path == "/api/notifications":
                body, ctype = b'{"items":[],"unread_count":0}', "application/json"
            elif path == "/api/history":
                body, ctype = json.dumps({
                    "items": [
                        {
                            "id": "h-vis", "repo_id": "unsloth/Qwen3.5-9B-GGUF",
                            "filename": "Qwen3.5-9B-Q4_K_M.gguf", "quantization": "Q4_K_M",
                            "gpu_allocated": "T4", "final_status": "stopped",
                            "started_at": now, "ended_at": now, "vision": True,
                        },
                        {
                            "id": "h-txt", "repo_id": "owner/super-vision-vl-7b-GGUF",
                            "filename": "super-vision-vl-7b-Q4_K_M.gguf", "quantization": "Q4_K_M",
                            "gpu_allocated": "T4", "final_status": "stopped",
                            "started_at": now, "ended_at": now, "vision": False,
                        },
                    ],
                }).encode("utf-8"), "application/json"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Security-Policy", _CSP)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true,"unread_count":0}')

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
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#model"})
            await asyncio.sleep(0.8)

            res = await eval_js("""(async () => {
                // Recommended cards: Qwen3.5 9B and Gemma 3 4B are vision; Qwen2.5 Coder 7B and Llama 3.1 8B are text-only
                const recMarkers = Array.from(document.querySelectorAll('#rec-list .rec-card')).map(c => ({
                    repo: c.dataset.repoId,
                    hasMarker: !!c.querySelector('[data-vision-marker="true"]'),
                    hasIcon: !!c.querySelector('[data-vision-marker="true"] use[href="#i-image"]'),
                    text: c.querySelector('[data-vision-marker="true"]')?.textContent?.trim() || ''
                }));

                // All models catalog
                const catMarkers = Array.from(document.querySelectorAll('#catalog-list .catalog-row'))
                    .filter(r => r.querySelector('[data-vision-marker="true"]'))
                    .map(r => r.dataset.repoId);

                // Select vision repo -> marker visible with mmproj tooltip
                document.getElementById('repo-id').value = 'unsloth/Qwen3.5-9B-GGUF';
                await loadFiles(true);
                const selVisShown = !document.getElementById('selected-model-vision').hidden;
                const selVisTitle = document.getElementById('selected-model-vision').title;
                const selVisText = document.getElementById('selected-model-vision').textContent.trim();

                // Select misleadingly named text-only repo -> marker hidden
                document.getElementById('repo-id').value = 'owner/super-vision-vl-7b-GGUF';
                await loadFiles(true);
                const selTxtHidden = document.getElementById('selected-model-vision').hidden;

                // Dashboard, Session, Playground markers for active vision session
                const dashVisShown = !document.getElementById('stat-model-vision').hidden;
                const sessVisShown = !document.getElementById('session-rt-vision').hidden;
                const pgVisShown = !document.getElementById('playground-model-vision').hidden;

                // History markers
                await loadHistory();
                const histVis = !!document.querySelector('[data-history-id="h-vis"] [data-vision-marker="true"]');
                const histTxt = !!document.querySelector('[data-history-id="h-txt"] [data-vision-marker="true"]');

                // AR label check
                applyLanguage('ar');
                const arLabel = document.getElementById('stat-model-vision').textContent.trim();
                applyLanguage('en');

                return {
                    recMarkers, catMarkers, selVisShown, selVisTitle, selVisText,
                    selTxtHidden, dashVisShown, sessVisShown, pgVisShown,
                    histVis, histTxt, arLabel,
                };
            })()""")

            by_rec = {item["repo"]: item for item in res["recMarkers"]}
            assert by_rec["unsloth/Qwen3.5-9B-GGUF"]["hasMarker"] is True
            assert by_rec["unsloth/Qwen3.5-9B-GGUF"]["hasIcon"] is True
            assert by_rec["unsloth/Qwen3.5-9B-GGUF"]["text"] == "Vision"
            assert by_rec["unsloth/gemma-3-4b-it-GGUF"]["hasMarker"] is True
            assert by_rec["Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"]["hasMarker"] is False
            assert by_rec["bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"]["hasMarker"] is False

            assert set(res["catMarkers"]) == {
                "unsloth/Qwen3.5-9B-GGUF",
                "unsloth/gemma-3-4b-it-GGUF",
                "unsloth/Qwen3.5-27B-GGUF",
            }
            assert res["selVisShown"] is True
            assert "mmproj-F16.gguf" in res["selVisTitle"]
            assert res["selVisText"] == "Vision"
            assert res["selTxtHidden"] is True
            assert res["dashVisShown"] is True
            assert res["sessVisShown"] is True
            assert res["pgVisShown"] is True
            assert res["histVis"] is True
            assert res["histTxt"] is False
            assert res["arLabel"] == "رؤية"

            # Misleadingly named text-only active session hides all runtime Vision markers
            state_box["value"] = text_only_misleading_state
            await eval_js("refreshState()")
            await asyncio.sleep(0.15)
            hidden_res = await eval_js("""({
                dashHidden: document.getElementById('stat-model-vision').hidden,
                sessHidden: document.getElementById('session-rt-vision').hidden,
                pgHidden: document.getElementById('playground-model-vision').hidden,
            })""")
            assert hidden_res == {"dashHidden": True, "sessHidden": True, "pgHidden": True}

            # Restore vision session and check EN/AR dark/light + 800px overflow
            state_box["value"] = vision_session_state
            await eval_js("refreshState()")
            await asyncio.sleep(0.15)
            for view in ("dashboard", "model", "all-models", "session", "playground"):
                for lang, theme in (("en", "dark"), ("en", "light"), ("ar", "dark"), ("ar", "light")):
                    ov = await eval_js(f"""(() => {{
                        applyLanguage({json.dumps(lang)});
                        applyTheme({json.dumps(theme)});
                        showTab({json.dumps(view)}, false);
                        return document.documentElement.scrollWidth > window.innerWidth + 1;
                    }})()""")
                    assert ov is False, f"horizontal overflow in {view} ({lang}/{theme})"

            await cdp("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await asyncio.sleep(0.15)
            for view in ("dashboard", "model", "all-models", "session"):
                ov = await eval_js(f"""(() => {{
                    applyLanguage('en'); applyTheme('dark'); showTab({json.dumps(view)}, false);
                    return document.documentElement.scrollWidth > window.innerWidth + 1;
                }})()""")
                assert ov is False, f"horizontal overflow at 800px in {view}"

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
