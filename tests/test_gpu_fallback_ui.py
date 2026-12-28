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
from app.services.recommendations import get_recommendations_for_tier

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ARTIFACT_DIR = Path("/home/kali/.gemini/antigravity/brain/098507f6-ef35-4c12-9e57-74d47f7093e2")


def test_gpu_fallback_chain_ui_and_en_ar_screenshots():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    current_settings = {
        "upload_build_to_drive": False,
        "theme": "dark",
        "language": "en",
        "gpu_selection": "AUTO",
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
        "usage_preset": "agent",
        "prompt_caching": True,
        "idle_auto_stop_enabled": True,
        "idle_auto_stop_minutes": 30,
        "use_colab_public_api": True,
        "gcp_quota_project": "my-colab-proj-1",
    }
    recs_t4 = get_recommendations_for_tier("T4")
    recs_l4 = get_recommendations_for_tier("L4")
    recs_a100 = get_recommendations_for_tier("A100")

    downgraded_session = {
        "status": "running",
        "session_name": "localcolab-fb01",
        "gpu": "L4",
        "gpu_name": "NVIDIA L4",
        "gpu_requested": "AUTO",
        "gpu_chain": ["A100", "L4", "T4"],
        "gpu_attempts": [
            {"tier": "A100", "status": "capacity", "reason": "NO_RUNTIMES", "message": "Google Colab currently has no available A100 capacity (NO_RUNTIMES)."},
            {"tier": "L4", "status": "allocated", "reason": None, "message": "Allocated L4 via official Colab API."},
        ],
        "gpu_downgraded": True,
        "gpu_fallback_summary": "Requested AUTO (A100 → L4 → T4), obtained L4 (stepped down). Results: A100: NO_RUNTIMES; L4: allocated.",
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "vision": False,
        "started_at": "2026-12-27T12:00:00+00:00",
        "progress": 100,
        "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
        "message": "Model is ready. Connect with the local Base URL and API key.",
        "vram_total_gb": 24.0,
        "vram_free_gb": 14.2,
        "context": 131072,
        "parallel": 2,
        "per_slot_context": 65536,
        "sizing_summary": "Context 65,536 x 2 slots (model 5.29 GB, VRAM 24.0 GB)",
        "generation_speed": 28.4,
        "request_count": 14,
        "token_count": 3420,
    }

    history_items = [
        {
            "id": "h-fb-1",
            "session_name": "localcolab-fb01",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "quantization": "Q4_K_M",
            "gpu_selection": "AUTO",
            "gpu_allocated": "L4",
            "gpu_name": "NVIDIA L4",
            "gpu_chain": ["A100", "L4", "T4"],
            "gpu_attempts": downgraded_session["gpu_attempts"],
            "gpu_downgraded": True,
            "gpu_fallback_summary": downgraded_session["gpu_fallback_summary"],
            "started_at": "2026-12-27T12:00:00+00:00",
            "ended_at": None,
            "final_status": "running",
            "error": None,
            "vision": False,
        },
        {
            "id": "h-fb-2",
            "session_name": None,
            "repo_id": "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF",
            "filename": "qwen2.5-coder-32b-instruct-q4_k_m.gguf",
            "quantization": "Q4_K_M",
            "gpu_selection": "AUTO",
            "gpu_allocated": None,
            "gpu_chain": ["A100", "L4", "T4"],
            "gpu_attempts": [
                {"tier": "A100", "status": "capacity", "reason": "NO_RUNTIMES", "message": "No A100 capacity."},
                {"tier": "L4", "status": "capacity", "reason": "NO_RUNTIMES", "message": "No L4 capacity."},
                {"tier": "T4", "status": "skipped_fit", "reason": "MODEL_TOO_BIG", "message": "Model exceeds T4 (15 GB)."},
            ],
            "gpu_downgraded": False,
            "gpu_fallback_summary": "Requested AUTO (A100 → L4 → T4), no GPU allocated. Results: A100: NO_RUNTIMES; L4: NO_RUNTIMES; T4: skipped (model too big).",
            "started_at": "2026-12-27T11:30:00+00:00",
            "ended_at": "2026-12-27T11:30:10+00:00",
            "final_status": "error",
            "error": "No Colab GPU could be allocated across A100 → L4 → T4.",
            "vision": False,
        },
    ]

    builds_payload = [
        {"tier": "T4", "arch": "sm75", "downloaded": True, "verified": True, "size_bytes": 106762412, "expected_size_bytes": 106762412, "downloading": False, "progress": 100, "error": None},
        {"tier": "L4", "arch": "sm89", "downloaded": False, "verified": False, "size_bytes": 0, "expected_size_bytes": 103047613, "downloading": False, "progress": 0, "error": None},
        {"tier": "A100", "arch": "sm80", "downloaded": False, "verified": False, "size_bytes": 0, "expected_size_bytes": 106287749, "downloading": False, "progress": 0, "error": None},
    ]

    def make_state():
        return {
            "auth": {
                "authenticated": True,
                "status": "authenticated",
                "email": "owner@example.com",
                "storage_writable": True,
                "storage_error": None,
                "has_colaboratory_scope": True,
            },
            "session": dict(downgraded_session),
            "settings": dict(current_settings),
            "connection": {
                "base_url": "http://127.0.0.1:8765/v1",
                "model_id": "Qwen3.5-9B-GGUF",
                "api_key": None,
                "api_key_configured": True,
                "tunnel_status": "connected",
            },
            "cache": {"build_cached": True, "build_cache_bytes": 106762412},
            "builds": builds_payload,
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
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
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
                self._send(200, json.dumps({"items": history_items}).encode("utf-8"), "application/json")
            elif path == "/api/notifications":
                self._send(200, b'{"items":[],"unread_count":0}', "application/json")
            elif path == "/api/builds":
                self._send(200, json.dumps({"builds": builds_payload}).encode("utf-8"), "application/json")
            elif path == "/api/recommendations":
                if "gpu=A100" in query:
                    payload = recs_a100
                elif "gpu=L4" in query:
                    payload = recs_l4
                else:
                    payload = recs_t4
                self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
            else:
                self._send(404, b"{}", "application/json")

        def do_PATCH(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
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
            "--window-size=1280,1200",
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

            async def save_shot(filename: str, selector: str | None = None):
                if selector:
                    clip = await eval_js(f"""(() => {{
                        const toast = document.getElementById('toast');
                        if (toast) toast.classList.remove('show');
                        window.scrollTo(0, 0);
                        const el = document.querySelector({json.dumps(selector)});
                        const r = el.getBoundingClientRect();
                        return {{x: Math.max(0, r.left + window.scrollX - 16), y: Math.max(0, r.top + window.scrollY - 16), width: Math.min(1280, r.width + 32), height: r.height + 32, scale: 1}};
                    }})()""")
                    await asyncio.sleep(0.15)
                    shot = await cdp("Page.captureScreenshot", {"format": "png", "clip": clip, "captureBeyondViewport": True})
                else:
                    await asyncio.sleep(0.15)
                    shot = await cdp("Page.captureScreenshot", {"format": "png"})
                out_path = _ARTIFACT_DIR / filename
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(base64.b64decode(shot["data"]))

            await cdp("Page.enable")
            await cdp("Runtime.enable")
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 1200, "deviceScaleFactor": 1, "mobile": False})
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#model"})
            await asyncio.sleep(0.8)

            # 1. Model page EN checks + live chain hints
            model_en = await eval_js("""(() => {
                const sel = document.getElementById('gpu-selection');
                const opts = Array.from(sel.options).map(o => o.value);
                const helpText = document.querySelector('#page-model [data-i18n="gpuOptionHelp"]').textContent;
                const hints = {};
                for (const val of opts) {
                    sel.value = val;
                    sel.dispatchEvent(new Event('change'));
                    hints[val] = document.getElementById('gpu-fallback-hint').textContent;
                }
                sel.value = 'AUTO';
                sel.dispatchEvent(new Event('change'));
                return {
                    opts,
                    helpText,
                    hints,
                    overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
                };
            })()""")
            assert model_en["opts"] == ["AUTO", "A100", "L4", "T4"]
            assert "A100 → L4 → T4" in model_en["helpText"]
            assert "never silent" in model_en["helpText"].lower()
            assert "L4 → T4" in model_en["hints"]["L4"]
            assert "no lower tier" in model_en["hints"]["T4"].lower()
            assert model_en["overflow"] is False
            await save_shot("gpu_fallback_model_en.png", ".runtime-options-card")

            # 2. Dashboard downgrade badge check
            dash_en = await eval_js("""(() => {
                showTab('dashboard', false);
                const badge = document.getElementById('stat-gpu-fallback');
                return { hidden: badge.hidden, text: badge.textContent };
            })()""")
            assert dash_en["hidden"] is False
            assert "A100 → L4" in dash_en["text"]

            # 3. Session Runtime card EN screenshot & trace check
            sess_en = await eval_js("""(() => {
                showTab('session', false);
                const notice = document.getElementById('session-downgrade-notice');
                const trace = document.getElementById('session-gpu-trace');
                const chips = Array.from(document.querySelectorAll('#session-gpu-attempt-chips .gpu-attempt-chip')).map(c => c.textContent);
                return {
                    noticeHidden: notice.hidden,
                    traceHidden: trace.hidden,
                    chainText: document.getElementById('session-gpu-chain-text').textContent,
                    chips,
                    overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
                };
            })()""")
            assert sess_en["noticeHidden"] is False
            assert sess_en["traceHidden"] is False
            assert sess_en["chainText"] == "A100 → L4 → T4"
            assert any("A100" in c and "NO_RUNTIMES" in c for c in sess_en["chips"])
            assert any("L4" in c and "allocated" in c for c in sess_en["chips"])
            assert sess_en["overflow"] is False
            await save_shot("gpu_fallback_session_en.png", ".session-runtime-card")

            # 4. History view EN screenshot & chain row check
            await eval_js("showTab('history', false); loadHistory();")
            await asyncio.sleep(0.3)
            hist_en = await eval_js("""(() => {
                const chainRows = Array.from(document.querySelectorAll('.hist-chain-row')).map(r => r.textContent);
                const downChip = document.querySelector('.hist-gpu-chip.is-downgraded');
                return {
                    chainRows,
                    downChipText: downChip ? downChip.textContent : '',
                    overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
                };
            })()""")
            assert len(hist_en["chainRows"]) == 2
            assert "L4 ↓" in hist_en["downChipText"]
            assert "skipped (model too big)" in hist_en["chainRows"][1]
            assert hist_en["overflow"] is False
            await save_shot("gpu_fallback_history_en.png", ".history-table-panel")

            # 5. Settings A100 build card check
            sett_en = await eval_js("""(() => {
                showTab('settings', false);
                const buildCards = Array.from(document.querySelectorAll('#builds-list [data-build-card]')).map(el => el.dataset.buildCard);
                const selOpts = Array.from(document.getElementById('settings-gpu-selection').options).map(o => o.value);
                return { buildCards, selOpts };
            })()""")
            assert sett_en["buildCards"] == ["T4", "L4", "A100"]
            assert sett_en["selOpts"] == ["AUTO", "A100", "L4", "T4"]

            # 6. Switch to Arabic RTL and capture Model, Session, History screenshots
            await eval_js("applyLanguage('ar'); showTab('model', false);")
            await asyncio.sleep(0.25)
            model_ar = await eval_js("""(() => ({
                dir: document.documentElement.dir,
                helpText: document.querySelector('#page-model [data-i18n="gpuOptionHelp"]').textContent,
                hintText: document.getElementById('gpu-fallback-hint').textContent,
                t4OptText: document.querySelector('#gpu-selection option[value="T4"]').textContent,
                overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
            }))()""")
            assert model_ar["dir"] == "rtl"
            assert "A100" in model_ar["helpText"] and "تخفيض صامت" in model_ar["helpText"]
            assert "A100" in model_ar["hintText"]
            assert "لا توجد درجة أقل" in model_ar["t4OptText"]
            assert model_ar["overflow"] is False
            await save_shot("gpu_fallback_model_ar.png", ".runtime-options-card")

            await eval_js("showTab('session', false);")
            await asyncio.sleep(0.2)
            sess_ar = await eval_js("""(() => ({
                dir: document.documentElement.dir,
                title: document.querySelector('#session-downgrade-notice b').textContent,
                chips: Array.from(document.querySelectorAll('#session-gpu-attempt-chips .gpu-attempt-chip')).map(c => c.textContent),
                overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
            }))()""")
            assert sess_ar["dir"] == "rtl"
            assert "درجة GPU أقل" in sess_ar["title"]
            assert any("تم التخصيص" in c for c in sess_ar["chips"])
            assert sess_ar["overflow"] is False
            await save_shot("gpu_fallback_session_ar.png", ".session-runtime-card")

            await eval_js("showTab('history', false);")
            await asyncio.sleep(0.2)
            hist_ar = await eval_js("""(() => ({
                dir: document.documentElement.dir,
                overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
            }))()""")
            assert hist_ar["dir"] == "rtl"
            assert hist_ar["overflow"] is False
            await save_shot("gpu_fallback_history_ar.png", ".history-table-panel")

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
