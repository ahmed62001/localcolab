from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import threading
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import websockets

from app.core.local_access import _CSP

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage5_history_settings_and_final_gate_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    now = datetime.now(timezone.utc)
    state_payload = {
        "auth": {
            "authenticated": True,
            "status": "authenticated",
            "email": "dev@example.com",
            "storage_writable": True,
            "storage_error": None,
        },
        "session": {
            "status": "running",
            "session_name": "localcolab-314ed427",
            "gpu": "T4",
            "gpu_name": "Tesla T4",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "started_at": (now - timedelta(minutes=42)).isoformat(),
            "last_activity": now.isoformat(),
            "progress": 100,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
            "message": "Model is ready.",
            "idle_warning": False,
            "vram_total_gb": 15.0,
            "vram_free_gb": 5.4,
            "context": 131072,
            "parallel": 2,
            "per_slot_context": 65536,
            "generation_speed": 14.8,
            "request_count": 128,
            "token_count": 12847,
            "last_prefill_ms": 42.3,
            "total_prompt_tokens": 20000,
            "total_cached_tokens": 17400,
            "last_cache_reported": True,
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
            "model_id": "Qwen3.5-9B-GGUF",
            "api_key": None,
            "api_key_configured": True,
            "tunnel_status": "connected",
        },
        "cache": {"build_cached": True, "build_cache_bytes": 197132288},
        "builds": [
            {
                "tier": "T4",
                "arch": "sm75",
                "downloaded": True,
                "verified": True,
                "size_bytes": 197132288,
                "expected_size_bytes": 197132288,
                "sha256": "a" * 64,
                "downloading": False,
                "progress": 100,
                "error": None,
            },
            {
                "tier": "L4",
                "arch": "sm89",
                "downloaded": False,
                "verified": False,
                "size_bytes": 0,
                "expected_size_bytes": 179289957,
                "sha256": "b" * 64,
                "downloading": False,
                "progress": 0,
                "error": None,
            },
        ],
        "cli_available": True,
        "ui_auth_required": False,
    }

    history_items = [
        {
            "id": "h1",
            "session_name": "localcolab-314ed427",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "quantization": "Q4_K_M",
            "gpu_selection": "AUTO",
            "gpu_allocated": "T4",
            "gpu_name": "Tesla T4",
            "context_size": "AUTO",
            "parallel_requests": "AUTO",
            "started_at": (now - timedelta(minutes=42)).isoformat(),
            "ended_at": None,
            "final_status": "running",
            "error": None,
        },
        {
            "id": "h2",
            "session_name": "localcolab-a2",
            "repo_id": "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
            "filename": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
            "quantization": "Q4_K_M",
            "gpu_selection": "L4",
            "gpu_allocated": "L4",
            "gpu_name": "NVIDIA L4",
            "context_size": "64k",
            "parallel_requests": "2",
            "started_at": (now - timedelta(days=1, hours=2)).isoformat(),
            "ended_at": (now - timedelta(days=1, hours=1, minutes=12)).isoformat(),
            "final_status": "stopped",
            "error": None,
        },
        {
            "id": "h3",
            "session_name": "localcolab-a3",
            "repo_id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
            "quantization": "Q4_K_M",
            "gpu_selection": "AUTO",
            "gpu_allocated": "T4",
            "gpu_name": "Tesla T4",
            "context_size": "AUTO",
            "parallel_requests": "AUTO",
            "started_at": (now - timedelta(days=2)).isoformat(),
            "ended_at": (now - timedelta(days=2) + timedelta(minutes=28)).isoformat(),
            "final_status": "stopped",
            "error": None,
        },
        {
            "id": "h4",
            "session_name": "localcolab-a4",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "quantization": "Q4_K_M",
            "gpu_selection": "AUTO",
            "gpu_allocated": "T4",
            "gpu_name": "Tesla T4",
            "context_size": "AUTO",
            "parallel_requests": "AUTO",
            "started_at": (now - timedelta(days=4)).isoformat(),
            "ended_at": None,
            "final_status": "stale",
            "error": None,
        },
    ]

    api_calls: list[tuple[str, str, dict | None]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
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
                self._send(200, json.dumps(state_payload).encode("utf-8"), "application/json")
            elif path == "/api/history":
                self._send(200, json.dumps({"items": history_items}).encode("utf-8"), "application/json")
            elif path == "/api/recommendations":
                self._send(200, b'{"requested_tier":"AUTO","effective_tier":"T4","vram_gb":15.0,"verified_date":"2026-12-22","items":[],"catalog":[]}', "application/json")
            elif path == "/api/notifications":
                self._send(200, b'{"items":[],"unread_count":0}', "application/json")
            else:
                self._send(404, b"{}", "application/json")

        def do_PATCH(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
            api_calls.append(("PATCH", self.path, raw))
            self._send(200, json.dumps({"settings": raw}).encode("utf-8"), "application/json")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = json.loads(self.rfile.read(length) if length else b"{}")
            api_calls.append(("POST", self.path, raw))
            self._send(200, b'{"ok":true}', "application/json")

        def do_DELETE(self):
            api_calls.append(("DELETE", self.path, None))
            self._send(200, b'{"deleted":true}', "application/json")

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
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#history"})
            await asyncio.sleep(0.8)

            # 1. History view checks
            hist = await eval_js("""(() => {
                const rows = Array.from(document.querySelectorAll('#history-list .history-row'));
                const sessionsVal = document.getElementById('hist-stat-sessions').textContent;
                const gpuTimeVal = document.getElementById('hist-stat-gpu-time').textContent;
                const unitsVal = document.getElementById('hist-stat-units').textContent;
                const tokVal = document.getElementById('hist-stat-tokens').textContent;
                const showing = document.getElementById('history-showing-text').textContent;
                const pageText = document.getElementById('page-history').innerText;

                // Filter by status = stale
                const sel = document.getElementById('history-status-filter');
                sel.value = 'stale';
                sel.dispatchEvent(new Event('change'));
                const staleCount = document.querySelectorAll('#history-list .history-row').length;

                // Reset filter and search DeepSeek
                sel.value = 'all';
                sel.dispatchEvent(new Event('change'));
                const search = document.getElementById('history-search');
                search.value = 'DeepSeek';
                search.dispatchEvent(new Event('input'));
                const deepseekCount = document.querySelectorAll('#history-list .history-row').length;
                search.value = '';
                search.dispatchEvent(new Event('input'));

                const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                const rowOverlap = rows.some(r => {
                    const pill = r.querySelector('.hist-status-pill')?.getBoundingClientRect();
                    const acts = r.querySelector('.hist-actions')?.getBoundingClientRect();
                    return pill && acts && overlaps(pill, acts);
                });
                const tableWrap = document.querySelector('.history-table-wrap');
                const tableOverflow = tableWrap.scrollWidth > tableWrap.clientWidth + 2;
                return {
                    rowCount: rows.length, rowOverlap, tableOverflow,
                    sessionsVal, gpuTimeVal, unitsVal, tokVal, showing,
                    hasFakeDollar: pageText.includes('$'),
                    staleCount, deepseekCount,
                    hasViewLogs: pageText.includes('View logs'),
                    hasRemoveRecord: pageText.includes('Remove record'),
                };
            })()""")
            assert hist["rowCount"] == 4
            assert hist["rowOverlap"] is False
            assert hist["tableOverflow"] is False
            assert hist["sessionsVal"] == "4"
            assert hist["gpuTimeVal"] != "—"
            assert "CU" in hist["unitsVal"]
            assert hist["tokVal"] == "12.8K"
            assert "Showing 4 of 4" in hist["showing"]
            assert hist["hasFakeDollar"] is False
            assert hist["staleCount"] == 1
            assert hist["deepseekCount"] == 1
            assert hist["hasViewLogs"] is True
            assert hist["hasRemoveRecord"] is True

            # 2. History actions: View logs -> session tab, Delete -> DELETE call
            act = await eval_js("""(() => {
                window.confirm = () => true;
                document.querySelector('#history-list .history-row[data-history-id="h2"] button[data-rerun-id]').click();
                document.querySelector('#history-list .history-row[data-history-id="h4"] button[data-delete-id]').click();
                return { ok: true };
            })()""")
            await asyncio.sleep(0.25)
            assert act["ok"] is True
            assert any(m == "POST" and p == "/api/history/h2/rerun" for m, p, _ in api_calls)
            assert any(m == "DELETE" and p == "/api/history/h4" for m, p, _ in api_calls)

            # 3. Settings view checks
            await eval_js("document.querySelector('.nav-item[data-tab=\"settings\"]').click();")
            await asyncio.sleep(0.2)
            sett = await eval_js("""(() => {
                const text = document.getElementById('page-settings').innerText;
                const authTitle = document.getElementById('settings-auth-title').textContent;
                const authSub = document.getElementById('settings-auth-sub').textContent;
                const cacheSize = document.getElementById('settings-cache-size').textContent;
                const buildPills = Array.from(document.querySelectorAll('#builds-list .build-pill')).map(p => p.textContent);
                const ghLink = document.querySelector('.settings-github-btn')?.getAttribute('href');
                document.querySelector('[data-settings-theme="light"]').click();
                const themeAfter = document.documentElement.dataset.theme;
                document.querySelector('[data-settings-theme="dark"]').click();
                const gpuSel = document.getElementById('settings-gpu-selection');
                gpuSel.value = 'L4';
                gpuSel.dispatchEvent(new Event('change'));
                const modelGpuSynced = document.getElementById('gpu-selection').value;
                const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                const idleLbl = document.querySelector('.settings-sub-row label')?.getBoundingClientRect();
                const idleSel = document.getElementById('idle-auto-stop-minutes')?.getBoundingClientRect();
                const idleOverlap = !!(idleLbl && idleSel && overlaps(idleLbl, idleSel));
                return {
                    authTitle, authSub, cacheSize, buildPills, ghLink,
                    themeAfter, modelGpuSynced, idleOverlap,
                    hasVersion: text.includes('LocalColab v2.2.0'),
                    hasSecurity: text.toLowerCase().includes('security:'),
                    hasClearCache: text.includes('Clear cache'),
                };
            })()""")
            assert sett["authTitle"] == "Signed in to Colab"
            assert "dev@example.com" in sett["authSub"]
            assert "188.0 MB" in sett["cacheSize"]
            assert sett["buildPills"][0] == "Downloaded"
            assert sett["buildPills"][1] == "Not downloaded"
            assert sett["ghLink"] == "https://github.com/ahmed62001/localcolab"
            assert sett["themeAfter"] == "light"
            assert sett["modelGpuSynced"] == "L4"
            assert sett["idleOverlap"] is False
            assert sett["hasVersion"] is True
            assert sett["hasSecurity"] is True
            assert sett["hasClearCache"] is False
            assert any(m == "PATCH" and p == "/api/settings" and b == {"gpu_selection": "L4"} for m, p, b in api_calls)

            # 4. FINAL GATE: sweep ALL 8 views in EN dark, EN light, AR dark, AR light
            all_views = ["dashboard", "model", "all-models", "session", "playground", "connection", "history", "settings"]
            for lang, theme in (("en", "dark"), ("en", "light"), ("ar", "dark"), ("ar", "light")):
                await eval_js(f"applyLanguage({json.dumps(lang)}); applyTheme({json.dumps(theme)});")
                for view in all_views:
                    res = await eval_js(f"""(() => {{
                        showTab({json.dumps(view)}, false);
                        const page = document.getElementById('page-' + {json.dumps(view)});
                        const buttonsWithoutLabel = Array.from(document.querySelectorAll('button'))
                            .filter(b => {{
                                const r = b.getBoundingClientRect();
                                return r.width > 0 && r.height > 0 && b.innerText.trim().length === 0;
                            }})
                            .map(b => b.id || b.className);
                        const navLabels = Array.from(document.querySelectorAll('.nav-list .nav-item .nav-label')).map(n => n.textContent.trim());
                        return {{
                            visible: getComputedStyle(page).display !== 'none',
                            dir: document.documentElement.dir,
                            theme: document.documentElement.dataset.theme,
                            navCount: navLabels.length,
                            sidebarW: Math.round(document.querySelector('.sidebar').getBoundingClientRect().width),
                            buttonsWithoutLabel,
                            overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                        }};
                    }})()""")
                    assert res["visible"] is True, f"{view} not visible in {lang}/{theme}"
                    assert res["dir"] == ("rtl" if lang == "ar" else "ltr")
                    assert res["theme"] == theme
                    assert res["navCount"] == 7
                    assert 260 <= res["sidebarW"] <= 275
                    assert res["buttonsWithoutLabel"] == [], f"Icon-only buttons on {view} ({lang}/{theme}): {res['buttonsWithoutLabel']}"
                    assert res["overflowX"] is False, f"Horizontal overflow on {view} ({lang}/{theme})"

            # 5. Responsive check at 800x900 for History and Settings
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await eval_js("applyLanguage('en'); applyTheme('dark');")
            for view in ("history", "settings"):
                ov = await eval_js(f"showTab({json.dumps(view)}, false); document.documentElement.scrollWidth > window.innerWidth + 1;")
                assert ov is False, f"Overflow on {view} at 800px"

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
