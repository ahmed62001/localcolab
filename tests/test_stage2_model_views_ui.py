from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import websockets

from app.core.local_access import _CSP
from app.services.recommendations import get_recommendations_for_tier

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage2_model_and_all_models_views_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    recs_t4 = get_recommendations_for_tier("T4")
    recs_l4 = get_recommendations_for_tier("L4")

    state_payload = {
        "auth": {"authenticated": True, "status": "authenticated", "email": "dev@example.com", "storage_writable": True, "storage_error": None},
        "session": {
            "status": "idle", "session_name": None, "gpu": None, "gpu_name": None,
            "repo_id": None, "filename": None, "started_at": None, "progress": 0,
            "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
            "message": "Ready", "idle_warning": False, "vram_total_gb": None, "vram_free_gb": None,
            "generation_speed": 0.0, "request_count": 0, "token_count": 0,
        },
        "settings": {
            "upload_build_to_drive": False, "theme": "dark", "language": "en",
            "gpu_selection": "AUTO", "context_size": "AUTO", "parallel_requests": "AUTO",
            "usage_preset": "agent", "prompt_caching": True,
        },
        "connection": {"base_url": "http://127.0.0.1:8765/v1", "model_id": None, "api_key": None, "api_key_configured": True, "tunnel_status": "disconnected"},
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [], "cli_available": True, "ui_auth_required": False,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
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
                body, ctype = json.dumps(state_payload).encode("utf-8"), "application/json"
            elif path == "/api/recommendations":
                payload = recs_l4 if "gpu=L4" in query else recs_t4
                body, ctype = json.dumps(payload).encode("utf-8"), "application/json"
            elif path.startswith("/api/hf/models/") and path.endswith("/files"):
                repo_encoded = path[len("/api/hf/models/"):-len("/files")]
                repo_id = urllib.request.unquote(repo_encoded)
                match = next((m for m in recs_t4["catalog"] if m["repo_id"] == repo_id), None)
                fname = match["filename"] if match else "model-Q4_K_M.gguf"
                fsize = match["size_bytes"] if match else 5680522464
                body, ctype = json.dumps({
                    "repo_id": repo_id,
                    "files": [{"filename": fname, "size_bytes": fsize}],
                    "recommended": {"filename": fname, "q4_k_m_found": True, "quant": "Q4_K_M"},
                    "vision": bool(match and match.get("vision")),
                    "mmproj": match.get("mmproj") if match else None,
                    "mmproj_filename": match.get("mmproj_filename") if match else None,
                    "mmproj_size_bytes": match.get("mmproj_size_bytes") if match else None,
                    "mmproj_files": [match["mmproj"]] if (match and match.get("mmproj")) else [],
                }).encode("utf-8"), "application/json"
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
            raw = self.rfile.read(length) if length else b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"settings": json.loads(raw)}).encode("utf-8"))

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

            # 1. Model view checks
            model_res = await eval_js("""(async () => {
                const cards = Array.from(document.querySelectorAll('#rec-list .rec-card'));
                cards[0].click();
                await new Promise(r => setTimeout(r, 200));
                const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                const rects = cards.map(c => c.getBoundingClientRect());
                let cardOverlap = false;
                for (let i = 0; i < rects.length; i++) {
                    for (let j = i + 1; j < rects.length; j++) {
                        if (overlaps(rects[i], rects[j])) cardOverlap = true;
                    }
                }
                const buttonsWithoutLabel = Array.from(document.querySelectorAll('button'))
                    .filter(b => {
                        const r = b.getBoundingClientRect();
                        return r.width > 0 && r.height > 0 && b.innerText.trim().length === 0;
                    })
                    .map(b => b.id || b.className);
                return {
                    cardCount: cards.length,
                    selectedClass: cards[0].classList.contains('is-selected'),
                    repoVal: document.getElementById('repo-id').value,
                    fileVal: document.getElementById('model-file').value,
                    recBadgeHidden: document.getElementById('gguf-rec-badge').hidden,
                    recBadgeText: document.getElementById('gguf-rec-badge').textContent,
                    cardOverlap,
                    viewAllVisible: getComputedStyle(document.getElementById('open-all-models')).display !== 'none',
                    buttonsWithoutLabel,
                    overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                    activeNav: document.querySelector('.nav-item.active')?.dataset.tab,
                };
            })()""")

            assert model_res["cardCount"] == 4
            assert model_res["selectedClass"] is True
            assert model_res["repoVal"] == "unsloth/Qwen3.5-9B-GGUF"
            assert model_res["fileVal"] == "Qwen3.5-9B-Q4_K_M.gguf"
            assert model_res["recBadgeHidden"] is False and model_res["recBadgeText"] == "Recommended"
            assert model_res["cardOverlap"] is False
            assert model_res["viewAllVisible"] is True
            assert model_res["buttonsWithoutLabel"] == []
            assert model_res["overflowX"] is False
            assert model_res["activeNav"] == "model"

            # 2. All models view: navigation, chips, search, sort, fit/too-large pills, selection back to Model
            cat_res = await eval_js("""(async () => {
                document.getElementById('open-all-models').click();
                const allCount = document.querySelectorAll('#catalog-list .catalog-row').length;
                const fitCount = document.querySelectorAll('#catalog-list .catalog-row[data-fits="true"]').length;
                const oversizedBtnsDisabled = Array.from(document.querySelectorAll('#catalog-list .catalog-row[data-fits="false"] .catalog-use-btn'))
                    .every(b => b.disabled);
                const activeNav = document.querySelector('.nav-item.active')?.dataset.tab;
                const chipLabels = Array.from(document.querySelectorAll('[data-catalog-filter]')).map(b => b.innerText.trim());
                document.querySelector('[data-catalog-filter="vision"]').click();
                const visionCount = document.querySelectorAll('#catalog-list .catalog-row').length;
                document.querySelector('[data-catalog-filter="small"]').click();
                const smallCount = document.querySelectorAll('#catalog-list .catalog-row').length;
                document.querySelector('[data-catalog-filter="fits"]').click();
                const fitsFilterCount = document.querySelectorAll('#catalog-list .catalog-row').length;
                document.querySelector('[data-catalog-filter="all"]').click();
                document.getElementById('catalog-sort').value = 'size_asc';
                document.getElementById('catalog-sort').dispatchEvent(new Event('change'));
                const firstSortedName = document.querySelector('#catalog-list .catalog-row b')?.textContent;
                document.getElementById('catalog-search').value = 'Mistral Small';
                document.getElementById('catalog-search').dispatchEvent(new Event('input'));
                const mistralPill = document.querySelector('#catalog-list .fit-pill')?.textContent;
                document.getElementById('catalog-search').value = 'Gemma';
                document.getElementById('catalog-search').dispatchEvent(new Event('input'));
                document.querySelector('#catalog-list .catalog-use-btn').click();
                await new Promise(r => setTimeout(r, 200));
                return {
                    allCount,
                    fitCount,
                    oversizedBtnsDisabled,
                    activeNav,
                    chipLabels,
                    visionCount,
                    smallCount,
                    fitsFilterCount,
                    firstSortedName,
                    mistralPill,
                    returnedToModel: getComputedStyle(document.getElementById('page-model')).display !== 'none',
                    selectedRepoAfterCatalog: document.getElementById('repo-id').value,
                    selectedFileAfterCatalog: document.getElementById('model-file').value,
                };
            })()""")

            assert cat_res["allCount"] == 14
            assert cat_res["fitCount"] == 10
            assert cat_res["oversizedBtnsDisabled"] is True
            assert cat_res["activeNav"] == "model"
            assert cat_res["chipLabels"][0] == "All"
            assert "Fits T4" in cat_res["chipLabels"][1]
            assert "Coding" in cat_res["chipLabels"][2]
            assert "Chat" in cat_res["chipLabels"][3]
            assert "Vision" in cat_res["chipLabels"][4]
            assert "Small" in cat_res["chipLabels"][5]
            assert cat_res["visionCount"] == 3
            assert cat_res["smallCount"] == 2
            assert cat_res["fitsFilterCount"] == 10
            assert cat_res["firstSortedName"] == "Qwen2.5 3B Instruct"
            assert "Too large" in cat_res["mistralPill"]
            assert cat_res["returnedToModel"] is True
            assert cat_res["selectedRepoAfterCatalog"] == "unsloth/gemma-3-4b-it-GGUF"
            assert cat_res["selectedFileAfterCatalog"] == "gemma-3-4b-it-Q4_K_M.gguf"

            # 3. EN light, AR dark (RTL), AR light (RTL) on both Model and All models
            for view in ("model", "all-models"):
                for lang, theme in (("en", "light"), ("ar", "dark"), ("ar", "light")):
                    res = await eval_js(f"""(() => {{
                        showTab({json.dumps(view)}, false);
                        if ({json.dumps(view)} === 'all-models') {{
                            document.getElementById('catalog-search').value = '';
                            document.getElementById('catalog-search').dispatchEvent(new Event('input'));
                            document.querySelector('[data-catalog-filter="all"]').click();
                        }}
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
                            brandOverlapsTopbar: overlaps(brandRect, topbarRect),
                            brandInsideSidebar: brandRect.left >= sidebarRect.left - 1 && brandRect.right <= sidebarRect.right + 1,
                            buttonsWithoutLabel,
                            overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                        }};
                    }})()""")
                    assert res["dir"] == ("rtl" if lang == "ar" else "ltr")
                    assert res["theme"] == theme
                    assert res["brandOverlapsTopbar"] is False
                    assert res["brandInsideSidebar"] is True
                    assert res["buttonsWithoutLabel"] == []
                    assert res["overflowX"] is False

            # 4. Responsive 800x900
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await asyncio.sleep(0.2)
            for view in ("model", "all-models"):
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
