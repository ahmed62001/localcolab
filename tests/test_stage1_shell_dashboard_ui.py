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


def _make_state_server(state_box: dict):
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
                body, ctype = json.dumps({
                    "requested_tier": "AUTO",
                    "effective_tier": "T4",
                    "vram_gb": 15.0,
                    "verified_date": "2026-12-22",
                    "items": [],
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
            self.send_header("Cache-Control", "no-cache" if path == "/" or path.startswith("/assets/") else "no-store")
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
            self.wfile.write(b'{"ok":true}')

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_stage1_shell_and_dashboard_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    idle_state = {
        "auth": {
            "authenticated": False,
            "status": "signed_out",
            "email": None,
            "storage_writable": True,
            "storage_error": None,
        },
        "session": {
            "status": "idle",
            "session_name": None,
            "gpu": None,
            "gpu_name": None,
            "repo_id": None,
            "filename": None,
            "started_at": None,
            "progress": 0,
            "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0},
            "message": "Ready",
            "idle_warning": False,
            "vram_total_gb": None,
            "vram_free_gb": None,
            "context": None,
            "parallel": None,
            "per_slot_context": None,
            "sizing_summary": None,
            "generation_speed": 0.0,
            "request_count": 0,
            "token_count": 0,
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
        },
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
        "ui_auth_required": False,
    }

    now = datetime.now(timezone.utc)
    running_state = {
        **idle_state,
        "auth": {
            "authenticated": True,
            "status": "authenticated",
            "email": "dev@example.com",
            "storage_writable": True,
            "storage_error": None,
        },
        "session": {
            "status": "running",
            "session_name": "colab-8f3a2c",
            "gpu": "T4",
            "gpu_name": "Tesla T4",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "started_at": (now - timedelta(minutes=2, seconds=14)).isoformat(),
            "last_activity": now.isoformat(),
            "progress": 100,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
            "message": "Server listening on :8080",
            "idle_warning": False,
            "vram_total_gb": 15.0,
            "vram_free_gb": 5.4,
            "context": 131072,
            "parallel": 2,
            "per_slot_context": 65536,
            "sizing_summary": "2 slots · 65,536 tokens / slot",
            "generation_speed": 14.8,
            "request_count": 128,
            "token_count": 12847,
            "last_prompt_tokens": 4000,
            "last_cached_tokens": 3200,
            "total_cached_tokens": 9600,
            "last_cache_reported": True,
        },
        "connection": {
            "base_url": "http://127.0.0.1:8765/v1",
            "model_id": "Qwen3.5-9B-GGUF",
            "api_key": None,
            "api_key_configured": True,
            "tunnel_status": "connected",
        },
    }

    state_box = {"value": idle_state}
    server = _make_state_server(state_box)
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
            "--window-size=1280,900",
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
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
            await asyncio.sleep(0.8)

            # 1. Idle / signed-out canonical sidebar + honest empty values
            idle_check = await eval_js("""(() => {
                const navItems = Array.from(document.querySelectorAll('.nav-list .nav-item'));
                const navLabels = navItems.map(el => el.querySelector('.nav-label')?.textContent?.trim());
                const navTabs = navItems.map(el => el.dataset.tab);
                const activeNav = navItems.find(el => el.classList.contains('active'));
                const docsLink = document.querySelector('.sidebar-docs-link');
                const visiblePages = Array.from(document.querySelectorAll('section.page'))
                    .filter(s => getComputedStyle(s).display !== 'none')
                    .map(s => s.id);
                const dashSteps = Array.from(document.querySelectorAll('[data-dash-step]')).map(el => ({
                    step: el.dataset.dashStep,
                    pct: el.querySelector('.dash-step-pct')?.textContent?.trim(),
                }));
                const buttonsWithoutLabel = Array.from(document.querySelectorAll('button'))
                    .filter(b => {
                        const r = b.getBoundingClientRect();
                        return r.width > 0 && r.height > 0 && b.innerText.trim().length === 0;
                    })
                    .map(b => b.id || b.className);
                return {
                    navLabels,
                    navTabs,
                    activeTab: activeNav?.dataset.tab,
                    activeBg: activeNav ? getComputedStyle(activeNav).backgroundColor : '',
                    sidebarGpu: document.getElementById('sidebar-gpu-name').textContent,
                    sidebarGpuMeta: document.getElementById('sidebar-gpu-meta').textContent,
                    sidebarPill: document.getElementById('sidebar-runtime-pill').textContent,
                    sidebarAuthTitle: document.getElementById('sidebar-auth-title').textContent,
                    sidebarAuthSub: document.getElementById('sidebar-auth-sub').textContent,
                    sidebarAuthDotOn: document.getElementById('sidebar-auth-dot').classList.contains('is-on'),
                    docsText: docsLink?.innerText?.trim(),
                    visiblePages,
                    statGpu: document.getElementById('stat-gpu').textContent,
                    statModel: document.getElementById('active-model').textContent,
                    statCtx: document.getElementById('stat-context-val').textContent,
                    statSpeed: document.getElementById('stat-speed').textContent,
                    dashSteps,
                    buttonsWithoutLabel,
                    overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                };
            })()""")

            assert idle_check["navLabels"] == ["Dashboard", "Model", "Session", "Playground", "Connection", "History", "Settings"]
            assert idle_check["navTabs"] == ["dashboard", "model", "session", "playground", "connection", "history", "settings"]
            assert idle_check["activeTab"] == "dashboard"
            assert idle_check["activeBg"] == "rgb(166, 240, 74)"  # lime pill #a6f04a
            assert idle_check["sidebarGpu"] == "No runtime"
            assert idle_check["sidebarGpuMeta"] == "No active session"
            assert idle_check["sidebarPill"] == "Idle"
            assert idle_check["sidebarAuthTitle"] == "Not signed in"
            assert idle_check["sidebarAuthDotOn"] is False
            assert "Docs & Support" in idle_check["docsText"]
            assert "user@gmail.com" not in idle_check["sidebarAuthSub"]
            assert "us-central1" not in idle_check["sidebarGpuMeta"]
            assert idle_check["visiblePages"] == ["page-dashboard"]
            assert idle_check["statGpu"] == "No GPU"
            assert idle_check["statModel"] == "No model running"
            assert idle_check["statCtx"] == "—"
            assert idle_check["statSpeed"] == "0.0"
            assert [s["step"] for s in idle_check["dashSteps"]] == ["auth", "provision", "build", "model", "tunnel", "ready"]
            assert all(s["pct"] == "0%" for s in idle_check["dashSteps"])
            assert idle_check["buttonsWithoutLabel"] == []
            assert idle_check["overflowX"] is False

            # 2. Live running session state + metrics chart + logs filter/copy/clear
            state_box["value"] = running_state
            live_check = await eval_js("""(async () => {
                await refreshState();
                appendLog('LocalColab session started', 'info');
                appendLog('Model verified SHA256 OK', 'success');
                appendLog('High VRAM warning test', 'warning');
                const rangeBtns = document.querySelectorAll('[data-metrics-window]').length;
                const segGroup = document.querySelector('.metrics-panel .seg-group');
                const metricsHeaderText = document.querySelector('.metrics-panel .panel-header')?.textContent || '';
                const countBeforeFilter = document.getElementById('log-count').textContent;
                const filterInput = document.getElementById('log-filter');
                filterInput.value = 'SHA256';
                filterInput.dispatchEvent(new Event('input'));
                const countFiltered = document.getElementById('log-count').textContent;
                const visibleLogLines = Array.from(document.querySelectorAll('#log-list .log-line')).filter(r => !r.hidden).length;
                filterInput.value = '';
                filterInput.dispatchEvent(new Event('input'));
                const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                const cards = Array.from(document.querySelectorAll('.stat-card')).map(c => c.getBoundingClientRect());
                let cardOverlap = false;
                for (let i = 0; i < cards.length; i++) {
                    for (let j = i + 1; j < cards.length; j++) {
                        if (overlaps(cards[i], cards[j])) cardOverlap = true;
                    }
                }
                const panels = Array.from(document.querySelectorAll('.dashboard-grid > .panel')).map(p => p.getBoundingClientRect());
                const panelOverlap = panels.length === 2 && overlaps(panels[0], panels[1]);
                return {
                    sidebarGpu: document.getElementById('sidebar-gpu-name').textContent,
                    sidebarPill: document.getElementById('sidebar-runtime-pill').textContent,
                    sidebarAuthTitle: document.getElementById('sidebar-auth-title').textContent,
                    sidebarAuthSub: document.getElementById('sidebar-auth-sub').textContent,
                    sidebarAuthDotOn: document.getElementById('sidebar-auth-dot').classList.contains('is-on'),
                    statGpu: document.getElementById('stat-gpu').textContent,
                    statGpuTotal: document.getElementById('stat-gpu-total').textContent,
                    statVram: document.getElementById('stat-vram').textContent,
                    statVramPct: document.getElementById('stat-vram-pct').textContent,
                    quantPill: document.getElementById('stat-model-quant').textContent,
                    quantHidden: document.getElementById('stat-model-quant').hidden,
                    ctxVal: document.getElementById('stat-context-val').textContent,
                    ctxSlots: document.getElementById('stat-context-slots').textContent,
                    slotBarCount: document.querySelectorAll('#stat-slots-bars i').length,
                    speed: document.getElementById('stat-speed').textContent,
                    tokens: document.getElementById('stat-tokens').textContent,
                    requests: document.getElementById('stat-requests').textContent,
                    readyBadge: document.getElementById('step-ready-badge').textContent,
                    callout: document.getElementById('metrics-callout').textContent,
                    livePill: document.getElementById('metrics-live-pill').textContent,
                    gridLines: document.querySelectorAll('#metrics-grid line').length,
                    rangeBtns,
                    hasSegGroup: !!segGroup,
                    metricsHeaderText,
                    countBeforeFilter,
                    countFiltered,
                    visibleLogLines,
                    cardOverlap,
                    panelOverlap,
                    overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                };
            })()""")

            assert live_check["sidebarGpu"] == "Tesla T4"
            assert live_check["sidebarPill"] == "Connected"
            assert live_check["sidebarAuthTitle"] == "Signed in to Colab"
            assert live_check["sidebarAuthSub"] == "dev@example.com"
            assert live_check["sidebarAuthDotOn"] is True
            assert live_check["statGpu"] == "Tesla T4"
            assert "15 GB" in live_check["statGpuTotal"]
            assert "9.6 / 15.0 GB" in live_check["statVram"]
            assert live_check["statVramPct"] == "64%"
            assert live_check["quantHidden"] is False and live_check["quantPill"] == "Q4_K_M"
            assert live_check["ctxVal"] == "131,072"
            assert "2" in live_check["ctxSlots"]
            assert live_check["slotBarCount"] == 2
            assert live_check["speed"] == "14.8"
            assert live_check["tokens"] == "12,847"
            assert live_check["requests"] == "128"
            assert live_check["readyBadge"] == "Active"
            assert live_check["callout"] == "14.8 tok/s"
            assert "Live" in live_check["livePill"]
            assert live_check["gridLines"] >= 5
            assert live_check["rangeBtns"] == 0
            assert live_check["hasSegGroup"] is False
            assert "1m" not in live_check["metricsHeaderText"]
            assert "5m" not in live_check["metricsHeaderText"]
            assert "1h" not in live_check["metricsHeaderText"]
            assert "3" in live_check["countBeforeFilter"]
            assert "1/3" in live_check["countFiltered"] and live_check["visibleLogLines"] == 1
            assert live_check["cardOverlap"] is False
            assert live_check["panelOverlap"] is False
            assert live_check["overflowX"] is False

            # 3. View switching across all 7 nav items + account card + alerts button + hash deep-linking
            nav_check = await eval_js("""(() => {
                const tabs = ['dashboard', 'model', 'session', 'playground', 'connection', 'history', 'settings'];
                const results = {};
                for (const tab of tabs) {
                    document.querySelector(`.nav-item[data-tab="${tab}"]`).click();
                    const visible = Array.from(document.querySelectorAll('section.page'))
                        .filter(s => getComputedStyle(s).display !== 'none')
                        .map(s => s.id);
                    results[tab] = { visible, hash: location.hash };
                }
                document.getElementById('sidebar-auth-card').click();
                const authVisible = Array.from(document.querySelectorAll('section.page'))
                    .filter(s => getComputedStyle(s).display !== 'none').map(s => s.id);
                document.getElementById('topbar-notifs').click();
                const notifVisible = Array.from(document.querySelectorAll('section.page'))
                    .filter(s => getComputedStyle(s).display !== 'none').map(s => s.id);
                document.querySelector('.nav-item[data-tab="dashboard"]').click();
                return { results, authVisible, notifVisible };
            })()""")

            for tab in ("dashboard", "model", "session", "playground", "connection", "history", "settings"):
                assert nav_check["results"][tab]["visible"] == [f"page-{tab}"]
                assert nav_check["results"][tab]["hash"] == f"#{tab}"
            assert nav_check["authVisible"] == ["page-auth"]
            assert nav_check["notifVisible"] == ["page-notifications"]

            # 4. EN light, AR dark (RTL), AR light (RTL) — zero overlap, no icon-only buttons, no overflow
            for lang, theme in (("en", "light"), ("ar", "dark"), ("ar", "light")):
                res = await eval_js(f"""(() => {{
                    applyLanguage({json.dumps(lang)});
                    applyTheme({json.dumps(theme)});
                    const buttonsWithoutLabel = Array.from(document.querySelectorAll('button'))
                        .filter(b => {{
                            const r = b.getBoundingClientRect();
                            return r.width > 0 && r.height > 0 && b.innerText.trim().length === 0;
                        }})
                        .map(b => b.id || b.className);
                    const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                    const cards = Array.from(document.querySelectorAll('.stat-card')).map(c => c.getBoundingClientRect());
                    let cardOverlap = false;
                    for (let i = 0; i < cards.length; i++) {{
                        for (let j = i + 1; j < cards.length; j++) {{
                            if (overlaps(cards[i], cards[j])) cardOverlap = true;
                        }}
                    }}
                    const sidebarRect = document.querySelector('.sidebar').getBoundingClientRect();
                    const brandRect = document.querySelector('.brand').getBoundingClientRect();
                    const topbarRect = document.querySelector('.topbar').getBoundingClientRect();
                    const brandOverlapsTopbar = overlaps(brandRect, topbarRect);
                    const brandInsideSidebar = brandRect.left >= sidebarRect.left - 1 && brandRect.right <= sidebarRect.right + 1;
                    return {{
                        dir: document.documentElement.dir,
                        theme: document.documentElement.dataset.theme,
                        logDir: getComputedStyle(document.querySelector('.log-list')).direction,
                        chartDir: getComputedStyle(document.querySelector('.metrics-chart-wrap')).direction,
                        buttonsWithoutLabel,
                        cardOverlap,
                        brandOverlapsTopbar,
                        brandInsideSidebar,
                        overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                    }};
                }})()""")
                assert res["dir"] == ("rtl" if lang == "ar" else "ltr")
                assert res["theme"] == theme
                assert res["logDir"] == "ltr"
                assert res["chartDir"] == "ltr"
                assert res["buttonsWithoutLabel"] == []
                assert res["cardOverlap"] is False
                assert res["brandOverlapsTopbar"] is False
                assert res["brandInsideSidebar"] is True
                assert res["overflowX"] is False

            # 5. Responsive collapse at 800x900
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 800, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await asyncio.sleep(0.2)
            resp = await eval_js("""(() => {
                applyLanguage('en');
                applyTheme('dark');
                return {
                    overflowX: document.documentElement.scrollWidth > window.innerWidth + 1,
                    sidebarWidth: document.querySelector('.sidebar').getBoundingClientRect().width,
                };
            })()""")
            assert resp["overflowX"] is False
            assert resp["sidebarWidth"] >= 700

            # 6. Hash deep-link on fresh load
            await cdp("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 900, "deviceScaleFactor": 1, "mobile": False})
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/#connection"})
            await asyncio.sleep(0.5)
            deep = await eval_js("""(() => ({
                visible: Array.from(document.querySelectorAll('section.page'))
                    .filter(s => getComputedStyle(s).display !== 'none').map(s => s.id),
                activeTab: document.querySelector('.nav-item.active')?.dataset.tab,
            }))()""")
            assert deep["visible"] == ["page-connection"]
            assert deep["activeTab"] == "connection"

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
