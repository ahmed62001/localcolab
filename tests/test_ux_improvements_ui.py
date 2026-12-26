from __future__ import annotations

import asyncio
import json
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import websockets
from fastapi.testclient import TestClient

from app.core.events import EventBus
from app.core.state import StateStore
from app.main import app

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_static_assets_have_no_cache_and_versioned_urls(tmp_path):
    app.state.store = StateStore(tmp_path / "state.json")
    app.state.events = EventBus()
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    for asset_path in ("/", "/assets/styles.css", "/assets/app.js"):
        resp = client.get(asset_path)
        assert resp.status_code == 200
        assert resp.headers.get("cache-control") == "no-cache", f"{asset_path} missing Cache-Control: no-cache"

    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    assert state_resp.headers.get("cache-control") == "no-store"

    html = (_REPO_ROOT / "frontend" / "index.html").read_text("utf-8")
    assert re.search(r'/assets/styles\.css\?v=[^"\'\s]+', html), "styles.css must be versioned"
    assert re.search(r'/assets/app\.js\?v=[^"\'\s]+', html), "app.js must be versioned"
    assert re.search(r"\sstyle\s*=", html) is None, "inline style attributes violate strict style-src 'self' CSP"


def test_ux_improvements_presets_recs_metrics_idle_i18n_theme_in_chromium():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    now = datetime.now(timezone.utc)
    state_payload = {
        "auth": {
            "authenticated": True,
            "status": "authenticated",
            "storage_writable": True,
            "storage_error": None,
        },
        "session": {
            "status": "running",
            "session_name": "localcolab-ux",
            "gpu": "T4",
            "gpu_name": "Tesla T4",
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "started_at": (now - timedelta(minutes=30)).isoformat(),
            "last_activity": (now - timedelta(minutes=29)).isoformat(),
            "progress": 100,
            "step_progress": {"provision": 100, "build": 100, "model": 100, "tunnel": 100},
            "message": "Model is ready.",
            "idle_warning": True,
            "idle_auto_stop_deadline": (now + timedelta(seconds=90)).isoformat(),
            "idle_auto_stop_countdown_seconds": 90,
            "vram_total_gb": 15.0,
            "vram_free_gb": 8.0,
            "generation_speed": 26.4,
            "request_count": 5,
            "token_count": 12000,
            "last_prompt_tokens": 10000,
            "last_cached_tokens": 9000,
            "total_cached_tokens": 18000,
            "last_cache_reported": True,
        },
        "settings": {
            "upload_build_to_drive": False,
            "theme": "dark",
            "language": "en",
            "gpu_selection": "T4",
            "context_size": "AUTO",
            "parallel_requests": "AUTO",
            "usage_preset": "agent",
            "prompt_caching": True,
            "idle_auto_stop_enabled": True,
            "idle_auto_stop_minutes": 30,
        },
        "connection": {
            "base_url": "http://127.0.0.1:8765/v1",
            "model_id": "Qwen3.5-9B-GGUF",
            "api_key": None,
            "api_key_configured": True,
            "tunnel_status": "connected",
        },
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [],
        "cli_available": True,
        "ui_auth_required": False,
    }

    recs_payload_t4 = {
        "requested_tier": "T4",
        "effective_tier": "T4",
        "vram_gb": 15.0,
        "verified_date": "2026-12-22",
        "items": [
            {
                "name": "Qwen3.5 9B",
                "repo_id": "unsloth/Qwen3.5-9B-GGUF",
                "filename": "Qwen3.5-9B-Q4_K_M.gguf",
                "quant": "Q4_K_M",
                "size_bytes": 5680522464,
                "size_gb": 5.29,
                "vram_headroom_gb": 8.21,
                "expected_context": 262144,
                "expected_parallel": 4,
                "expected_per_slot_context": 65536,
            },
            {
                "name": "Qwen2.5 Coder 7B",
                "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
                "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
                "quant": "Q4_K_M",
                "size_bytes": 4683073536,
                "size_gb": 4.36,
                "vram_headroom_gb": 9.14,
                "expected_context": 131072,
                "expected_parallel": 2,
                "expected_per_slot_context": 65536,
            },
        ],
    }

    files_payload = {
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "files": [{"filename": "Qwen3.5-9B-Q4_K_M.gguf", "size_bytes": 5680522464}],
        "recommended": {"filename": "Qwen3.5-9B-Q4_K_M.gguf", "q4_k_m_found": True},
    }

    rec_mode = {"value": "normal"}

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
                body, ctype = (_REPO_ROOT / "frontend" / "index.html").read_bytes(), "text/html"
            elif path == "/assets/app.js":
                body, ctype = (_REPO_ROOT / "frontend" / "app.js").read_bytes(), "application/javascript"
            elif path == "/assets/styles.css":
                body, ctype = (_REPO_ROOT / "frontend" / "styles.css").read_bytes(), "text/css"
            elif path == "/api/state":
                body, ctype = json.dumps(state_payload).encode("utf-8"), "application/json"
            elif path == "/api/recommendations":
                if rec_mode["value"] == "error":
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"detail":"Recommendation service unavailable"}')
                    return
                if "gpu=L4" in query:
                    empty_payload = {**recs_payload_t4, "requested_tier": "L4", "effective_tier": "L4", "vram_gb": 24.0, "items": []}
                    body, ctype = json.dumps(empty_payload).encode("utf-8"), "application/json"
                else:
                    body, ctype = json.dumps(recs_payload_t4).encode("utf-8"), "application/json"
            elif path.startswith("/api/hf/models/"):
                body, ctype = json.dumps(files_payload).encode("utf-8"), "application/json"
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
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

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
            await cdp("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
            await asyncio.sleep(1.0)

            initial = await eval_js("""(() => {
                const dashMetrics = {
                    speed: document.getElementById('stat-speed').textContent,
                    promptCache: document.getElementById('stat-prompt-cache').textContent,
                    cachedTotal: document.getElementById('stat-cached-total').textContent,
                    elapsed: document.getElementById('detail-elapsed').textContent,
                    cost: document.getElementById('detail-cost-estimate').textContent,
                    costNote: document.getElementById('detail-cost-note').textContent,
                };
                const countdown = {
                    hidden: document.getElementById('idle-warning').hidden,
                    pillHidden: document.getElementById('idle-countdown-pill').hidden,
                    pillText: document.getElementById('idle-countdown-pill').textContent,
                    title: document.getElementById('idle-warning-title').textContent,
                };
                const themeBtnText = document.getElementById('theme-toggle').textContent;
                const themeSwitchOn = document.getElementById('theme-toggle-switch').classList.contains('is-on');
                const langBtnText = document.getElementById('lang-toggle').textContent;
                const enSegActive = document.querySelector('#lang-toggle [data-lang-seg="en"]').classList.contains('is-active');
                document.querySelector('.nav-item[data-tab="model"]').click();
                const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                const recCards = Array.from(document.querySelectorAll('.rec-card'));
                const recRects = recCards.map(el => el.getBoundingClientRect());
                const recOverlap = recRects.length >= 2 && overlaps(recRects[0], recRects[1]);
                const presetCards = Array.from(document.querySelectorAll('.preset-card'));
                const pRects = presetCards.map(el => el.getBoundingClientRect());
                const pcInput = document.getElementById('prompt-caching');
                const pcToggle = document.querySelector('.option-toggle-row .toggle');
                const pcRow = document.querySelector('.option-toggle-row');
                const pcState = document.getElementById('prompt-caching-state');
                const optHeights = Array.from(document.querySelectorAll('.option-row')).map(r => r.getBoundingClientRect().height);
                const agentPill = presetCards[0].querySelector('.preset-state-pill');
                const chatPill = presetCards[1].querySelector('.preset-state-pill');
                return {
                    recCount: recCards.length,
                    recWidths: recRects.map(r => r.width),
                    recHeights: recRects.map(r => r.height),
                    recOverlap,
                    recTexts: recCards.map(el => el.innerText),
                    presetCount: presetCards.length,
                    presetTopDiff: Math.abs(pRects[0].top - pRects[1].top),
                    presetOverlap: overlaps(pRects[0], pRects[1]),
                    agentPressed: presetCards[0].getAttribute('aria-pressed'),
                    chatPressed: presetCards[1].getAttribute('aria-pressed'),
                    agentBg: getComputedStyle(presetCards[0]).backgroundColor,
                    chatBg: getComputedStyle(presetCards[1]).backgroundColor,
                    agentBorder: getComputedStyle(presetCards[0]).borderColor,
                    chatBorder: getComputedStyle(presetCards[1]).borderColor,
                    agentPillDisplay: getComputedStyle(agentPill).display,
                    chatPillDisplay: getComputedStyle(chatPill).display,
                    pcInputStyle: {
                        opacity: getComputedStyle(pcInput).opacity,
                        width: pcInput.getBoundingClientRect().width,
                        height: pcInput.getBoundingClientRect().height,
                    },
                    pcToggleRect: (() => {
                        const r = pcToggle.getBoundingClientRect();
                        return { width: r.width, height: r.height };
                    })(),
                    pcRowHeight: pcRow.getBoundingClientRect().height,
                    pcStateText: pcState.textContent,
                    optHeights,
                    themeBtnText,
                    themeSwitchOn,
                    langBtnText,
                    enSegActive,
                    metrics: dashMetrics,
                    countdown,
                };
            })()""")

            assert initial["recCount"] == 2
            assert all(w > 150 for w in initial["recWidths"])
            assert all(h > 70 for h in initial["recHeights"])
            assert initial["recOverlap"] is False
            assert "Use this model" in initial["recTexts"][0]
            assert "Q4_K_M" in initial["recTexts"][0] and "5.29 GB" in initial["recTexts"][0]

            assert initial["presetCount"] == 2
            assert initial["presetTopDiff"] < 5
            assert initial["presetOverlap"] is False
            assert initial["agentPressed"] == "true" and initial["chatPressed"] == "false"
            assert initial["agentBg"] != initial["chatBg"]
            assert initial["agentBorder"] != initial["chatBorder"]
            assert initial["agentPillDisplay"] != "none" and initial["chatPillDisplay"] == "none"

            assert initial["pcInputStyle"]["opacity"] == "0"
            assert initial["pcInputStyle"]["width"] <= 2 and initial["pcInputStyle"]["height"] <= 2
            assert 30 <= initial["pcToggleRect"]["width"] <= 50
            assert 16 <= initial["pcToggleRect"]["height"] <= 28
            assert 30 <= initial["pcRowHeight"] <= 90
            assert initial["pcStateText"] == "On"
            assert "Dark" in initial["themeBtnText"] and initial["themeSwitchOn"] is True
            assert "EN" in initial["langBtnText"] and "عربي" in initial["langBtnText"] and initial["enSegActive"] is True

            assert initial["metrics"]["speed"] == "26.4"
            assert "10,000" in initial["metrics"]["promptCache"] and "9,000" in initial["metrics"]["promptCache"] and "90%" in initial["metrics"]["promptCache"]
            assert "18,000" in initial["metrics"]["cachedTotal"]
            assert initial["metrics"]["elapsed"] != "—"
            assert "CU" in initial["metrics"]["cost"] and "rough est." in initial["metrics"]["cost"].lower()
            assert "does not report exact" in initial["metrics"]["costNote"].lower()
            assert initial["countdown"]["hidden"] is False
            assert initial["countdown"]["pillHidden"] is False
            assert ":" in initial["countdown"]["pillText"]

            # Preset click + manual edit -> Customized + toggle Off/On
            preset_ux = await eval_js("""(() => {
                document.querySelector('[data-preset="chat"]').click();
                const chatPar = document.getElementById('parallel-requests').value;
                const chatCustomHidden = document.getElementById('preset-custom-badge').hidden;
                const chatPressed = document.querySelector('[data-preset="chat"]').getAttribute('aria-pressed');
                document.getElementById('context-size').value = '64k';
                document.getElementById('context-size').dispatchEvent(new Event('change'));
                const manualCustomHidden = document.getElementById('preset-custom-badge').hidden;
                document.getElementById('prompt-caching').click();
                const offState = document.getElementById('prompt-caching-state').textContent;
                document.getElementById('prompt-caching').click();
                const onState = document.getElementById('prompt-caching-state').textContent;
                return { chatPar, chatCustomHidden, chatPressed, manualCustomHidden, offState, onState };
            })()""")
            assert preset_ux["chatPar"] == "4"
            assert preset_ux["chatCustomHidden"] is True
            assert preset_ux["chatPressed"] == "true"
            assert preset_ux["manualCustomHidden"] is False
            assert preset_ux["offState"] == "Off" and preset_ux["onState"] == "On"

            # Recommendation click fills repo + file, highlights fields, marks card selected
            rec_click = await eval_js("""(async () => {
                document.querySelector('.rec-card').click();
                await new Promise(r => setTimeout(r, 150));
                const card = document.querySelector('.rec-card');
                return {
                    filledRepo: document.getElementById('repo-id').value,
                    filledFile: document.getElementById('model-file').value,
                    cardSelected: card.classList.contains('is-selected'),
                    repoHighlighted: document.getElementById('repo-id').classList.contains('field-highlight'),
                    fileHighlighted: document.getElementById('model-file').classList.contains('field-highlight'),
                };
            })()""")
            assert rec_click["filledRepo"] == "unsloth/Qwen3.5-9B-GGUF"
            assert rec_click["filledFile"] == "Qwen3.5-9B-Q4_K_M.gguf"
            assert rec_click["cardSelected"] is True
            assert rec_click["repoHighlighted"] is True and rec_click["fileHighlighted"] is True

            # Empty recommendation state renders visible message
            empty_res = await eval_js("""(async () => {
                await loadRecommendations('L4');
                const stateEl = document.querySelector('#rec-list .rec-state');
                return {
                    exists: !!stateEl,
                    height: stateEl ? stateEl.getBoundingClientRect().height : 0,
                    text: stateEl ? stateEl.textContent : '',
                };
            })()""")
            assert empty_res["exists"] and empty_res["height"] > 20
            assert "No curated models fit" in empty_res["text"]

            # Error recommendation state renders visible alert + retry recovers cards
            rec_mode["value"] = "error"
            err_res = await eval_js("""(async () => {
                await loadRecommendations('T4');
                const errEl = document.querySelector('#rec-list .rec-state-error');
                const retryBtn = document.getElementById('retry-recs');
                return {
                    exists: !!errEl,
                    hasRetry: !!retryBtn,
                    text: errEl ? errEl.textContent : '',
                };
            })()""")
            assert err_res["exists"] and err_res["hasRetry"]
            assert "Could not load" in err_res["text"]

            rec_mode["value"] = "normal"
            recovered_count = await eval_js("""(async () => {
                document.getElementById('retry-recs').click();
                await new Promise(r => setTimeout(r, 150));
                return document.querySelectorAll('.rec-card').length;
            })()""")
            assert recovered_count == 2

            # Arabic/RTL + Light theme + overlap checks
            rtl_light = await eval_js("""(() => {
                document.getElementById('lang-toggle').click();
                document.getElementById('theme-toggle').click();
                const overlaps = (a, b) => !(a.right <= b.left + 1 || b.right <= a.left + 1 || a.bottom <= b.top + 1 || b.bottom <= a.top + 1);
                const recs = Array.from(document.querySelectorAll('.rec-card')).map(e => e.getBoundingClientRect());
                const presets = Array.from(document.querySelectorAll('.preset-card')).map(e => e.getBoundingClientRect());
                const opts = Array.from(document.querySelectorAll('.option-row')).map(e => e.getBoundingClientRect());
                let optOverlap = false;
                for (let i = 0; i < opts.length - 1; i++) {
                    if (overlaps(opts[i], opts[i + 1])) optOverlap = true;
                }
                document.querySelector('.nav-item[data-tab="dashboard"]').click();
                const bannerBody = document.querySelector('.idle-banner-body').getBoundingClientRect();
                const bannerPill = document.getElementById('idle-countdown-pill').getBoundingClientRect();
                return {
                    dir: document.documentElement.dir,
                    theme: document.documentElement.dataset.theme,
                    themeBtnText: document.getElementById('theme-toggle').textContent,
                    themeSwitchOn: document.getElementById('theme-toggle-switch').classList.contains('is-on'),
                    langBtnText: document.getElementById('lang-toggle').textContent,
                    arSegActive: document.querySelector('#lang-toggle [data-lang-seg="ar"]').classList.contains('is-active'),
                    arPreset: document.querySelector('[data-preset="agent"] b').textContent,
                    arCostLabel: document.querySelector('[data-i18n="estComputeUnits"]').textContent,
                    arIdleTitle: document.getElementById('idle-warning-title').textContent,
                    arRecCta: document.querySelector('.rec-card-cta span:first-child').textContent,
                    arToggleState: document.getElementById('prompt-caching-state').textContent,
                    recOverlap: recs.length >= 2 && overlaps(recs[0], recs[1]),
                    presetOverlap: presets.length >= 2 && overlaps(presets[0], presets[1]),
                    optOverlap,
                    bannerOverlap: overlaps(bannerBody, bannerPill),
                    logs: document.getElementById('log-list').innerText,
                };
            })()""")

            assert rtl_light["dir"] == "rtl"
            assert rtl_light["theme"] == "light"
            assert "فاتح" in rtl_light["themeBtnText"] and rtl_light["themeSwitchOn"] is False
            assert "EN" in rtl_light["langBtnText"] and "عربي" in rtl_light["langBtnText"] and rtl_light["arSegActive"] is True
            assert "وكيل" in rtl_light["arPreset"]
            assert "وحدات" in rtl_light["arCostLabel"]
            assert "عدّ تنازلي" in rtl_light["arIdleTitle"]
            assert rtl_light["arRecCta"] in ("محدد", "استخدام هذا النموذج")
            assert rtl_light["arToggleState"] == "مفعّل"
            assert rtl_light["recOverlap"] is False
            assert rtl_light["presetOverlap"] is False
            assert rtl_light["optOverlap"] is False
            assert rtl_light["bannerOverlap"] is False
            assert "Cannot set properties of null" not in rtl_light["logs"]

            assert console_errors == [], f"Console errors: {console_errors}"
            assert js_exceptions == [], f"JS exceptions: {js_exceptions}"
            unexpected_log_errors = [
                e for e in log_errors
                if "/api/events" not in e and "status of 500 (Internal Server Error)" not in e
            ]
            assert unexpected_log_errors == [], f"Browser log errors (e.g. CSP): {unexpected_log_errors}"

    try:
        asyncio.run(run_checks())
    finally:
        chrome.terminate()
        chrome.wait(timeout=5)
        server.shutdown()
