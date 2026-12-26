from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_legal_notice_removed():
    html = (_REPO_ROOT / "frontend" / "index.html").read_text("utf-8")
    js = (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")

    removed_sentence = (
        "is an independent community project, not an official Google product. "
        "For personal, interactive use only — do not sell or share access."
    )
    assert 'id="page-dashboard"' in html
    dashboard_section = html.split('id="page-dashboard"', 1)[1].split("</section>", 1)[0]
    assert removed_sentence not in dashboard_section
    assert "independentNotice" not in dashboard_section
    assert "independentNotice" not in js


def test_copy_logs_button_and_handler_present():
    html = (_REPO_ROOT / "frontend" / "index.html").read_text("utf-8")
    js = (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")

    assert 'id="copy-logs"' in html
    assert 'id="clear-logs"' in html
    copy_idx = html.index('id="copy-logs"')
    clear_idx = html.index('id="clear-logs"')
    assert abs(copy_idx - clear_idx) < 300

    assert "copy-logs" in js
    assert "clipboard.writeText" in js
    assert "notify(" in js
    assert "logsCopied" in js
    assert "logsCopyFailed" in js


def test_render_builds_preserves_build_pill_and_notices_respect_hidden():
    js = (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")
    css = (_REPO_ROOT / "frontend" / "styles.css").read_text("utf-8")

    # Root cause fix: pill.className must preserve build-pill so subsequent refreshState() calls never throw.
    assert "status-pill build-pill " in js
    # Author display:flex rules (.notice, etc.) must not override [hidden].
    assert "[hidden]{display:none!important}" in css or ".notice[hidden]{display:none" in css


def test_frontend_refresh_state_no_null_error_and_live_running_in_chromium():
    import json
    import shutil
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import pytest

    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    state_payload = {
        "auth": {
            "authenticated": True,
            "status": "authenticated",
            "auth_url": None,
            "awaiting_code": False,
            "storage_writable": True,
            "storage_error": None,
            "error": None,
        },
        "session": {
            "status": "running",
            "session_name": "localcolab-1234",
            "gpu": "T4",
            "repo_id": "Qwen/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q4_K_M.gguf",
            "started_at": "2026-12-20T12:00:00Z",
            "last_activity": "2026-12-20T12:05:00Z",
            "error": None,
            "progress": 100,
            "message": "Model is ready.",
            "idle_warning": False,
            "gpu_name": "Tesla T4",
            "vram_total_gb": 15.0,
            "vram_free_gb": 8.0,
            "generation_speed": 24.5,
            "request_count": 3,
            "token_count": 420,
        },
        "settings": {
            "upload_build_to_drive": False,
            "theme": "dark",
            "language": "en",
            "gpu_selection": "AUTO",
            "context_size": "AUTO",
            "parallel_requests": "AUTO",
        },
        "connection": {
            "base_url": "http://127.0.0.1:18769/v1",
            "api_key": None,
            "api_key_configured": True,
            "tunnel_status": "connected",
        },
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [
            {
                "tier": "T4", "arch": "sm75", "downloaded": False, "verified": False,
                "size_bytes": 0, "expected_size_bytes": 188585240, "sha256": "a" * 64,
                "downloading": False, "progress": 0, "error": None,
            },
            {
                "tier": "L4", "arch": "sm89", "downloaded": False, "verified": False,
                "size_bytes": 0, "expected_size_bytes": 179289957, "sha256": "b" * 64,
                "downloading": False, "progress": 0, "error": None,
            },
        ],
        "cli_available": True,
        "ui_auth_required": False,
    }

    # Probe computed display of both empty notice boxes after multiple refreshState() calls.
    probe_js = (
        (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")
        + "\nwindow.addEventListener('load',()=>{setTimeout(async()=>{"
        + "await refreshState();await refreshState();"
        + "const qd=getComputedStyle($('quant-fallback-notice')).display;"
        + "const vd=getComputedStyle($('vram-warning')).display;"
        + "document.body.dataset.probe=JSON.stringify({qd,vd,state:$('stat-state').textContent,"
        + "model:$('active-model').textContent,pill:$('session-pill').className,logs:$('log-list').innerText});"
        + "},150);});"
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                body, ctype = (_REPO_ROOT / "frontend" / "index.html").read_bytes(), "text/html"
            elif path == "/assets/app.js":
                body, ctype = probe_js.encode("utf-8"), "application/javascript"
            elif path == "/assets/styles.css":
                body, ctype = (_REPO_ROOT / "frontend" / "styles.css").read_bytes(), "text/css"
            elif path == "/api/state":
                body, ctype = json.dumps(state_payload).encode("utf-8"), "application/json"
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
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        proc = subprocess.run(
            [chromium, "--headless", "--no-sandbox", "--disable-gpu",
             "--virtual-time-budget=2500", "--dump-dom", f"http://127.0.0.1:{port}/"],
            capture_output=True, text=True, timeout=20, check=True,
        )
    finally:
        server.shutdown()

    import html as html_lib
    import re

    m = re.search(r'data-probe="([^"]+)"', proc.stdout)
    assert m, "probe result missing from rendered DOM"
    probe = json.loads(html_lib.unescape(m.group(1)))
    assert "Cannot set properties of null" not in probe["logs"]
    assert probe["state"] == "Running"
    assert probe["model"] == "Qwen/Qwen3.5-9B-GGUF"
    assert "status-running" in probe["pill"]
    assert probe["qd"] == "none"
    assert probe["vd"] == "none"


def test_connection_tab_has_model_id_and_labeled_copy_buttons():
    import re

    html = (_REPO_ROOT / "frontend" / "index.html").read_text("utf-8")
    js = (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")

    assert 'id="model-id"' in html
    assert 'data-copy="model-id"' in html
    assert "▢" not in html
    copy_buttons = re.findall(r'<button[^>]*class="copy-btn"[^>]*>([^<]*)</button>', html)
    assert len(copy_buttons) >= 4
    assert all(label.strip() == "Copy" for label in copy_buttons)
    assert 'modelId:"MODEL ID"' in js
    assert 'copy:"Copy"' in js
    assert 'copied:"Copied"' in js


def test_single_page_scroll_layout_nav_i18n_and_theme_in_chromium():
    import html as html_lib
    import json
    import re
    import shutil
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import pytest

    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    state_payload = {
        "auth": {"authenticated": False, "status": "signed_out", "storage_writable": True, "storage_error": None},
        "session": {"status": "idle", "progress": 0, "step_progress": {"provision": 0, "build": 0, "model": 0, "tunnel": 0}},
        "settings": {"upload_build_to_drive": False, "theme": "dark", "language": "en", "gpu_selection": "AUTO", "context_size": "AUTO", "parallel_requests": "AUTO"},
        "connection": {"base_url": "http://127.0.0.1:18769/v1", "model_id": None, "api_key": None, "api_key_configured": True, "tunnel_status": "disconnected"},
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [],
        "cli_available": True,
        "ui_auth_required": False,
    }

    probe_js = (
        (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")
        + "\nwindow.addEventListener('load',()=>{setTimeout(()=>{"
        + "const sections=['dashboard','model','session','playground','connection','history','settings','auth','notifications'];"
        + "const initialDisplays=Object.fromEntries(sections.map(s=>[s,getComputedStyle($('page-'+s)).display]));"
        + "const navBtn=document.querySelector('.nav-item[data-tab=\"connection\"]');"
        + "navBtn.click();"
        + "const afterDisplays=Object.fromEntries(sections.map(s=>[s,getComputedStyle($('page-'+s)).display]));"
        + "const afterClickActive=navBtn.classList.contains('active');"
        + "const afterClickTitle=$('page-title').textContent;"
        + "const afterHash=location.hash;"
        + "applyLanguage('ar');"
        + "const arDir=document.documentElement.dir;"
        + "const arTitle=$('page-title').textContent;"
        + "applyLanguage('en');"
        + "applyTheme('light');"
        + "const lightTheme=document.documentElement.dataset.theme;"
        + "applyTheme('dark');"
        + "document.body.dataset.spa=JSON.stringify({initialDisplays,afterDisplays,afterClickActive,afterClickTitle,afterHash,arDir,arTitle,lightTheme});"
        + "},150);});"
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                body, ctype = (_REPO_ROOT / "frontend" / "index.html").read_bytes(), "text/html"
            elif path == "/assets/app.js":
                body, ctype = probe_js.encode("utf-8"), "application/javascript"
            elif path == "/assets/styles.css":
                body, ctype = (_REPO_ROOT / "frontend" / "styles.css").read_bytes(), "text/css"
            elif path == "/api/state":
                body, ctype = json.dumps(state_payload).encode("utf-8"), "application/json"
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
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        proc = subprocess.run(
            [chromium, "--headless", "--no-sandbox", "--disable-gpu",
             "--virtual-time-budget=2500", "--dump-dom", f"http://127.0.0.1:{port}/"],
            capture_output=True, text=True, timeout=20, check=True,
        )
    finally:
        server.shutdown()

    m = re.search(r'data-spa="([^"]+)"', proc.stdout)
    assert m, "spa probe missing"
    spa = json.loads(html_lib.unescape(m.group(1)))
    assert spa["initialDisplays"]["dashboard"] != "none"
    assert all(v == "none" for k, v in spa["initialDisplays"].items() if k != "dashboard"), spa["initialDisplays"]
    assert spa["afterDisplays"]["connection"] != "none"
    assert all(v == "none" for k, v in spa["afterDisplays"].items() if k != "connection"), spa["afterDisplays"]
    assert spa["afterClickActive"] is True
    assert spa["afterClickTitle"] == "Connection"
    assert spa["afterHash"] == "#connection"
    assert spa["arDir"] == "rtl"
    assert spa["arTitle"] == "الاتصال"
    assert spa["lightTheme"] == "light"
