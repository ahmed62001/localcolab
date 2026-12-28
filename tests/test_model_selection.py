from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.services.huggingface import check_vram_warning, select_default_gguf

GiB = 1024 ** 3


def test_select_default_gguf_empty():
    result = select_default_gguf([])
    assert result == {
        "filename": None,
        "q4_k_m_found": False,
        "fallback_reason": "No GGUF files available.",
        "quant": None,
    }


def test_select_default_gguf_prefers_q4_k_m():
    files = [
        {"filename": "model-Q8_0.gguf", "size_bytes": 8 * GiB},
        {"filename": "model-q4_k_m.gguf", "size_bytes": 4 * GiB},
        {"filename": "model-Q4_K_S.gguf", "size_bytes": 3 * GiB},
    ]
    result = select_default_gguf(files)
    assert result["filename"] == "model-q4_k_m.gguf"
    assert result["q4_k_m_found"] is True
    assert result["fallback_reason"] is None
    assert result["quant"] == "Q4_K_M"


def test_select_default_gguf_falls_back_in_order():
    files = [
        {"filename": "model-Q8_0.gguf", "size_bytes": 8 * GiB},
        {"filename": "model-Q5_K_M.gguf", "size_bytes": 5 * GiB},
        {"filename": "model-Q4_K_S.gguf", "size_bytes": 4 * GiB},
    ]
    result = select_default_gguf(files)
    assert result["filename"] == "model-Q4_K_S.gguf"
    assert result["q4_k_m_found"] is False
    assert result["quant"] == "Q4_K_S"
    assert result["fallback_reason"]


def test_select_default_gguf_unknown_quant_falls_back_to_first():
    files = [
        {"filename": "custom-first.gguf", "size_bytes": 2 * GiB},
        {"filename": "custom-second.gguf", "size_bytes": 3 * GiB},
    ]
    result = select_default_gguf(files)
    assert result["filename"] == "custom-first.gguf"
    assert result["q4_k_m_found"] is False
    assert result["quant"] is None
    assert result["fallback_reason"]


def test_check_vram_warning_cases():
    assert check_vram_warning(None, "T4") is None
    assert check_vram_warning(0, "L4") is None
    assert check_vram_warning(int(4 * GiB), "T4") is None
    assert check_vram_warning(int(4 * GiB), "L4") is None
    assert check_vram_warning(int(4 * GiB), "A100") is None
    assert check_vram_warning(int(4 * GiB), "AUTO") is None

    l4_skip_t4 = check_vram_warning(int(15 * GiB), "L4")
    assert l4_skip_t4 is not None
    assert l4_skip_t4["target_vram_gb"] == 24.0
    assert "T4" in l4_skip_t4["message"] and "skipped" in l4_skip_t4["message"]

    t4_warn = check_vram_warning(int(13 * GiB), "T4")
    assert t4_warn is not None
    assert t4_warn["level"] == "warning"
    assert t4_warn["target_vram_gb"] == 15.0
    assert "T4" in t4_warn["message"]

    l4_warn = check_vram_warning(int(20 * GiB), "L4")
    assert l4_warn is not None
    assert l4_warn["level"] == "warning"
    assert l4_warn["target_vram_gb"] == 24.0
    assert "L4" in l4_warn["message"]

    a100_skip_lower = check_vram_warning(int(20 * GiB), "A100")
    assert a100_skip_lower is not None
    assert a100_skip_lower["target_vram_gb"] == 40.0
    assert "L4" in a100_skip_lower["message"] and "T4" in a100_skip_lower["message"]

    auto_t4 = check_vram_warning(int(13 * GiB), "AUTO")
    assert auto_t4 is not None
    assert "T4" in auto_t4["message"]
    assert "L4" in auto_t4["message"]
    assert "A100" in auto_t4["message"]
    assert auto_t4["target_vram_gb"] == 24.0

    auto_a100_only = check_vram_warning(int(20 * GiB), "AUTO")
    assert auto_a100_only is not None
    assert "A100" in auto_a100_only["message"]
    assert "L4" in auto_a100_only["message"]
    assert "T4" in auto_a100_only["message"]
    assert auto_a100_only["target_vram_gb"] == 40.0

    auto_all = check_vram_warning(int(34 * GiB), "AUTO")
    assert auto_all is not None
    assert "A100" in auto_all["message"]
    assert "exceeds" in auto_all["message"]


def test_hf_files_endpoint_includes_recommended():
    class FakeHF:
        async def list_gguf_files(self, repo_id: str):
            return [
                {"filename": "model-Q8_0.gguf", "size_bytes": 8 * GiB},
                {"filename": "model-Q4_K_M.gguf", "size_bytes": 4 * GiB},
                {"filename": "model-unknown.gguf", "size_bytes": None},
            ]

    app.state.hf = FakeHF()
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.get("/api/hf/models/owner/model/files")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["repo_id"] == "owner/model"
    assert len(payload["files"]) == 3
    by_name = {item["filename"]: item["size_bytes"] for item in payload["files"]}
    assert by_name == {
        "model-Q8_0.gguf": 8 * GiB,
        "model-Q4_K_M.gguf": 4 * GiB,
        "model-unknown.gguf": None,
    }
    assert payload["recommended"]["filename"] == "model-Q4_K_M.gguf"
    assert payload["recommended"]["q4_k_m_found"] is True
    assert payload["recommended"]["quant"] == "Q4_K_M"
    assert payload["vision"] is False
    assert payload["mmproj"] is None
    assert payload["mmproj_filename"] is None
    assert payload["mmproj_size_bytes"] is None


def test_hf_files_endpoint_returns_vision_metadata_and_selected_filename():
    from app.services.huggingface import build_repo_model_info

    class FakeVisionHF:
        async def inspect_repo_files(self, repo_id: str, selected_filename: str | None = None):
            return build_repo_model_info(
                repo_id,
                [
                    {"filename": "model-Q4_K_M.gguf", "size_bytes": 4 * GiB},
                    {"filename": "model-Q8_0.gguf", "size_bytes": 8 * GiB},
                    {"filename": "mmproj-Q4_0.gguf", "size_bytes": 400 * 1024**2},
                    {"filename": "mmproj-Q8_0.gguf", "size_bytes": 650 * 1024**2},
                ],
                selected_filename=selected_filename,
            )

    app.state.hf = FakeVisionHF()
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.get("/api/hf/models/owner/vl-model/files")
    assert resp.status_code == 200
    body = resp.json()
    assert body["vision"] is True
    assert body["mmproj_filename"] == "mmproj-Q4_0.gguf"
    assert body["mmproj_size_bytes"] == 400 * 1024**2
    assert len(body["files"]) == 2
    assert len(body["mmproj_files"]) == 2

    resp_q8 = client.get("/api/hf/models/owner/vl-model/files?filename=model-Q8_0.gguf")
    assert resp_q8.status_code == 200
    assert resp_q8.json()["mmproj_filename"] == "mmproj-Q8_0.gguf"


def test_file_selector_renders_sizes_preserves_auto_select_and_handles_missing_size():
    import html as html_lib
    import json
    import re
    import shutil
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathlib import Path

    import pytest

    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("chromium not installed")

    repo_root = Path(__file__).resolve().parents[1]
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
            "status": "idle",
            "session_name": None,
            "gpu": None,
            "repo_id": None,
            "filename": None,
            "started_at": None,
            "last_activity": None,
            "error": None,
            "progress": 0,
            "message": "",
            "idle_warning": False,
            "gpu_name": None,
            "vram_total_gb": None,
            "vram_free_gb": None,
            "generation_speed": None,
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
        },
        "connection": {
            "base_url": "http://127.0.0.1:18769/v1",
            "api_key": None,
            "api_key_configured": True,
            "tunnel_status": "disconnected",
        },
        "cache": {"build_cached": False, "build_cache_bytes": 0},
        "builds": [],
        "cli_available": True,
        "ui_auth_required": False,
    }
    files_payload = {
        "repo_id": "org/model",
        "files": [
            {"filename": "model-Q4_K_M.gguf", "size_bytes": int(5.68 * GiB)},
            {"filename": "model-Q2_K.gguf", "size_bytes": 512 * 1024**2},
            {"filename": "model-Q8_0.gguf", "size_bytes": 16 * GiB},
            {"filename": "model-unknown.gguf", "size_bytes": None},
        ],
        "recommended": {
            "filename": "model-Q4_K_M.gguf",
            "q4_k_m_found": True,
            "fallback_reason": None,
            "quant": "Q4_K_M",
        },
    }

    probe_js = (
        (repo_root / "frontend" / "app.js").read_text("utf-8")
        + "\nwindow.addEventListener('load',()=>{setTimeout(async()=>{"
        + "$('repo-id').value='org/model';"
        + "await loadFiles(true);"
        + "const select=$('model-file');"
        + "const initialValue=select.value;"
        + "const options=Array.from(select.options).map(o=>({value:o.value,text:o.textContent}));"
        + "await refreshState();"
        + "const valueAfterRefresh=select.value;"
        + "select.value='model-Q8_0.gguf';"
        + "select.dispatchEvent(new Event('change'));"
        + "const warnHidden=$('vram-warning').hidden;"
        + "const warnText=$('vram-warning-text').textContent;"
        + "document.body.dataset.probe=JSON.stringify({initialValue,valueAfterRefresh,options,warnHidden,warnText});"
        + "},150);});"
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                body, ctype = (repo_root / "frontend" / "index.html").read_bytes(), "text/html"
            elif path == "/assets/app.js":
                body, ctype = probe_js.encode("utf-8"), "application/javascript"
            elif path == "/assets/styles.css":
                body, ctype = (repo_root / "frontend" / "styles.css").read_bytes(), "text/css"
            elif path == "/api/state":
                body, ctype = json.dumps(state_payload).encode("utf-8"), "application/json"
            elif path == "/api/hf/models/org%2Fmodel/files":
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

    m = re.search(r'data-probe="([^"]+)"', proc.stdout)
    assert m, "probe result missing from rendered DOM"
    probe = json.loads(html_lib.unescape(m.group(1)))

    by_value = {opt["value"]: opt["text"] for opt in probe["options"]}
    assert by_value["model-Q4_K_M.gguf"] == "model-Q4_K_M.gguf · 5.68 GB"
    assert by_value["model-Q2_K.gguf"] == "model-Q2_K.gguf · 512.0 MB"
    assert by_value["model-unknown.gguf"] == "model-unknown.gguf"
    assert probe["initialValue"] == "model-Q4_K_M.gguf"
    assert probe["valueAfterRefresh"] == "model-Q4_K_M.gguf"
    assert probe["warnHidden"] is False
    assert probe["warnText"].strip() != ""
