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
    assert check_vram_warning(int(4 * GiB), "AUTO") is None
    assert check_vram_warning(int(15 * GiB), "L4") is None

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

    auto_t4 = check_vram_warning(int(13 * GiB), "AUTO")
    assert auto_t4 is not None
    assert "T4" in auto_t4["message"]
    assert "L4" in auto_t4["message"]
    assert auto_t4["target_vram_gb"] == 15.0

    auto_both = check_vram_warning(int(20 * GiB), "AUTO")
    assert auto_both is not None
    assert "T4" in auto_both["message"]
    assert "L4" in auto_both["message"]
    assert auto_both["target_vram_gb"] == 24.0


def test_hf_files_endpoint_includes_recommended():
    class FakeHF:
        async def list_gguf_files(self, repo_id: str):
            return [
                {"filename": "model-Q8_0.gguf", "size_bytes": 8 * GiB},
                {"filename": "model-Q4_K_M.gguf", "size_bytes": 4 * GiB},
            ]

    app.state.hf = FakeHF()
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.get("/api/hf/models/owner/model/files")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["repo_id"] == "owner/model"
    assert len(payload["files"]) == 2
    assert payload["recommended"]["filename"] == "model-Q4_K_M.gguf"
    assert payload["recommended"]["q4_k_m_found"] is True
    assert payload["recommended"]["quant"] == "Q4_K_M"
