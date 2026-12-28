from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.events import EventBus
from app.core.security import validate_gguf_file, validate_repo_id
from app.core.state import StateStore
from app.main import app
from app.services.recommendations import (
    CURATED_MODELS,
    RECOMMENDATIONS_VERIFIED_DATE,
    estimate_model_fit,
    get_recommendations_for_tier,
)

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"


def test_curated_catalog_identifiers_and_sizes_are_valid():
    assert RECOMMENDATIONS_VERIFIED_DATE == "2026-12-22"
    assert len(CURATED_MODELS) >= 6
    for entry in CURATED_MODELS:
        assert validate_repo_id(entry["repo_id"]) == entry["repo_id"]
        assert validate_gguf_file(entry["filename"]) == entry["filename"]
        assert entry["size_bytes"] > 0
        assert entry["quant"]


def test_t4_excludes_oversized_models_and_l4_includes_them():
    t4 = get_recommendations_for_tier("T4")
    l4 = get_recommendations_for_tier("L4")

    assert t4["effective_tier"] == "T4"
    assert t4["vram_gb"] == 15.0
    t4_repos = {item["repo_id"] for item in t4["items"]}
    assert "unsloth/Qwen3.5-9B-GGUF" in t4_repos
    assert "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF" in t4_repos
    assert "unsloth/Qwen3.5-27B-GGUF" not in t4_repos
    assert "unsloth/Qwen3-30B-A3B-GGUF" not in t4_repos
    assert "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF" not in t4_repos
    for item in t4["items"]:
        assert item["vram_headroom_gb"] > 0
        assert item["expected_context"] >= 16384

    assert l4["effective_tier"] == "L4"
    assert l4["vram_gb"] == 24.0
    l4_repos = {item["repo_id"] for item in l4["items"]}
    assert "unsloth/Qwen3.5-27B-GGUF" in l4_repos
    assert "unsloth/Qwen3-30B-A3B-GGUF" in l4_repos
    assert "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF" in l4_repos


def test_oversized_custom_model_excluded_from_tier():
    huge_for_l4 = {
        "name": "Huge 40B",
        "repo_id": "owner/huge-40b-gguf",
        "filename": "huge-40b-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": int(23.0 * (1024 ** 3)),
        "layers": 64,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "native_context": 131072,
    }
    tight_for_t4 = {
        "name": "Tight 14B",
        "repo_id": "owner/tight-14b-gguf",
        "filename": "tight-14b-Q8_0.gguf",
        "quant": "Q8_0",
        "size_bytes": int(13.2 * (1024 ** 3)),
        "layers": 48,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "native_context": 131072,
    }
    assert estimate_model_fit(huge_for_l4, 24.0) is None
    assert estimate_model_fit(tight_for_t4, 15.0) is None
    res = get_recommendations_for_tier("T4", catalog=[huge_for_l4, tight_for_t4])
    assert res["items"] == []


def test_fit_math_matches_bootstrap_template_dynamic_sizing():
    ns: dict = {}
    tpl = TEMPLATE_PATH.read_text("utf-8").replace("__CONFIG_JSON__", repr(json.dumps({})))
    exec(compile(tpl, str(TEMPLATE_PATH), "exec"), ns)

    qwen35_9b = next(m for m in CURATED_MODELS if m["repo_id"] == "unsloth/Qwen3.5-9B-GGUF")
    fit_t4 = estimate_model_fit(qwen35_9b, 15.0)
    assert fit_t4 is not None

    meta = {
        "layers": qwen35_9b["layers"],
        "kv_heads": qwen35_9b["kv_heads"],
        "k_head_dim": qwen35_9b["k_head_dim"],
        "v_head_dim": qwen35_9b["v_head_dim"],
        "full_attention_interval": qwen35_9b["full_attention_interval"],
    }
    kv_bpt, is_hybrid = ns["kv_bytes_per_token_from_metadata"](meta, kv_cache_type="q8_0")
    assert is_hybrid is True
    assert fit_t4["kv_bytes_per_token"] == round(kv_bpt, 1)

    mmproj_gb = (qwen35_9b.get("mmproj_size_bytes") or 0) / (1024 ** 3)
    budget_gb = 15.0 - (qwen35_9b["size_bytes"] / (1024 ** 3)) - mmproj_gb - ns["COMPUTE_BUFFER_GB"] - ns["SAFETY_MARGIN_GB"]
    expected_ctx = ns["round_down_context"](int((budget_gb * (1024 ** 3)) // kv_bpt), native_context=qwen35_9b["native_context"])
    expected_par = ns["select_auto_parallel"](expected_ctx)
    assert fit_t4["vram_headroom_gb"] == round(budget_gb, 2)
    assert fit_t4["mmproj_gb"] == round(mmproj_gb, 2)
    assert fit_t4["expected_context"] == expected_ctx
    assert fit_t4["expected_parallel"] == expected_par


def test_auto_uses_t4_baseline_unless_higher_tier_allocated():
    auto_idle = get_recommendations_for_tier("AUTO")
    assert auto_idle["effective_tier"] == "T4"
    auto_l4 = get_recommendations_for_tier("AUTO", allocated_gpu="L4")
    assert auto_l4["effective_tier"] == "L4"
    auto_a100 = get_recommendations_for_tier("AUTO", allocated_gpu="A100")
    assert auto_a100["effective_tier"] == "A100"
    assert auto_a100["vram_gb"] == 40.0
    a100_explicit = get_recommendations_for_tier("A100")
    assert a100_explicit["effective_tier"] == "A100"
    assert a100_explicit["vram_gb"] == 40.0
    assert all(item["fits_a100"] is True for item in a100_explicit["items"])


def test_recommendations_endpoint(tmp_path):
    app.state.store = StateStore(tmp_path / "state.json")
    app.state.events = EventBus()
    app.state.admin_token = ""
    app.state.require_ui_auth = False
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    r_default = client.get("/api/recommendations")
    assert r_default.status_code == 200
    body = r_default.json()
    assert body["verified_date"] == "2026-12-22"
    assert body["effective_tier"] == "T4"
    assert len(body["items"]) >= 4

    r_l4 = client.get("/api/recommendations?gpu=L4")
    assert r_l4.status_code == 200
    assert r_l4.json()["effective_tier"] == "L4"

    r_a100 = client.get("/api/recommendations?gpu=A100")
    assert r_a100.status_code == 200
    assert r_a100.json()["effective_tier"] == "A100"
    assert r_a100.json()["vram_gb"] == 40.0

    # Active L4 session overrides AUTO selection
    app.state.store.replace_session({"status": "running", "gpu": "L4"})
    r_auto_l4 = client.get("/api/recommendations")
    assert r_auto_l4.status_code == 200
    assert r_auto_l4.json()["effective_tier"] == "L4"

    r_bad = client.get("/api/recommendations?gpu=H100")
    assert r_bad.status_code == 400


def test_extended_catalog_has_verified_metadata_and_oversized_entries():
    assert len(CURATED_MODELS) == 14
    t4 = get_recommendations_for_tier("T4")
    l4 = get_recommendations_for_tier("L4")

    assert len(t4["catalog"]) == 14
    assert len(l4["catalog"]) == 14

    by_repo_t4 = {item["repo_id"]: item for item in t4["catalog"]}
    by_repo_l4 = {item["repo_id"]: item for item in l4["catalog"]}

    assert "vision" in by_repo_t4["unsloth/gemma-3-4b-it-GGUF"]["categories"]
    assert "small" in by_repo_t4["unsloth/gemma-3-4b-it-GGUF"]["categories"]
    assert "small" in by_repo_t4["Qwen/Qwen2.5-3B-Instruct-GGUF"]["categories"]

    mistral_small = "unsloth/Mistral-Small-24B-Instruct-2501-GGUF"
    assert mistral_small not in {item["repo_id"] for item in t4["items"]}
    assert by_repo_t4[mistral_small]["fits_gpu"] is False
    assert by_repo_t4[mistral_small]["fits_t4"] is False
    assert by_repo_t4[mistral_small]["fits_l4"] is True
    assert by_repo_l4[mistral_small]["fits_gpu"] is True
    assert mistral_small in {item["repo_id"] for item in l4["items"]}

    for item in t4["catalog"]:
        assert item["family"]
        assert item["badge"]
        assert item["description"]
        assert item["categories"]
        assert item["size_bytes"] > 0
        assert item["size_gb"] > 0
        assert "fits_gpu" in item
        assert "fits_t4" in item and "fits_l4" in item


def test_recommendations_expose_verified_mmproj_metadata_strictly():
    t4 = get_recommendations_for_tier("T4")
    by_repo = {item["repo_id"]: item for item in t4["catalog"]}

    expected_vision = {
        "unsloth/Qwen3.5-9B-GGUF": ("mmproj-F16.gguf", 918166080),
        "unsloth/gemma-3-4b-it-GGUF": ("mmproj-BF16.gguf", 851251328),
        "unsloth/Qwen3.5-27B-GGUF": ("mmproj-F16.gguf", 927607040),
    }
    vision_repos = {repo for repo, item in by_repo.items() if item["vision"] is True}
    assert vision_repos == set(expected_vision.keys())

    for repo_id, (mmproj_name, mmproj_size) in expected_vision.items():
        item = by_repo[repo_id]
        assert item["vision"] is True
        assert item["mmproj_filename"] == mmproj_name
        assert item["mmproj_size_bytes"] == mmproj_size
        assert item["mmproj"] == {"filename": mmproj_name, "size_bytes": mmproj_size}

    for repo_id, item in by_repo.items():
        if repo_id not in expected_vision:
            assert item["vision"] is False
            assert item["mmproj_filename"] is None
            assert item["mmproj_size_bytes"] is None
            assert item["mmproj"] is None
