import logging

import httpx
import pytest

from app.services.huggingface import (
    HuggingFaceService,
    build_repo_model_info,
    extract_quant_and_family,
    is_mmproj_filename,
    select_mmproj,
)


@pytest.mark.asyncio
async def test_lists_only_gguf_files(monkeypatch):
    class FakeClient:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, url, **kwargs):
            return httpx.Response(200, json={"siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "Q4/model.gguf", "size": 1234},
                {"rfilename": "model.safetensors"},
            ]}, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    files = await HuggingFaceService().list_gguf_files("owner/repo")
    assert len(files) == 1
    assert files[0]["filename"] == "Q4/model.gguf"


@pytest.mark.asyncio
async def test_rejects_private_or_gated_repository(monkeypatch):
    class FakeClient:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, url, **kwargs):
            return httpx.Response(403, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    with pytest.raises(Exception, match="private or gated"):
        await HuggingFaceService().list_gguf_files("owner/repo")


@pytest.mark.asyncio
async def test_list_gguf_files_requests_blobs_and_extracts_sizes(monkeypatch):
    seen_calls = []

    class FakeClient:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, url, **kwargs):
            seen_calls.append((url, kwargs))
            return httpx.Response(200, json={"siblings": [
                {"rfilename": "direct.gguf", "size": 6_100_000_000},
                {"rfilename": "lfs-only.gguf", "lfs": {"size": 536_870_912}},
                {"rfilename": "missing.gguf"},
                {"rfilename": "zero.gguf", "size": 0},
            ]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    files = await HuggingFaceService().list_gguf_files("owner/repo")
    assert len(seen_calls) == 1
    assert seen_calls[0][1].get("params") == {"blobs": "true"}

    by_name = {item["filename"]: item["size_bytes"] for item in files}
    assert by_name == {
        "direct.gguf": 6_100_000_000,
        "lfs-only.gguf": 536_870_912,
        "missing.gguf": None,
        "zero.gguf": None,
    }


def test_is_mmproj_filename_matches_only_mmproj_ggufs():
    assert is_mmproj_filename("mmproj-F16.gguf") is True
    assert is_mmproj_filename("subfolder/MMPROJ-model-q8_0.GGUF") is True
    assert is_mmproj_filename("model-mmproj-bf16.gguf") is True
    assert is_mmproj_filename("model-mmproj.gguf") is True
    assert is_mmproj_filename("super-vision-vl-7b-Q4_K_M.gguf") is False
    assert is_mmproj_filename("llava-1.5-7b-Q4_K_M.gguf") is False
    assert is_mmproj_filename("mmproj-F16.safetensors") is False


def test_extract_quant_and_family():
    assert extract_quant_and_family("model-Q4_K_M.gguf") == ("Q4_K_M", "Q4")
    assert extract_quant_and_family("model-IQ4_XS.gguf") == ("IQ4_XS", "Q4")
    assert extract_quant_and_family("mmproj-FP16.gguf") == ("F16", "F16")
    assert extract_quant_and_family("mmproj-BF16.gguf") == ("BF16", "BF16")
    assert extract_quant_and_family("plain-model.gguf") == (None, None)


@pytest.mark.asyncio
async def test_inspect_repo_files_detects_vision_and_excludes_mmproj_from_model_files(monkeypatch):
    class FakeClient:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, url, **kwargs):
            return httpx.Response(200, json={"siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "model-Q4_K_M.gguf", "size": 5_000_000_000},
                {"rfilename": "model-Q8_0.gguf", "size": 8_000_000_000},
                {"rfilename": "mmproj-F16.gguf", "size": 918_166_080},
            ]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    svc = HuggingFaceService()
    info = await svc.inspect_repo_files("owner/my-model-GGUF")
    assert info["vision"] is True
    assert info["mmproj_filename"] == "mmproj-F16.gguf"
    assert info["mmproj_size_bytes"] == 918_166_080
    assert info["mmproj"] == {"filename": "mmproj-F16.gguf", "size_bytes": 918_166_080}
    assert [f["filename"] for f in info["files"]] == ["model-Q4_K_M.gguf", "model-Q8_0.gguf"]
    assert all("mmproj" not in f["filename"].lower() for f in info["files"])


@pytest.mark.asyncio
async def test_inspect_repo_files_text_only_never_guesses_from_repo_name(monkeypatch):
    class FakeClient:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, url, **kwargs):
            return httpx.Response(200, json={"siblings": [
                {"rfilename": "super-vision-vl-llava-Q4_K_M.gguf", "size": 4_500_000_000},
            ]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    info = await HuggingFaceService().inspect_repo_files("owner/super-vision-vl-llava-GGUF")
    assert info["vision"] is False
    assert info["mmproj"] is None
    assert info["mmproj_filename"] is None
    assert info["mmproj_size_bytes"] is None
    assert info["mmproj_files"] == []


def test_select_mmproj_multiple_variants_quant_family_and_smallest_with_logging(caplog):
    variants = [
        {"filename": "mmproj-F32.gguf", "size_bytes": 1_800_000_000},
        {"filename": "mmproj-BF16.gguf", "size_bytes": 921_000_000},
        {"filename": "mmproj-F16.gguf", "size_bytes": 918_000_000},
        {"filename": "mmproj-Q4_0.gguf", "size_bytes": 420_000_000},
        {"filename": "mmproj-Q8_0.gguf", "size_bytes": 620_000_000},
    ]

    with caplog.at_level(logging.INFO, logger="localcolab.huggingface"):
        # Quant family match (Q4_K_M -> Q4_0)
        by_family = select_mmproj(variants, selected_filename="model-Q4_K_M.gguf", repo_id="owner/vl")
        assert by_family is not None
        assert by_family["filename"] == "mmproj-Q4_0.gguf"

        # Exact match wins over family match
        with_exact = variants + [{"filename": "mmproj-Q4_K_M.gguf", "size_bytes": 450_000_000}]
        by_exact = select_mmproj(with_exact, selected_filename="model-Q4_K_M.gguf", repo_id="owner/vl")
        assert by_exact is not None
        assert by_exact["filename"] == "mmproj-Q4_K_M.gguf"

        # No quant family match -> smallest variant
        float_only = [
            {"filename": "mmproj-F32.gguf", "size_bytes": 1_824_062_016},
            {"filename": "mmproj-BF16.gguf", "size_bytes": 921_705_024},
            {"filename": "mmproj-F16.gguf", "size_bytes": 918_166_080},
        ]
        by_smallest = select_mmproj(float_only, selected_filename="Qwen3.5-9B-Q4_K_M.gguf", repo_id="unsloth/Qwen3.5-9B-GGUF")
        assert by_smallest is not None
        assert by_smallest["filename"] == "mmproj-F16.gguf"

    assert any("mmproj-Q4_0.gguf" in rec.message and "matched_quant_family:Q4" in rec.message for rec in caplog.records)
    assert any("mmproj-Q4_K_M.gguf" in rec.message and "matched_quant:Q4_K_M" in rec.message for rec in caplog.records)
    assert any("mmproj-F16.gguf" in rec.message and "smallest_variant" in rec.message for rec in caplog.records)


def test_select_mmproj_is_deterministic_across_permutations_and_ties():
    tied_a = [
        {"filename": "mmproj-F16.gguf", "size_bytes": 851_251_328},
        {"filename": "mmproj-BF16.gguf", "size_bytes": 851_251_328},
    ]
    tied_b = list(reversed(tied_a))
    pick_a = select_mmproj(tied_a, selected_filename="model-Q4_K_M.gguf", repo_id="owner/tied")
    pick_b = select_mmproj(tied_b, selected_filename="model-Q4_K_M.gguf", repo_id="owner/tied")
    assert pick_a == pick_b
    assert pick_a["filename"] == "mmproj-BF16.gguf"


def test_build_repo_model_info_honors_selected_filename_for_mmproj():
    raw = [
        {"filename": "model-Q4_K_M.gguf", "size_bytes": 4_000_000_000},
        {"filename": "model-Q8_0.gguf", "size_bytes": 8_000_000_000},
        {"filename": "mmproj-Q4_0.gguf", "size_bytes": 400_000_000},
        {"filename": "mmproj-Q8_0.gguf", "size_bytes": 650_000_000},
    ]
    info_default = build_repo_model_info("owner/vl", raw)
    assert info_default["mmproj_filename"] == "mmproj-Q4_0.gguf"

    info_q8 = build_repo_model_info("owner/vl", raw, selected_filename="model-Q8_0.gguf")
    assert info_q8["mmproj_filename"] == "mmproj-Q8_0.gguf"
