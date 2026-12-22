import httpx
import pytest

from app.services.huggingface import HuggingFaceService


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
