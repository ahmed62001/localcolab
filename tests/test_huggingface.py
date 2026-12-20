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
