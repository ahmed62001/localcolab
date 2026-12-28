from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.events import EventBus
from app.main import app
from app.services import build_manager as bm


def _make_tar_bytes(member_name: str = "bin/llama-server", content: bytes = b"fake-bin") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name=member_name)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def _load_bootstrap(config: dict, tmp_path: Path):
    template_path = Path(__file__).resolve().parents[1] / "backend" / "app" / "agent" / "bootstrap_template.py"
    template = template_path.read_text("utf-8")
    rendered = template.replace("__CONFIG_JSON__", repr(json.dumps(config)))
    ns: dict = {}
    exec(compile(rendered, str(template_path), "exec"), ns)
    ns["WORK"] = tmp_path / "work"
    ns["BUILD_DIR"] = tmp_path / "work" / "build"
    ns["ARCHIVE"] = tmp_path / "work" / "llama-build.tar.gz"
    ns["WORK"].mkdir(parents=True, exist_ok=True)
    return ns


def _mock_httpx_stream(monkeypatch, payload: bytes):
    class FakeResponse:
        def raise_for_status(self):
            return None

        async def aiter_bytes(self, chunk_size: int = 1024):
            yield payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def stream(self, method: str, url: str, headers=None):
            return FakeResponse()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(bm.httpx, "AsyncClient", FakeClient)


def test_bootstrap_acquisition_order(tmp_path, monkeypatch):
    archive_bytes = _make_tar_bytes()
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()

    # 1. Pinned GPU (T4) tries in-Colab pinned release FIRST even when a valid local cache exists
    cached = tmp_path / "cached.tar.gz"
    cached.write_bytes(archive_bytes)
    ns = _load_bootstrap({
        "cached_archive": str(cached),
        "cached_archive_sha256": archive_sha,
        "cached_arch": "sm75",
        "pinned_release": {
            "arch": "sm75",
            "url": "https://example.invalid/custom-sm75.tar.gz",
            "size": len(archive_bytes),
            "sha256": archive_sha,
        },
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": False,
    }, tmp_path)
    called = {"pinned": None, "source": None}
    ns["_download_pinned_release"] = lambda tier: (
        called.__setitem__("pinned", tier) or (Path("/bin/true"), {"build_source": "pinned-release", "gpu_arch": "sm75"})
    )
    ns["_build_from_pinned_commit"] = lambda ref, gpu: (
        called.__setitem__("source", gpu) or (Path("/bin/true"), {"build_source": "source-build", "gpu_arch": "t4"})
    )
    _, info = ns["build_server"]("Tesla T4")
    assert info["build_source"] == "pinned-release"
    assert called["pinned"] == "T4"
    assert called["source"] is None

    # 2. _resolve_pinned_release prefers CONFIG["pinned_release"] when arch matches
    resolved = ns["_resolve_pinned_release"]("T4", "sm75")
    assert resolved["url"] == "https://example.invalid/custom-sm75.tar.gz"
    assert resolved["sha256"] == archive_sha
    assert resolved["size"] == len(archive_bytes)

    # 3. Pinned GPU falls back to verified matching-arch cache ONLY on _PinnedDownloadError
    ns_fb = _load_bootstrap({
        "cached_archive": str(cached),
        "cached_archive_sha256": archive_sha,
        "cached_arch": "sm75",
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": False,
    }, tmp_path / "step_fb")
    emitted_fb = []
    ns_fb["emit"] = lambda phase, msg, progress=None, step_progress=None: emitted_fb.append((phase, msg))

    def _fail_download(tier):
        raise ns_fb["_PinnedDownloadError"]("network unreachable")

    ns_fb["_download_pinned_release"] = _fail_download
    binary_fb, info_fb = ns_fb["build_server"]("Tesla T4")
    assert binary_fb.is_file()
    assert info_fb["build_source"] == "cache"
    assert info_fb["gpu_arch"] == "sm75"
    assert any("Restoring local cache (download failed)" in msg for _, msg in emitted_fb)

    # 3b. use_cached_fallback=True skips download and restores verified matching-arch cache directly
    ns_fb2 = _load_bootstrap({
        "cached_archive": str(cached),
        "cached_archive_sha256": archive_sha,
        "cached_arch": "sm75",
        "use_cached_fallback": True,
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": False,
    }, tmp_path / "step_fb2")
    emitted_fb2 = []
    ns_fb2["emit"] = lambda phase, msg, progress=None, step_progress=None: emitted_fb2.append((phase, msg))
    ns_fb2["_download_pinned_release"] = lambda tier: (_ for _ in ()).throw(AssertionError("should skip download"))
    binary_fb2, info_fb2 = ns_fb2["build_server"]("Tesla T4")
    assert binary_fb2.is_file()
    assert info_fb2["build_source"] == "cache"
    assert any("Restoring local cache (download failed)" in msg for _, msg in emitted_fb2)

    # 4. Pinned GPU with mismatched-arch cache (sm89) ignores it and raises on download failure
    ns_mismatch = _load_bootstrap({
        "cached_archive": str(cached),
        "cached_archive_sha256": archive_sha,
        "cached_arch": "sm89",
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": False,
    }, tmp_path / "step_mismatch")
    ns_mismatch["_download_pinned_release"] = lambda tier: (_ for _ in ()).throw(ns_mismatch["_PinnedDownloadError"]("offline"))
    with pytest.raises(ns_mismatch["_PinnedDownloadError"], match="offline"):
        ns_mismatch["build_server"]("Tesla T4")

    # 4b. A100 uses pinned release (sm80) instead of source build
    ns_a100 = _load_bootstrap({
        "cached_archive": "",
        "cached_archive_sha256": "",
        "cached_arch": "",
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": False,
    }, tmp_path / "step_a100")
    a100_calls = []
    ns_a100["_download_pinned_release"] = lambda tier: (
        a100_calls.append(tier) or (Path("/bin/true"), {"build_source": "pinned-release", "gpu_arch": "sm80"})
    )
    ns_a100["_build_from_pinned_commit"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("A100 must use pinned release"))
    _, info_a100 = ns_a100["build_server"]("NVIDIA A100-SXM4-40GB")
    assert info_a100["build_source"] == "pinned-release"
    assert info_a100["gpu_arch"] == "sm80"
    assert a100_calls == ["A100"]

    # 5. Google Drive copy for non-pinned GPU (H100) when enabled
    ns3 = _load_bootstrap({
        "cached_archive": "",
        "cached_archive_sha256": "",
        "cached_arch": "",
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": True,
    }, tmp_path / "step3")
    drive_called = {"drive": False, "source": False}
    ns3["_try_restore_from_drive"] = lambda tier, arch: (
        drive_called.__setitem__("drive", True) or (Path("/bin/true"), {"build_source": "drive", "gpu_arch": arch})
    )
    ns3["_build_from_pinned_commit"] = lambda ref, gpu: (
        drive_called.__setitem__("source", True) or (Path("/bin/true"), {"build_source": "source-build", "gpu_arch": "h100"})
    )
    _, info3 = ns3["build_server"]("NVIDIA H100")
    assert info3["build_source"] == "drive"
    assert drive_called["drive"] is True
    assert drive_called["source"] is False

    # 6. Source build fallback for G4/H100 when no cache, no pinned release, no Drive copy
    ns4 = _load_bootstrap({
        "cached_archive": "",
        "cached_archive_sha256": "",
        "cached_arch": "",
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": False,
    }, tmp_path / "step4")
    source_called = []
    ns4["_build_from_pinned_commit"] = lambda ref, gpu: (
        source_called.append((ref, gpu)) or (Path("/bin/true"), {"build_source": "source-build", "gpu_arch": "g4"})
    )
    _, info4 = ns4["build_server"]("NVIDIA G4")
    assert info4["build_source"] == "source-build"
    assert source_called == [(bm.PINNED_COMMIT, "NVIDIA G4")]


def test_bootstrap_pinned_verification_failure_raises_without_fallback(tmp_path, monkeypatch):
    ns = _load_bootstrap({
        "cached_archive": "",
        "cached_archive_sha256": "",
        "cached_arch": "",
        "llama_cpp_ref": bm.PINNED_COMMIT,
        "upload_build_to_drive": False,
    }, tmp_path)
    source_called = False
    ns["_build_from_pinned_commit"] = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not fall back"))

    class FakeResp:
        def read(self, n=-1):
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(ns["urllib"].request, "urlopen", lambda req, timeout=120: FakeResp())
    with pytest.raises(RuntimeError, match="verification failed"):
        ns["build_server"]("Tesla T4")
    assert source_called is False


def test_cmake_progress_emission_from_run_stream(tmp_path):
    ns = _load_bootstrap({}, tmp_path)
    emitted = []
    ns["emit"] = lambda phase, msg, progress=None: emitted.append((phase, msg, progress))
    ns["run_stream"](
        [sys.executable, "-c", "print('[ 50%] Building CUDA object ggml.o')"],
        phase="building",
        progress=24,
    )
    assert any(phase == "building" and progress == 24 + int(50 * 0.41) for phase, _, progress in emitted)


def test_get_builds_endpoint_returns_t4_and_l4(tmp_path, monkeypatch):
    monkeypatch.setattr(type(bm.settings), "cache_dir", property(lambda self: tmp_path), raising=False)
    app.state.builds = bm.BuildManager()
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    resp = client.get("/api/builds")
    assert resp.status_code == 200
    builds = resp.json()["builds"]
    assert [b["tier"] for b in builds] == ["T4", "L4", "A100"]
    assert builds[0]["arch"] == "sm75"
    assert builds[1]["arch"] == "sm89"
    assert builds[2]["arch"] == "sm80"
    assert builds[0]["downloaded"] is False
    assert builds[0]["verified"] is False


def test_download_pinned_build_valid_and_bad_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(type(bm.settings), "cache_dir", property(lambda self: tmp_path), raising=False)
    payload = b"verified-pinned-archive-bytes"
    valid_sha = hashlib.sha256(payload).hexdigest()
    orig_release = dict(bm.PINNED_RELEASES["T4"])

    monkeypatch.setitem(bm.PINNED_RELEASES, "T4", {
        **orig_release,
        "size": len(payload),
        "sha256": valid_sha,
    })
    _mock_httpx_stream(monkeypatch, payload)

    events = EventBus()
    manager = bm.BuildManager()
    app.state.builds = manager
    app.state.events = events
    app.state.admin_token = ""
    app.state.require_ui_auth = False

    client = TestClient(app, base_url="http://127.0.0.1:8765")
    ok = client.post("/api/builds/T4/download", headers={"X-LocalColab-Request": "1"})
    assert ok.status_code == 200
    build = ok.json()["build"]
    assert build["downloaded"] is True
    assert build["verified"] is True
    assert build["size_bytes"] == len(payload)

    archive, sha_file, meta_file = bm.cache_paths_for_arch("sm75")
    assert archive.is_file()
    assert sha_file.read_text("ascii").strip() == valid_sha
    assert json.loads(meta_file.read_text("utf-8"))["gpu_arch"] == "sm75"

    # Bad SHA-256 must fail cleanly and leave no cache archive
    archive.unlink()
    sha_file.unlink()
    meta_file.unlink()
    monkeypatch.setitem(bm.PINNED_RELEASES, "T4", {
        **orig_release,
        "size": len(payload),
        "sha256": "0" * 64,
    })
    bad = client.post("/api/builds/T4/download", headers={"X-LocalColab-Request": "1"})
    assert bad.status_code == 502
    assert "verification failed" in bad.json()["detail"]
    assert not archive.exists()
