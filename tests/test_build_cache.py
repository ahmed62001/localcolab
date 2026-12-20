"""Build acquisition: pinned releases, cache metadata, GPU tier gating."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agent.runner import AgentScriptBuilder
from app.config import settings
from app.services import session_manager as sm


def test_bootstrap_template_has_pinned_releases_and_no_master_clone():
    template = (
        Path(__file__).resolve().parents[1]
        / "backend" / "app" / "agent" / "bootstrap_template.py"
    ).read_text("utf-8")
    # Pinned, hash-verified release builds for T4/L4.
    assert "llama-v1.1.1-sm75-cuda13.0-1579b025" in template
    assert "llama-v1.1.1-sm89-cuda13.0-1579b025" in template
    assert "c93c58b8a8f2c0efd3b2f06e331c57546daaf303860741a6ebf483775b6a35d5" in template
    assert "d04e28a9d6d08e5fa3b1ed1e727273c91d18d5608621b1cbb339009f90f61bef" in template
    # Never clone master HEAD; the pinned commit is fetched explicitly.
    assert '"clone", "--depth", "1"' not in template
    assert '"fetch", "--depth", "1", "origin", llama_cpp_ref' in template
    # Cache mismatch re-acquires instead of failing the session.
    assert "ignoring it and re-acquiring the build" in template


def test_runner_config_carries_cached_arch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        type(settings), "jobs_dir", property(lambda self: tmp_path), raising=False
    )
    script = AgentScriptBuilder().build(
        "owner/model", "model.gguf", False,
        cached_archive_sha256="a" * 64, cached_arch="sm75",
    )
    rendered = script.read_text("utf-8")
    assert '"cached_arch": "sm75"' in rendered or "'cached_arch': 'sm75'" in rendered \
        or "cached_arch" in rendered and "sm75" in rendered


def test_cache_metadata_roundtrip(tmp_path, monkeypatch):
    cache_file = tmp_path / "llama-build.tar.gz"
    metadata_file = tmp_path / "llama-build.metadata.json"
    monkeypatch.setattr(
        type(settings), "build_cache", property(lambda self: cache_file), raising=False
    )
    monkeypatch.setattr(
        type(settings), "build_cache_metadata",
        property(lambda self: metadata_file), raising=False,
    )
    assert sm._read_build_cache_metadata() == {}
    sm._record_build_cache_metadata(
        gpu_arch="sm89", build_source="pinned-release", archive_sha256="b" * 64
    )
    data = sm._read_build_cache_metadata()
    assert data["gpu_arch"] == "sm89"
    assert data["build_source"] == "pinned-release"
    assert data["archive_sha256"] == "b" * 64
    assert json.loads(metadata_file.read_text("utf-8"))["gpu_arch"] == "sm89"


@pytest.mark.asyncio
async def test_explicit_gpu_tiers_are_attempted_only_when_enabled(tmp_path, monkeypatch):
    """G4/A100/H100 must be skipped by default and attempted when explicit."""
    from app.core.events import EventBus
    from app.core.state import StateStore

    monkeypatch.setattr(
        type(settings), "state_file",
        property(lambda self: tmp_path / "state.json"), raising=False,
    )
    attempts: list[str] = []

    class FakeCLI:
        async def run(self, *args, **kwargs):
            gpu = args[args.index("--gpu") + 1]
            attempts.append(gpu)
            return sm.CommandResult(1, "capacity unavailable")

    store = StateStore(path=tmp_path / "state.json")
    manager = sm.SessionManager(FakeCLI(), None, None, store, EventBus())

    # Default: expensive tiers in the setting are capped away.
    store.update("settings", {"gpu_tier_attempts": "G4,A100", "gpu_tier_attempts_explicit": False})
    with pytest.raises(sm.SessionError):
        await manager._create_gpu_session()
    assert attempts == ["T4", "L4"]

    # Explicit consent: the requested expensive tiers are attempted.
    attempts.clear()
    store.update("settings", {"gpu_tier_attempts": "G4,A100", "gpu_tier_attempts_explicit": True})
    with pytest.raises(sm.SessionError):
        await manager._create_gpu_session()
    assert attempts == ["G4", "A100"]


@pytest.mark.asyncio
async def test_save_build_cache_pinned_release_streams_and_surfaces_error(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(type(settings), "cache_dir", property(lambda self: cache_dir), raising=False)
    monkeypatch.setattr(type(settings), "build_cache", property(lambda self: cache_dir / "llama-build.tar.gz"), raising=False)
    monkeypatch.setattr(type(settings), "build_cache_metadata", property(lambda self: cache_dir / "llama-build.metadata.json"), raising=False)

    cli_calls = []
    class FakeCLI:
        async def run(self, *args, **kwargs):
            cli_calls.append(args)
            return sm.CommandResult(0, "")

    class OkBuilds:
        def __init__(self):
            self.tiers = []
        async def download_pinned_build(self, tier, events):
            self.tiers.append(tier)
            return {"tier": tier, "verified": True}

    store = StateStore(path=tmp_path / "state.json")
    events = EventBus()
    ok_builds = OkBuilds()
    manager = sm.SessionManager(FakeCLI(), None, None, store, events, builds=ok_builds)
    manager._last_build_info = {"gpu_arch": "sm75", "build_source": "pinned-release"}
    assert await manager._save_build_cache("s1", "T4") is True
    assert ok_builds.tiers == ["T4"]
    assert cli_calls == []

    class FailBuilds:
        async def download_pinned_build(self, tier, events):
            raise RuntimeError("permission denied writing /cache")

    events_fail = EventBus()
    manager_fail = sm.SessionManager(FakeCLI(), None, None, store, events_fail, builds=FailBuilds())
    manager_fail._last_build_info = {"gpu_arch": "sm75", "build_source": "pinned-release"}
    assert await manager_fail._save_build_cache("s1", "T4") is False
    warnings = [e["message"] for e in events_fail.history if e.get("level") == "warning"]
    assert any("permission denied writing /cache" in m for m in warnings)


@pytest.mark.asyncio
async def test_save_build_cache_source_build_atomic_and_oom_error(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(type(settings), "cache_dir", property(lambda self: cache_dir), raising=False)
    monkeypatch.setattr(type(settings), "build_cache", property(lambda self: cache_dir / "llama-build.tar.gz"), raising=False)
    monkeypatch.setattr(type(settings), "build_cache_metadata", property(lambda self: cache_dir / "llama-build.metadata.json"), raising=False)

    class OkDownloadCLI:
        async def run(self, *args, **kwargs):
            dest = Path(args[4])
            dest.write_bytes(b"fake-tar-gz-bytes")
            return sm.CommandResult(0, "downloaded")

    store = StateStore(path=tmp_path / "state.json")
    events = EventBus()
    manager = sm.SessionManager(OkDownloadCLI(), None, None, store, events)
    manager._last_build_info = {"gpu_arch": "sm80", "build_source": "source-build"}
    assert await manager._save_build_cache("s1", "A100") is True
    assert (cache_dir / "llama-build-sm80.tar.gz").exists()
    assert (cache_dir / "llama-build-sm80.tar.gz.sha256").exists()
    assert (cache_dir / "llama-build-sm80.metadata.json").exists()
    assert not (cache_dir / ".llama-build-sm80.tar.gz.part").exists()

    class OomDownloadCLI:
        async def run(self, *args, **kwargs):
            dest = Path(args[4])
            dest.write_bytes(b"partial")
            return sm.CommandResult(137, "Killed")

    events_oom = EventBus()
    manager_oom = sm.SessionManager(OomDownloadCLI(), None, None, store, events_oom)
    manager_oom._last_build_info = {"gpu_arch": "sm80", "build_source": "source-build"}
    assert await manager_oom._save_build_cache("s1", "A100") is False
    assert not (cache_dir / ".llama-build-sm80.tar.gz.part").exists()
    warnings = [e["message"] for e in events_oom.history if e.get("level") == "warning"]
    assert any("137" in m and "out of memory" in m.lower() for m in warnings)


@pytest.mark.asyncio
async def test_cli_line_filters_harmless_hf_token_warning(tmp_path):
    from app.core.events import EventBus
    from app.core.state import StateStore

    store = StateStore(path=tmp_path / "state.json")
    events = EventBus()
    manager = sm.SessionManager(None, None, None, store, events)

    await manager._cli_line("REMOTE_LOG=Warning: You are sending unauthenticated requests to the HF Hub.")
    await manager._cli_line("The secret `HF_TOKEN` does not exist in your Colab secrets.")
    await manager._cli_line("REMOTE_LOG=Real CUDA warning: low VRAM headroom")

    logs = [e["message"] for e in events.history if e.get("type") == "log"]
    assert logs == ["Real CUDA warning: low VRAM headroom"]
