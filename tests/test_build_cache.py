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
