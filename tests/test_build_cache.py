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
    # Pinned, hash-verified release builds for T4/L4/A100.
    assert "llama-b13514-sm75-cuda13.0-d01252fb" in template
    assert "llama-b13514-sm89-cuda13.0-d01252fb" in template
    assert "llama-b13514-sm80-cuda13.0-d01252fb" in template
    assert "3bd49493877121006011199deb0d2c6c2d42b340cd2651d5b19c1d96efd34180" in template
    assert "cccd216fd5cf5c68162d5acdcd8e799e1c4efff5f3f0b61d710dd7e40f9ae181" in template
    assert "a5b53b995406a9103208833061fe72aa53e0da5907c727e50bd19e4983c05634" in template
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

    # Default: expensive tiers outside the default chain are capped away.
    store.update("settings", {"gpu_tier_attempts": "G4,H100", "gpu_tier_attempts_explicit": False})
    with pytest.raises(sm.SessionError):
        await manager._create_gpu_session()
    assert attempts == ["A100", "L4", "T4"]

    # Explicit consent: the requested expensive tiers are attempted.
    attempts.clear()
    store.update("settings", {"gpu_tier_attempts": "G4,H100", "gpu_tier_attempts_explicit": True})
    with pytest.raises(sm.SessionError):
        await manager._create_gpu_session()
    assert attempts == ["G4", "H100"]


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


def _patch_session_paths(tmp_path: Path, monkeypatch):
    cache_dir = tmp_path / "cache"
    jobs_dir = tmp_path / "jobs"
    monkeypatch.setattr(type(settings), "cache_dir", property(lambda self: cache_dir), raising=False)
    monkeypatch.setattr(type(settings), "jobs_dir", property(lambda self: jobs_dir), raising=False)
    monkeypatch.setattr(type(settings), "build_cache", property(lambda self: cache_dir / "llama-build.tar.gz"), raising=False)
    monkeypatch.setattr(type(settings), "build_cache_metadata", property(lambda self: cache_dir / "llama-build.metadata.json"), raising=False)
    monkeypatch.setattr(type(settings), "state_file", property(lambda self: tmp_path / "state.json"), raising=False)
    return cache_dir, jobs_dir


def _write_verified_arch_cache(cache_dir: Path, arch: str, payload: bytes, monkeypatch=None, tier: str | None = None):
    import hashlib
    from app.services import build_manager as bm

    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    archive, sha_file, meta_file = bm.cache_paths_for_arch(arch)
    archive.write_bytes(payload)
    sha_file.write_text(f"{digest}\n", encoding="ascii")
    meta_file.write_text(json.dumps({"gpu_arch": arch, "archive_sha256": digest}), encoding="utf-8")
    if monkeypatch is not None and tier is not None:
        orig = dict(bm.PINNED_RELEASES[tier])
        monkeypatch.setitem(bm.PINNED_RELEASES, tier, {**orig, "size": len(payload), "sha256": digest})
    return archive, digest


def _extract_bootstrap_config(script_path: Path) -> dict:
    import ast
    text = script_path.read_text("utf-8")
    for line in text.splitlines():
        if line.startswith("CONFIG = json.loads(") and line.endswith(")"):
            inner = line[len("CONFIG = json.loads("):-1]
            return json.loads(ast.literal_eval(inner))
    raise AssertionError("CONFIG literal not found in rendered bootstrap script")


class _StubTunnel:
    def __init__(self):
        self.start_calls = []
        self.stop_calls = 0

    async def start(self, session_name):
        self.start_calls.append(session_name)

    async def stop(self):
        self.stop_calls += 1


def test_runner_config_carries_pinned_release_and_fallback_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(
        type(settings), "jobs_dir", property(lambda self: tmp_path), raising=False
    )
    release = {
        "arch": "sm75",
        "url": "https://github.com/example/releases/download/v1/sm75.tar.gz",
        "size": 12345,
        "sha256": "c" * 64,
    }
    script = AgentScriptBuilder().build(
        "owner/model", "model.gguf", False,
        pinned_release=release,
        use_cached_fallback=True,
    )
    cfg = _extract_bootstrap_config(script)
    assert cfg["pinned_release"] == release
    assert cfg["use_cached_fallback"] is True


@pytest.mark.asyncio
async def test_start_workflow_prefers_in_colab_pinned_download_and_never_uploads_cache(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    cache_dir, _ = _patch_session_paths(tmp_path, monkeypatch)
    archive, _ = _write_verified_arch_cache(cache_dir, "sm75", b"cached-t4-archive", monkeypatch, tier="T4")

    cli_calls: list[tuple] = []
    captured_configs: list[dict] = []

    class FakeCLI:
        async def run(self, *args, **kwargs):
            cli_calls.append(args)
            on_line = kwargs.get("on_line")
            if args[0] == "exec":
                script_path = Path(args[args.index("-f") + 1])
                captured_configs.append(_extract_bootstrap_config(script_path))
                if on_line:
                    await on_line(
                        'LOCALCOLAB_EVENT={"phase":"downloading_build","progress":40,"step_progress":50,'
                        '"message":"Downloading pinned build inside Colab (T4 / sm75, 50%)."}'
                    )
                    await on_line(
                        'LOCALCOLAB_RESULT={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":14.0,'
                        '"filename":"model.gguf","gpu_arch":"sm75","build_source":"pinned-release"}'
                    )
            return sm.CommandResult(0, "ok")

    class SpyBuilds:
        def __init__(self):
            self.calls = 0

        async def download_pinned_build(self, tier, events):
            self.calls += 1
            raise AssertionError("must not routinely save local cache after session startup")

    store = StateStore(path=tmp_path / "state.json")
    store.update("settings", {"gpu_selection": "T4"})
    events = EventBus()
    tunnel = _StubTunnel()
    builds = SpyBuilds()
    manager = sm.SessionManager(FakeCLI(), None, tunnel, store, events, builds=builds)
    manager._ensure_monitor = lambda: None

    await manager._start_workflow("owner/model", "model.gguf")

    verbs = [c[0] for c in cli_calls]
    assert verbs == ["new", "exec"]
    assert "upload" not in verbs
    assert "download" not in verbs
    assert builds.calls == 0
    assert archive.exists()  # existing local cache is preserved
    assert len(captured_configs) == 1
    assert captured_configs[0]["cached_archive"] == ""
    assert captured_configs[0]["use_cached_fallback"] is False
    assert captured_configs[0]["pinned_release"]["arch"] == "sm75"
    assert "llama-b13514-sm75-cuda13.0-d01252fb" in captured_configs[0]["pinned_release"]["url"]
    messages = [str(e.get("message") or "") for e in events.history]
    assert any("Downloading pinned build inside Colab" in m for m in messages)
    assert not any(e.get("status") == "saving_build" for e in events.history)
    assert store.get("session", "status") == "running"


@pytest.mark.asyncio
async def test_start_workflow_falls_back_to_local_cache_on_download_failure(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    cache_dir, _ = _patch_session_paths(tmp_path, monkeypatch)
    archive, digest = _write_verified_arch_cache(cache_dir, "sm75", b"cached-t4-fallback", monkeypatch, tier="T4")

    cli_calls: list[tuple] = []
    captured_configs: list[dict] = []
    exec_count = 0

    class FakeCLI:
        async def run(self, *args, **kwargs):
            nonlocal exec_count
            cli_calls.append(args)
            on_line = kwargs.get("on_line")
            if args[0] == "exec":
                exec_count += 1
                script_path = Path(args[args.index("-f") + 1])
                captured_configs.append(_extract_bootstrap_config(script_path))
                if exec_count == 1:
                    fail_line = (
                        'LOCALCOLAB_EVENT={"phase":"downloading_build","message":'
                        '"Pinned T4 (sm75) build download failed inside Colab: network unreachable",'
                        '"progress":20,"build_download_failed":true,"gpu_arch":"sm75"}'
                    )
                    if on_line:
                        await on_line(fail_line)
                    return sm.CommandResult(1, fail_line)
                if on_line:
                    await on_line(
                        'LOCALCOLAB_RESULT={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":14.0,'
                        '"filename":"model.gguf","gpu_arch":"sm75","build_source":"cache"}'
                    )
                return sm.CommandResult(0, "ok")
            return sm.CommandResult(0, "ok")

    store = StateStore(path=tmp_path / "state.json")
    store.update("settings", {"gpu_selection": "T4"})
    events = EventBus()
    tunnel = _StubTunnel()
    manager = sm.SessionManager(FakeCLI(), None, tunnel, store, events)
    manager._ensure_monitor = lambda: None

    await manager._start_workflow("owner/model", "model.gguf")

    verbs = [c[0] for c in cli_calls]
    assert verbs == ["new", "exec", "upload", "exec"]
    upload_call = cli_calls[2]
    assert upload_call[3] == str(archive)
    assert upload_call[4] == "/content/llama-build-cache.tar.gz"
    assert len(captured_configs) == 2
    assert captured_configs[0]["use_cached_fallback"] is False
    assert captured_configs[0]["cached_archive"] == ""
    assert captured_configs[1]["use_cached_fallback"] is True
    assert captured_configs[1]["cached_archive"] == "/content/llama-build-cache.tar.gz"
    assert captured_configs[1]["cached_archive_sha256"] == digest
    assert captured_configs[1]["cached_arch"] == "sm75"
    messages = [str(e.get("message") or "") for e in events.history]
    assert any("Downloading pinned build inside Colab" in m for m in messages)
    assert any("Restoring local cache (download failed)" in m for m in messages)
    assert store.get("session", "status") == "running"


@pytest.mark.asyncio
async def test_start_workflow_download_failure_without_cache_fails_clearly_with_rollback(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    _patch_session_paths(tmp_path, monkeypatch)
    cli_calls: list[tuple] = []

    class FakeCLI:
        async def run(self, *args, **kwargs):
            cli_calls.append(args)
            on_line = kwargs.get("on_line")
            if args[0] == "exec":
                fail_line = (
                    'LOCALCOLAB_EVENT={"phase":"downloading_build","message":'
                    '"Pinned T4 (sm75) build download failed inside Colab: timed out",'
                    '"progress":20,"build_download_failed":true,"gpu_arch":"sm75"}'
                )
                if on_line:
                    await on_line(fail_line)
                return sm.CommandResult(1, fail_line)
            return sm.CommandResult(0, "ok")

    store = StateStore(path=tmp_path / "state.json")
    store.update("settings", {"gpu_selection": "T4"})
    events = EventBus()
    tunnel = _StubTunnel()
    manager = sm.SessionManager(FakeCLI(), None, tunnel, store, events)

    await manager._start_workflow("owner/model", "model.gguf")

    verbs = [c[0] for c in cli_calls]
    assert verbs == ["new", "exec", "stop"]
    assert "upload" not in verbs
    assert tunnel.stop_calls == 1
    assert tunnel.start_calls == []
    assert store.get("session", "status") == "error"
    assert store.get("session", "session_name") is None
    err = store.get("session", "error") or ""
    assert "download failed" in err.lower()
    assert "no valid local cache" in err.lower()


@pytest.mark.asyncio
async def test_start_workflow_download_failure_ignores_arch_mismatch_cache(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    cache_dir, _ = _patch_session_paths(tmp_path, monkeypatch)
    l4_archive, l4_digest = _write_verified_arch_cache(cache_dir, "sm89", b"cached-l4-archive", monkeypatch, tier="L4")
    # Also place a verified legacy cache tagged as sm89 to confirm it is never uploaded for T4 (sm75).
    legacy_archive = cache_dir / "llama-build.tar.gz"
    legacy_archive.write_bytes(b"cached-l4-archive")
    (cache_dir / "llama-build.tar.gz.sha256").write_text(f"{l4_digest}\n", encoding="ascii")
    (cache_dir / "llama-build.metadata.json").write_text(
        json.dumps({"gpu_arch": "sm89", "archive_sha256": l4_digest}), encoding="utf-8"
    )

    cli_calls: list[tuple] = []

    class FakeCLI:
        async def run(self, *args, **kwargs):
            cli_calls.append(args)
            on_line = kwargs.get("on_line")
            if args[0] == "exec":
                fail_line = (
                    'LOCALCOLAB_EVENT={"phase":"downloading_build","message":'
                    '"Pinned T4 (sm75) build download failed inside Colab: DNS failure",'
                    '"progress":20,"build_download_failed":true,"gpu_arch":"sm75"}'
                )
                if on_line:
                    await on_line(fail_line)
                return sm.CommandResult(1, fail_line)
            return sm.CommandResult(0, "ok")

    store = StateStore(path=tmp_path / "state.json")
    store.update("settings", {"gpu_selection": "T4"})
    events = EventBus()
    tunnel = _StubTunnel()
    manager = sm.SessionManager(FakeCLI(), None, tunnel, store, events)

    await manager._start_workflow("owner/model", "model.gguf")

    verbs = [c[0] for c in cli_calls]
    assert verbs == ["new", "exec", "stop"]
    assert "upload" not in verbs
    assert l4_archive.exists()
    assert legacy_archive.exists()
    assert store.get("session", "status") == "error"
    assert store.get("session", "session_name") is None
    err = store.get("session", "error") or ""
    assert "arch mismatch" in err.lower()
    assert "sm89" in err and "sm75" in err


@pytest.mark.asyncio
async def test_start_workflow_non_pinned_gpu_builds_inside_colab_without_upload_or_save(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    cache_dir, _ = _patch_session_paths(tmp_path, monkeypatch)
    _write_verified_arch_cache(cache_dir, "sm75", b"cached-t4-archive", monkeypatch, tier="T4")

    cli_calls: list[tuple] = []
    captured_configs: list[dict] = []

    class FakeCLI:
        async def run(self, *args, **kwargs):
            cli_calls.append(args)
            on_line = kwargs.get("on_line")
            if args[0] == "exec":
                script_path = Path(args[args.index("-f") + 1])
                captured_configs.append(_extract_bootstrap_config(script_path))
                if on_line:
                    await on_line(
                        'LOCALCOLAB_RESULT={"gpu_name":"NVIDIA H100","vram_total_gb":80.0,"vram_free_gb":79.0,'
                        '"filename":"model.gguf","gpu_arch":"sm90","build_source":"source-build"}'
                    )
            return sm.CommandResult(0, "ok")

    store = StateStore(path=tmp_path / "state.json")
    store.update("settings", {
        "gpu_selection": "AUTO",
        "gpu_tier_attempts": "H100",
        "gpu_tier_attempts_explicit": True,
    })
    events = EventBus()
    tunnel = _StubTunnel()
    manager = sm.SessionManager(FakeCLI(), None, tunnel, store, events)
    manager._ensure_monitor = lambda: None

    await manager._start_workflow("owner/model", "model.gguf")

    verbs = [c[0] for c in cli_calls]
    assert verbs == ["new", "exec"]
    assert "upload" not in verbs
    assert "download" not in verbs
    assert len(captured_configs) == 1
    assert captured_configs[0]["pinned_release"] is None
    assert captured_configs[0]["cached_archive"] == ""
    assert captured_configs[0]["use_cached_fallback"] is False
    assert store.get("session", "status") == "running"


@pytest.mark.asyncio
async def test_start_workflow_a100_uses_pinned_release_instead_of_source_build(tmp_path, monkeypatch):
    from app.core.events import EventBus
    from app.core.state import StateStore

    _patch_session_paths(tmp_path, monkeypatch)
    cli_calls: list[tuple] = []
    captured_configs: list[dict] = []

    class FakeCLI:
        async def run(self, *args, **kwargs):
            cli_calls.append(args)
            on_line = kwargs.get("on_line")
            if args[0] == "exec":
                script_path = Path(args[args.index("-f") + 1])
                captured_configs.append(_extract_bootstrap_config(script_path))
                if on_line:
                    await on_line(
                        'LOCALCOLAB_RESULT={"gpu_name":"NVIDIA A100-SXM4-40GB","vram_total_gb":40.0,"vram_free_gb":39.0,'
                        '"filename":"model.gguf","gpu_arch":"sm80","build_source":"pinned-release"}'
                    )
            return sm.CommandResult(0, "ok")

    store = StateStore(path=tmp_path / "state.json")
    store.update("settings", {
        "gpu_selection": "AUTO",
        "gpu_tier_attempts": "A100",
        "gpu_tier_attempts_explicit": True,
    })
    events = EventBus()
    tunnel = _StubTunnel()
    manager = sm.SessionManager(FakeCLI(), None, tunnel, store, events)
    manager._ensure_monitor = lambda: None

    await manager._start_workflow("owner/model", "model.gguf")

    verbs = [c[0] for c in cli_calls]
    assert verbs == ["new", "exec"]
    assert "upload" not in verbs
    assert "download" not in verbs
    assert len(captured_configs) == 1
    assert captured_configs[0]["pinned_release"]["arch"] == "sm80"
    assert "llama-b13514-sm80-cuda13.0-d01252fb" in captured_configs[0]["pinned_release"]["url"]
    assert captured_configs[0]["cached_archive"] == ""
    assert captured_configs[0]["use_cached_fallback"] is False
    assert store.get("session", "status") == "running"


def test_pinned_releases_atomic_and_in_sync():
    """All three archs must match across build_manager, bootstrap_template, and runner."""
    import ast
    from app.agent import runner
    from app.services import build_manager as bm

    template_path = (
        Path(__file__).resolve().parents[1]
        / "backend" / "app" / "agent" / "bootstrap_template.py"
    )
    tree = ast.parse(template_path.read_text("utf-8"), filename=str(template_path))
    template_releases = None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "PINNED_RELEASES"
        ):
            template_releases = ast.literal_eval(node.value)
            break

    assert template_releases is not None
    assert template_releases == bm.PINNED_RELEASES
    assert set(bm.PINNED_RELEASES.keys()) == {"T4", "L4", "A100"}
    assert runner.DEFAULT_LLAMA_CPP_REF == bm.PINNED_COMMIT
    bm._validate_pinned_releases(bm.PINNED_RELEASES, bm.PINNED_COMMIT, bm.PINNED_RELEASE_TAG)

    # Half-updated: missing A100
    with pytest.raises(RuntimeError):
        bm._validate_pinned_releases(
            {"T4": dict(bm.PINNED_RELEASES["T4"]), "L4": dict(bm.PINNED_RELEASES["L4"])},
            bm.PINNED_COMMIT,
            bm.PINNED_RELEASE_TAG,
        )

    # Half-updated: missing L4
    with pytest.raises(RuntimeError):
        bm._validate_pinned_releases(
            {"T4": dict(bm.PINNED_RELEASES["T4"]), "A100": dict(bm.PINNED_RELEASES["A100"])},
            bm.PINNED_COMMIT,
            bm.PINNED_RELEASE_TAG,
        )

    # Half-updated: L4 still pointing at old release/commit
    mixed_l4 = {
        "T4": dict(bm.PINNED_RELEASES["T4"]),
        "L4": {
            **bm.PINNED_RELEASES["L4"],
            "url": "https://github.com/ahmed62001/localcolab-builds/releases/download/"
                   "llama-v1.1.1-sm89-cuda13.0-1579b025/llama-v1.1.1-sm89-cuda13.0-1579b025.tar.gz",
        },
        "A100": dict(bm.PINNED_RELEASES["A100"]),
    }
    with pytest.raises(RuntimeError):
        bm._validate_pinned_releases(mixed_l4, bm.PINNED_COMMIT, bm.PINNED_RELEASE_TAG)

    # Half-updated: A100 pointing at wrong tag/commit
    mixed_a100 = {
        "T4": dict(bm.PINNED_RELEASES["T4"]),
        "L4": dict(bm.PINNED_RELEASES["L4"]),
        "A100": {
            **bm.PINNED_RELEASES["A100"],
            "url": "https://github.com/ahmed62001/localcolab-builds/releases/download/"
                   "llama-v1.1.1-sm80-cuda13.0-1579b025/llama-v1.1.1-sm80-cuda13.0-1579b025.tar.gz",
        },
    }
    with pytest.raises(RuntimeError):
        bm._validate_pinned_releases(mixed_a100, bm.PINNED_COMMIT, bm.PINNED_RELEASE_TAG)

    # Invalid size
    bad_size = {
        "T4": {**bm.PINNED_RELEASES["T4"], "size": 0},
        "L4": dict(bm.PINNED_RELEASES["L4"]),
        "A100": dict(bm.PINNED_RELEASES["A100"]),
    }
    with pytest.raises(RuntimeError):
        bm._validate_pinned_releases(bad_size, bm.PINNED_COMMIT, bm.PINNED_RELEASE_TAG)

    # Invalid SHA-256
    bad_sha = {
        "T4": dict(bm.PINNED_RELEASES["T4"]),
        "L4": {**bm.PINNED_RELEASES["L4"], "sha256": "not-a-sha"},
        "A100": dict(bm.PINNED_RELEASES["A100"]),
    }
    with pytest.raises(RuntimeError):
        bm._validate_pinned_releases(bad_sha, bm.PINNED_COMMIT, bm.PINNED_RELEASE_TAG)
