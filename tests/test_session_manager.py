import asyncio

import pytest

from app.core.events import EventBus
from app.core.state import StateStore
from app.services.session_manager import GPU_FALLBACKS, SessionManager, SessionError


class FakeCLI:
    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []

    async def run(self, *args, **kwargs):
        from app.colab.cli import CommandResult
        self.calls.append(args)
        code = self.codes.pop(0)
        return CommandResult(code, "GPU unavailable" if code else "created")


class FakeAuth:
    pass


class FakeTunnel:
    pass


def test_gpu_fallback_uses_first_available_option(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        events = EventBus()
        # Default tries are T4,L4 only; G4 requires explicit enable.
        # FakeCLI codes: T4 unavailable(1), L4 success(0).
        cli = FakeCLI([1, 0])
        manager = SessionManager(cli, FakeAuth(), FakeTunnel(), store, events)
        name, gpu = await manager._create_gpu_session()
        assert name.startswith("localcolab-")
        # By default only T4/L4 are attempted; G4 requires explicit enable.
        assert gpu in ("T4", "L4"), f"Expected T4 or L4, got {gpu}"
        assert store.get("session", "session_name") == name
        # Two CLI calls: T4 (unavailable, code 1), then L4 (success, code 0)
        assert len(cli.calls) == 2, f"Expected 2 CLI calls (T4 then L4), got {len(cli.calls)}"
    asyncio.run(run())


def test_gpu_fallback_stops_on_authentication_error(tmp_path):
    async def run():
        from app.colab.cli import CommandResult
        class AuthFailCLI:
            def __init__(self): self.calls = 0
            async def run(self, *args, **kwargs):
                self.calls += 1
                return CommandResult(1, "401 unauthorized")
        cli = AuthFailCLI()
        manager = SessionManager(cli, FakeAuth(), FakeTunnel(), StateStore(tmp_path / "state.json"), EventBus())
        with pytest.raises(SessionError, match="authentication"):
            await manager._create_gpu_session()
        assert cli.calls == 1
    asyncio.run(run())


def test_start_requires_authentication(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        manager = SessionManager(FakeCLI([]), FakeAuth(), FakeTunnel(), store, EventBus())
        with pytest.raises(SessionError, match="Sign in"):
            await manager.start("owner/model", "model.gguf")
    asyncio.run(run())


def test_stop_cancels_post_provisioning_workflow_and_attempts_session_cleanup(tmp_path):
    async def run():
        from app.colab.cli import CommandResult

        class CleanupCLI:
            def __init__(self):
                self.calls = []

            async def run(self, *args, **kwargs):
                self.calls.append(args)
                return CommandResult(0, "stopped")

        class Tunnel:
            async def stop(self):
                return None

        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True})
        cli = CleanupCLI()
        manager = SessionManager(cli, FakeAuth(), Tunnel(), store, EventBus())
        store.replace_session({"status": "bootstrapping", "session_name": "localcolab-test"})
        manager._active_task = asyncio.create_task(asyncio.Event().wait())
        result = await manager.stop()
        assert result["stopped"] is True
        assert store.get("session", "status") == "idle"
        assert any(call[0] == "stop" for call in cli.calls)

    asyncio.run(run())



def test_stop_does_not_cancel_gpu_allocation_before_session_is_confirmed(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.replace_session({"status": "provisioning", "session_name": None})
        manager = SessionManager(FakeCLI([]), FakeAuth(), FakeTunnel(), store, EventBus())
        manager._active_task = asyncio.create_task(asyncio.Event().wait())
        with pytest.raises(SessionError, match="provisioning has not completed"):
            await manager.stop()
        assert not manager._active_task.done()
        manager._active_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await manager._active_task

    asyncio.run(run())


def test_build_cache_integrity_detects_tampering(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import app.services.session_manager as sm

    cache_file = tmp_path / "llama-build.tar.gz"
    monkeypatch.setattr(sm, "settings", SimpleNamespace(build_cache=cache_file))
    cache_file.write_bytes(b"trusted-archive-bytes")
    assert sm._verify_build_cache_integrity() is False
    sm._record_build_cache_checksum()
    assert sm._verify_build_cache_integrity() is True
    cache_file.write_bytes(b"tampered-archive-bytes")
    assert sm._verify_build_cache_integrity() is False


def test_step_progress_tracks_honest_states_and_real_percentages(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        events = EventBus()
        manager = SessionManager(FakeCLI([]), FakeAuth(), FakeTunnel(), store, events)

        assert store.get("session", "step_progress") == {
            "provision": 0, "build": 0, "model": 0, "tunnel": 0
        }

        await manager.emit("provisioning", "Requesting GPU")
        assert store.get("session", "step_progress") == {
            "provision": 50, "build": 0, "model": 0, "tunnel": 0
        }
        assert store.get("session", "progress") == 12

        await manager._cli_line(
            'LOCALCOLAB_EVENT={"phase":"downloading_build","progress":38,"step_progress":40,"message":"Downloading build (40%)"}'
        )
        assert store.get("session", "step_progress") == {
            "provision": 100, "build": 40, "model": 0, "tunnel": 0
        }
        assert store.get("session", "progress") == 35

        await manager._cli_line(
            'LOCALCOLAB_EVENT={"phase":"downloading_model","progress":81,"step_progress":65,"message":"Downloading model (65%)"}'
        )
        assert store.get("session", "step_progress") == {
            "provision": 100, "build": 100, "model": 65, "tunnel": 0
        }
        assert store.get("session", "progress") == 66

        await manager.emit("connecting_tunnel", "Opening tunnel")
        assert store.get("session", "step_progress") == {
            "provision": 100, "build": 100, "model": 100, "tunnel": 50
        }
        assert store.get("session", "progress") == 88

        await manager.emit("running", "Ready")
        assert store.get("session", "step_progress") == {
            "provision": 100, "build": 100, "model": 100, "tunnel": 100
        }
        assert store.get("session", "progress") == 100

        await manager.emit("idle", "Stopped")
        assert store.get("session", "step_progress") == {
            "provision": 0, "build": 0, "model": 0, "tunnel": 0
        }
        assert store.get("session", "progress") == 0

    asyncio.run(run())
