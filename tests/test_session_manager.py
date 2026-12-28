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
        # Default AUTO chain is A100 -> L4 -> T4 (G4/H100 require explicit enable).
        # FakeCLI codes: A100 unavailable(1), L4 success(0).
        cli = FakeCLI([1, 0])
        manager = SessionManager(cli, FakeAuth(), FakeTunnel(), store, events)
        name, gpu = await manager._create_gpu_session()
        assert name.startswith("localcolab-")
        assert gpu == "L4", f"Expected L4 after A100 capacity refusal, got {gpu}"
        assert store.get("session", "session_name") == name
        assert store.get("session", "gpu_downgraded") is True
        # Two CLI calls: A100 (unavailable, code 1), then L4 (success, code 0)
        assert len(cli.calls) == 2, f"Expected 2 CLI calls (A100 then L4), got {len(cli.calls)}"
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


def test_step_progress_downloading_model_is_monotonic_and_does_not_jump_to_50(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        events = EventBus()
        manager = SessionManager(FakeCLI([]), FakeAuth(), FakeTunnel(), store, events)

        await manager.emit("downloading_model", "Starting download")
        assert store.get("session", "step_progress")["model"] == 0

        await manager.emit("downloading_model", "Downloading 25%", step_progress=25)
        assert store.get("session", "step_progress")["model"] == 25

        await manager.emit("downloading_model", "Downloading 65%", step_progress=65)
        assert store.get("session", "step_progress")["model"] == 65

        # Out-of-order / regressed percentage must never move progress backwards
        await manager.emit("downloading_model", "Downloading 15%", step_progress=15)
        assert store.get("session", "step_progress")["model"] == 65

        await manager.emit("downloading_model", "Downloading (no pct)")
        assert store.get("session", "step_progress")["model"] == 65

    asyncio.run(run())


def test_monitor_transient_probe_timeout_keeps_active_tunnel(tmp_path):
    async def run():
        from app.colab.cli import CommandResult

        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True})
        store.replace_session({"status": "running", "session_name": "localcolab-live"})
        events = EventBus()

        class StatusCLI:
            async def run(self, *args, **kwargs):
                store.replace_session({"status": "idle"})
                return CommandResult(0, 'LOCALCOLAB_STATUS={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":10.0,"server_ready":true}')

        class LiveTunnel:
            def __init__(self):
                self.is_running = True
                self.probe_calls = 0
                self.start_calls = 0
                self.stop_calls = 0

            async def probe(self):
                self.probe_calls += 1
                # First probe times out transiently; second probe recovers.
                return self.probe_calls >= 2

            async def start(self, name, *, force=False):
                self.start_calls += 1

            async def stop(self):
                self.stop_calls += 1

        tunnel = LiveTunnel()
        manager = SessionManager(StatusCLI(), FakeAuth(), tunnel, store, events)
        manager._monitor_interval = 0.01
        manager._probe_retry_delay = 0.01
        manager._probe_failure_threshold = 3

        await manager._monitor()

        assert tunnel.probe_calls == 2
        assert tunnel.start_calls == 0
        assert tunnel.stop_calls == 0
        logs = [e["message"] for e in events.history if e.get("type") == "log"]
        assert any("recovered after transient delay" in m for m in logs)

    asyncio.run(run())


def test_monitor_single_status_exec_failure_does_not_kill_tunnel(tmp_path):
    async def run():
        from app.colab.cli import CommandResult

        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True})
        store.replace_session({"status": "running", "session_name": "localcolab-live"})
        events = EventBus()

        class FlakyStatusCLI:
            def __init__(self):
                self.calls = 0

            async def run(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return CommandResult(1, "Temporary network timeout")
                store.replace_session({"status": "idle"})
                return CommandResult(0, 'LOCALCOLAB_STATUS={"gpu_name":"Tesla T4","vram_total_gb":15.0,"vram_free_gb":10.0,"server_ready":true}')

        class LiveTunnel:
            is_running = True
            stop_calls = 0

            async def probe(self):
                return True

            async def stop(self):
                self.stop_calls += 1

        tunnel = LiveTunnel()
        cli = FlakyStatusCLI()
        manager = SessionManager(cli, FakeAuth(), tunnel, store, events)
        manager._monitor_interval = 0.01
        manager._status_failure_threshold = 3

        await manager._monitor()

        assert cli.calls == 2
        assert tunnel.stop_calls == 0
        logs = [e["message"] for e in events.history if e.get("type") == "log"]
        assert any("status check failed (1/3)" in m for m in logs)

    asyncio.run(run())


def test_reconnect_retries_with_backoff_and_verifies_health_before_running(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.replace_session({"status": "running", "session_name": "localcolab-live"})
        events = EventBus()
        seen_statuses = []

        orig_replace = store.replace_session

        def tracking_replace(patch):
            if "status" in patch:
                seen_statuses.append(patch["status"])
            return orig_replace(patch)

        store.replace_session = tracking_replace

        class RetryingTunnel:
            def __init__(self):
                self.is_running = False
                self.attempts = []
                self.probe_calls = 0
                self.last_error = None

            async def start(self, name, *, force=False):
                self.attempts.append((name, force))
                n = len(self.attempts)
                if n == 1:
                    self.last_error = "Temporary failure in name resolution"
                    raise RuntimeError("Temporary failure in name resolution")
                if n == 2:
                    self.last_error = "HTTP 429 already-active-session"
                    raise RuntimeError("HTTP 429 already-active-session")
                if n == 3:
                    # Simulate SSH coming up while /health is still unhealthy: must NOT mark running.
                    self.is_running = True
                    return
                self.is_running = True

            async def probe(self):
                self.probe_calls += 1
                # Attempt 3 post-connect probe fails; attempt 4 succeeds.
                return self.probe_calls >= 2

            async def stop(self):
                self.is_running = False

        tunnel = RetryingTunnel()
        manager = SessionManager(FakeCLI([]), FakeAuth(), tunnel, store, events)
        manager._reconnect_max_attempts = 5
        manager._reconnect_backoff = (0.0, 0.0, 0.0, 0.0)

        ok = await manager._reconnect_tunnel("localcolab-live")

        assert ok is True
        assert len(tunnel.attempts) == 4
        # After HTTP 429 on attempt 2, subsequent attempts should pass force=True
        assert tunnel.attempts[0] == ("localcolab-live", False)
        assert tunnel.attempts[1] == ("localcolab-live", False)
        assert tunnel.attempts[2] == ("localcolab-live", True)
        assert tunnel.attempts[3] == ("localcolab-live", True)
        assert tunnel.probe_calls == 2
        assert "reconnecting" in seen_statuses
        assert store.get("session", "status") == "running"
        logs = [e["message"] for e in events.history if e.get("type") in ("log", "tunnel")]
        assert any("retrying attempt 2/5" in m.lower() for m in logs)
        assert any("health check failed" in m.lower() for m in logs)

    asyncio.run(run())


def test_reconnect_all_attempts_fail_marks_stale_and_preserves_session_name(tmp_path):
    async def run():
        store = StateStore(tmp_path / "state.json")
        store.replace_session({"status": "running", "session_name": "localcolab-live"})
        events = EventBus()

        class FailingTunnel:
            is_running = False
            attempts = 0
            stop_calls = 0
            last_error = "Temporary failure in name resolution"

            async def start(self, name, *, force=False):
                self.attempts += 1
                raise RuntimeError("Temporary failure in name resolution")

            async def probe(self):
                return False

            async def stop(self):
                self.stop_calls += 1

        tunnel = FailingTunnel()
        manager = SessionManager(FakeCLI([]), FakeAuth(), tunnel, store, events)
        manager._reconnect_max_attempts = 5
        manager._reconnect_backoff = (0.0, 0.0, 0.0, 0.0)

        ok = await manager._reconnect_tunnel("localcolab-live")

        assert ok is False
        assert tunnel.attempts == 5
        assert tunnel.stop_calls == 1
        assert store.get("session", "status") == "stale"
        assert store.get("session", "session_name") == "localcolab-live"
        assert "5 attempts" in store.get("session", "message")

    asyncio.run(run())
