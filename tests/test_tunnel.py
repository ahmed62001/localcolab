import asyncio
from types import SimpleNamespace

import app.tunnel.ssh as ssh_module
from app.core.events import EventBus
from app.tunnel.ssh import SSHTunnel


class FakeCLI:
    binary = "colab"
    config_path = "/tmp/colab-sessions.json"


def test_tunnel_probe_checks_remote_health_response(monkeypatch):
    async def run():
        async def handle(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(ssh_module, "settings", SimpleNamespace(
            local_api_host="127.0.0.1", local_api_port=port
        ))
        try:
            tunnel = SSHTunnel(FakeCLI(), EventBus())
            assert await tunnel.probe() is True
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run())


def test_tunnel_probe_returns_false_when_no_forward_is_listening(monkeypatch):
    async def run():
        monkeypatch.setattr(ssh_module, "settings", SimpleNamespace(
            local_api_host="127.0.0.1", local_api_port=1
        ))
        tunnel = SSHTunnel(FakeCLI(), EventBus())
        assert await tunnel.probe() is False

    asyncio.run(run())


def test_tunnel_start_passes_tuned_keepalives_and_force_flag(tmp_path, monkeypatch):
    from pathlib import Path

    captured = {}

    class FakeProc:
        def __init__(self, argv):
            self.argv = argv
            self.returncode = None
            self.stderr = None

        def terminate(self):
            self.returncode = 0

        async def wait(self):
            return 0

    async def fake_create_subprocess_exec(*argv, **kwargs):
        captured["argv"] = list(argv)
        captured["env"] = kwargs.get("env")
        return FakeProc(argv)

    class EnvCLI:
        binary = "colab"
        config_path = "/tmp/colab-sessions.json"

        def _env(self):
            return {"TEST_ENV": "1"}

    async def run():
        ssh_dir = tmp_path / "ssh"
        ssh_dir.mkdir()
        (ssh_dir / "id_ed25519").write_text("priv")
        (ssh_dir / "id_ed25519.pub").write_text("pub")
        monkeypatch.setattr(ssh_module, "settings", SimpleNamespace(
            ssh_dir=ssh_dir,
            local_api_host="127.0.0.1",
            local_api_port=18650,
            remote_api_host="127.0.0.1",
            remote_api_port=8000,
        ))
        monkeypatch.setattr(ssh_module.shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(ssh_module.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

        tunnel = SSHTunnel(EnvCLI(), EventBus())

        async def always_healthy():
            return True

        tunnel.probe = always_healthy
        await tunnel.start("sess-1", force=True)
        argv = captured["argv"]
        assert "ServerAliveInterval=15" in argv
        assert "ServerAliveCountMax=6" in argv
        assert "TCPKeepAlive=no" in argv
        assert "ExitOnForwardFailure=yes" in argv
        proxy_opt = next(a for a in argv if a.startswith("ProxyCommand="))
        assert "--force" in proxy_opt
        assert captured["env"] == {"TEST_ENV": "1"}
        await tunnel.stop()

    asyncio.run(run())


def test_tunnel_probe_closes_writer_on_timeout_and_has_tolerant_default(monkeypatch):
    assert ssh_module.PROBE_TIMEOUT_SECONDS >= 5.0

    closed = {"count": 0}

    class FakeReader:
        async def readline(self):
            await asyncio.sleep(5.0)
            return b""

    class FakeWriter:
        def write(self, data):
            pass

        async def drain(self):
            return None

        def close(self):
            closed["count"] += 1

        async def wait_closed(self):
            return None

    async def fake_open_connection(host, port):
        return FakeReader(), FakeWriter()

    async def run():
        monkeypatch.setattr(ssh_module, "settings", SimpleNamespace(
            local_api_host="127.0.0.1", local_api_port=18650
        ))
        monkeypatch.setattr(ssh_module.asyncio, "open_connection", fake_open_connection)
        tunnel = SSHTunnel(FakeCLI(), EventBus())
        assert await tunnel.probe(timeout=0.05) is False
        assert closed["count"] == 1

    asyncio.run(run())


def test_tunnel_stderr_captures_dns_and_rate_limit_errors():
    class FakeStderr:
        def __init__(self, lines):
            self._lines = list(lines)

        async def readline(self):
            return self._lines.pop(0) if self._lines else b""

    class FakeProc:
        def __init__(self, lines):
            self.stderr = FakeStderr(lines)

    async def run():
        events = EventBus()
        tunnel = SSHTunnel(FakeCLI(), events)
        await tunnel._read_stderr(FakeProc([
            b"Temporary failure in name resolution\n",
            b"SSH session limit reached (HTTP 429)\n",
        ]))
        assert tunnel.last_error is not None
        assert "429" in tunnel.last_error
        logs = [e["message"] for e in events.history if e.get("type") == "log"]
        assert any("Temporary failure in name resolution" in m for m in logs)
        assert any("HTTP 429" in m for m in logs)

    asyncio.run(run())


def test_container_dns_options_and_version_labels_preserved():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    dockerfile = (root / "Dockerfile").read_text("utf-8")
    compose = (root / "docker-compose.yml").read_text("utf-8")
    main_py = (root / "backend" / "app" / "main.py").read_text("utf-8")

    assert 'RES_OPTIONS="single-request-reopen timeout:2 attempts:3"' in dockerfile
    assert "dns_opt:" in compose
    assert "single-request-reopen" in compose
    assert "timeout:2" in compose
    assert "attempts:3" in compose
    assert "image: localcolab:2.1.2" in compose
    assert 'version="2.1.2"' in main_py
