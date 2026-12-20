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
