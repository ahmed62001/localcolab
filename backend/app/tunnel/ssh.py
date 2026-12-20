from __future__ import annotations

import asyncio
import shlex
import shutil
from pathlib import Path

from app.colab.cli import ColabCLI
from app.config import settings
from app.core.events import EventBus
from app.core.security import redact


class TunnelError(RuntimeError):
    pass


class SSHTunnel:
    """Private SSH local-forward tunnel using the official CLI ProxyCommand bridge."""

    def __init__(self, cli: ColabCLI, events: EventBus) -> None:
        self.cli, self.events = cli, events
        self.process: asyncio.subprocess.Process | None = None
        self.session_name: str | None = None
        self._stderr_task: asyncio.Task | None = None
        self._known_hosts_path: Path | None = None

    async def _ensure_key(self) -> Path:
        key = settings.ssh_dir / "id_ed25519"
        if key.exists() and key.with_suffix(".pub").exists():
            try:
                key.chmod(0o600)
                key.with_suffix(".pub").chmod(0o644)
            except OSError:
                pass
            return key
        if not shutil.which("ssh-keygen"):
            raise TunnelError("OpenSSH client tools are missing from the container.")
        proc = await asyncio.create_subprocess_exec(
            "ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await proc.communicate()
        if proc.returncode != 0:
            raise TunnelError("Could not create the local SSH identity key.")
        key.chmod(0o600)
        return key

    async def probe(self) -> bool:
        """Check the proxied llama-server /health endpoint, not just the local SSH socket."""
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(settings.local_api_host, settings.local_api_port), timeout=2.0
            )
            writer.write(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            await asyncio.wait_for(writer.drain(), timeout=2.0)
            status_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            return status_line.startswith((b"HTTP/1.1 2", b"HTTP/1.0 2"))
        except (OSError, asyncio.TimeoutError):
            return False

    @property
    def is_running(self) -> bool:
        return bool(self.process and self.process.returncode is None)

    async def start(self, session_name: str) -> None:
        await self.stop()
        if not shutil.which("ssh"):
            raise TunnelError("OpenSSH client is not installed.")
        key = await self._ensure_key()
        known_hosts = settings.ssh_dir / f"known_hosts_{session_name}"
        try:
            known_hosts.unlink(missing_ok=True)
            known_hosts.touch(mode=0o600)
        except OSError:
            pass
        self._known_hosts_path = known_hosts
        proxy_argv = [
            self.cli.binary, "--config", str(self.cli.config_path), "ssh",
            "--proxy-mode", "-s", session_name, "-i", str(key),
        ]
        proxy_command = shlex.join(proxy_argv)
        argv = [
            "ssh", "-N", "-T",
            "-L", f"{settings.local_api_host}:{settings.local_api_port}:{settings.remote_api_host}:{settings.remote_api_port}",
            "-o", f"ProxyCommand={proxy_command}",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={known_hosts}",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "IdentitiesOnly=yes",
            "-i", str(key),
            "-p", "22", "root@localhost",
        ]
        self.process = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        self.session_name = session_name
        self._stderr_task = asyncio.create_task(self._read_stderr(self.process))
        await self.events.publish({"type": "tunnel", "status": "connecting",
                                   "message": "Opening the private SSH local port forward."})
        deadline = asyncio.get_running_loop().time() + 45
        while asyncio.get_running_loop().time() < deadline:
            if self.process.returncode is not None:
                raise TunnelError("The SSH forwarding process exited before the API became reachable.")
            if await self.probe():
                await self.events.publish({"type": "tunnel", "status": "connected",
                                           "message": "Private SSH forwarding reaches the Colab model server."})
                return
            await asyncio.sleep(0.5)
        await self.stop()
        raise TunnelError("Timed out waiting for the private SSH port forward.")

    async def _read_stderr(self, process: asyncio.subprocess.Process) -> None:
        if not process.stderr:
            return
        while True:
            line = await process.stderr.readline()
            if not line:
                break
            msg = redact(line.decode("utf-8", errors="replace").strip())
            if msg and any(word in msg.lower() for word in ("error", "failed", "refused", "closed")):
                await self.events.publish({"type": "log", "level": "warning", "message": "SSH: " + msg[:300]})

    async def stop(self) -> None:
        proc, self.process = self.process, None
        self.session_name = None
        known_hosts, self._known_hosts_path = self._known_hosts_path, None
        if proc and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=4)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        if self._stderr_task:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except asyncio.CancelledError:
                pass
            self._stderr_task = None
        if known_hosts:
            try:
                known_hosts.unlink(missing_ok=True)
            except OSError:
                pass
