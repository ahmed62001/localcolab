from __future__ import annotations

import asyncio
import shlex
import shutil
from pathlib import Path

from app.colab.cli import CLIVersionError, ColabCLI
from app.config import settings
from app.core.events import EventBus
from app.core.security import redact


class TunnelError(RuntimeError):
    pass


SSH_SERVER_ALIVE_INTERVAL = 15
SSH_SERVER_ALIVE_COUNT_MAX = 6
SSH_TCP_KEEPALIVE = "no"
PROBE_TIMEOUT_SECONDS = 6.0

_STDERR_ERROR_KEYWORDS = (
    "error",
    "failed",
    "refused",
    "closed",
    "timeout",
    "timed out",
    "reset",
    "broken",
    "disconnected",
    "unreachable",
    "temporary failure",
    "name resolution",
    "429",
    "401",
    "403",
    "502",
    "killed",
    "quota",
    "init-gcp-project",
    "colab auth",
    "public-api",
    "public api",
)


class SSHTunnel:
    """Private SSH local-forward tunnel using the official CLI ProxyCommand bridge."""

    def __init__(self, cli: ColabCLI, events: EventBus) -> None:
        self.cli, self.events = cli, events
        self.process: asyncio.subprocess.Process | None = None
        self.session_name: str | None = None
        self._stderr_task: asyncio.Task | None = None
        self._known_hosts_path: Path | None = None
        self.last_error: str | None = None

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

    async def probe(self, timeout: float = PROBE_TIMEOUT_SECONDS) -> bool:
        """Check the proxied llama-server /health endpoint, not just the local SSH socket."""
        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(settings.local_api_host, settings.local_api_port),
                timeout=timeout,
            )
            writer.write(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            await asyncio.wait_for(writer.drain(), timeout=timeout)
            status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            return status_line.startswith((b"HTTP/1.1 2", b"HTTP/1.0 2"))
        except (OSError, asyncio.TimeoutError):
            return False
        finally:
            if writer is not None:
                writer.close()
                try:
                    await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
                except (OSError, asyncio.TimeoutError):
                    pass

    @property
    def is_running(self) -> bool:
        return bool(self.process and self.process.returncode is None)

    async def start(self, session_name: str, *, force: bool = False, allow_v1_migration: bool = False) -> None:
        await self.stop()
        self.last_error = None
        if not shutil.which("ssh"):
            raise TunnelError("OpenSSH client is not installed.")
        ensure_fn = getattr(self.cli, "ensure_supported_version", None)
        if callable(ensure_fn):
            try:
                ensure_fn(allow_v1_migration=allow_v1_migration)
            except CLIVersionError as exc:
                raise TunnelError(str(exc)) from None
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
        if force:
            proxy_argv.append("--force")
        proxy_command = shlex.join(proxy_argv)
        argv = [
            "ssh", "-N", "-T",
            "-L", f"{settings.local_api_host}:{settings.local_api_port}:{settings.remote_api_host}:{settings.remote_api_port}",
            "-o", f"ProxyCommand={proxy_command}",
            "-o", "ExitOnForwardFailure=yes",
            "-o", f"ServerAliveInterval={SSH_SERVER_ALIVE_INTERVAL}",
            "-o", f"ServerAliveCountMax={SSH_SERVER_ALIVE_COUNT_MAX}",
            "-o", f"TCPKeepAlive={SSH_TCP_KEEPALIVE}",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={known_hosts}",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "IdentitiesOnly=yes",
            "-i", str(key),
            "-p", "22", "root@localhost",
        ]
        env_fn = getattr(self.cli, "_env", None)
        proc_env = env_fn() if callable(env_fn) else None
        self.process = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            env=proc_env,
        )
        self.session_name = session_name
        self._stderr_task = asyncio.create_task(self._read_stderr(self.process))
        await self.events.publish({"type": "tunnel", "status": "connecting",
                                   "message": "Opening the private SSH local port forward."})
        deadline = asyncio.get_running_loop().time() + 45
        while asyncio.get_running_loop().time() < deadline:
            if self.process.returncode is not None:
                await asyncio.sleep(0.05)
                msg = "The SSH forwarding process exited before the API became reachable."
                if self.last_error:
                    msg += f" ({self.last_error})"
                raise TunnelError(msg)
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
            if msg and any(word in msg.lower() for word in _STDERR_ERROR_KEYWORDS):
                self.last_error = msg[:300]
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
