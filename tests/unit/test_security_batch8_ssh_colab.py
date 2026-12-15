"""Batch 8 security regression tests for SSH forwarding and Colab CLI (LC-M4, LC-M5, LC-M10)."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from localcolab.colab_cli import ColabCliAdapter, CommandResult
from localcolab.errors import InvalidInputError, PortUnavailableError
from localcolab.ssh_forward import (
    SshLoopbackForwarder,
    allocate_loopback_port,
    is_pid_alive,
    open_inference_tunnel,
)


class _StubSshAdapter:
    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        _ = (identity, force)
        return [sys.executable, "-c", f"import time; time.sleep(60)  # {session_name}"]


class _RecordingRunner:
    def __init__(self, results: list[CommandResult] | None = None) -> None:
        self.calls: list[list[str]] = []
        self._results = list(results or [])

    def run(
        self,
        args: list[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        _ = (input_text, timeout, env)
        self.calls.append(list(args))
        if self._results:
            return self._results.pop(0)
        return CommandResult(tuple(args), 0, "", "")


def _write_exec_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _force_kill_pid(pid: int | None) -> None:
    if pid is None or pid <= 0:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def test_open_inference_tunnel_rejects_prebound_port_and_verifies_pid_inode(
    tmp_path: Path,
) -> None:
    """LC-M4: Reject pre-bound ports before start and verify Linux socket PID ownership."""
    marker = tmp_path / "spawned.marker"
    prebound = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    prebound.bind(("127.0.0.1", 0))
    prebound.listen(1)
    prebound_port = int(prebound.getsockname()[1])

    no_spawn_wrapper = _write_exec_script(
        tmp_path / "no_spawn_ssh.py",
        f"""
import time
from pathlib import Path
Path({str(marker)!r}).write_text("spawned", encoding="utf-8")
time.sleep(30)
""",
    )
    try:
        fwd = SshLoopbackForwarder(
            _StubSshAdapter(),  # type: ignore[arg-type]
            "lc-prebound",
            local_port=prebound_port,
            remote_port=8081,
            ssh_binary=str(no_spawn_wrapper),
        )
        with pytest.raises(PortUnavailableError):
            fwd.start()
        assert not marker.exists()
    finally:
        prebound.close()

    if sys.platform != "linux":
        return

    # TOCTOU hijack after start(): wrapper runs as a real PID without binding,
    # while an unrelated socket binds the target port before wait_ready().
    hijack_port = allocate_loopback_port("127.0.0.1")
    idle_wrapper = _write_exec_script(
        tmp_path / "idle_ssh.py",
        "import time\nwhile True:\n    time.sleep(0.2)\n",
    )
    hijack_fwd = SshLoopbackForwarder(
        _StubSshAdapter(),  # type: ignore[arg-type]
        "lc-hijack",
        local_port=hijack_port,
        remote_port=8081,
        ssh_binary=str(idle_wrapper),
    )
    hijack_listener: socket.socket | None = None
    hijack_pid: int | None = None
    try:
        hijack_pid = hijack_fwd.start()
        hijack_listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        hijack_listener.bind(("127.0.0.1", hijack_port))
        hijack_listener.listen(1)

        with pytest.raises(PortUnavailableError):
            hijack_fwd.wait_ready(timeout=2.0, poll_interval=0.05)
    finally:
        if hijack_listener is not None:
            hijack_listener.close()
        hijack_fwd.stop(timeout=1.0)
        _force_kill_pid(hijack_pid)

    # Legitimate listener owned by the forwarder PID succeeds and verifies inode.
    good_port = allocate_loopback_port("127.0.0.1")
    good_wrapper = _write_exec_script(
        tmp_path / "good_ssh.py",
        f"""
import socket, time
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", {good_port}))
srv.listen(4)
srv.settimeout(0.2)
try:
    while True:
        try:
            conn, _ = srv.accept()
            conn.close()
        except TimeoutError:
            continue
finally:
    srv.close()
""",
    )
    good_fwd = SshLoopbackForwarder(
        _StubSshAdapter(),  # type: ignore[arg-type]
        "lc-legit",
        local_port=good_port,
        remote_port=8081,
        ssh_binary=str(good_wrapper),
    )
    good_pid: int | None = None
    try:
        good_pid = good_fwd.start()
        good_fwd.wait_ready(timeout=3.0, poll_interval=0.05)
        assert good_fwd.is_running()
    finally:
        good_fwd.stop(timeout=1.0)
        _force_kill_pid(good_pid)

    # open_inference_tunnel also propagates PortUnavailableError cleanly on prebound ports.
    prebound2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    prebound2.bind(("127.0.0.1", 0))
    prebound2.listen(1)
    try:
        with pytest.raises(PortUnavailableError):
            open_inference_tunnel(
                _StubSshAdapter(),  # type: ignore[arg-type]
                "lc-prebound-tunnel",
                local_port=int(prebound2.getsockname()[1]),
                remote_port=8081,
                ready_timeout=1.0,
            )
    finally:
        prebound2.close()


def test_sigkill_parent_leaves_zero_proxy_command_orphans(tmp_path: Path) -> None:
    """LC-M5: SIGKILL parent leaves zero ProxyCommand/ssh orphans; worker threads stay alive."""
    ssh_wrapper = _write_exec_script(
        tmp_path / "fake_ssh_proxy.py",
        """
import os, subprocess, sys, time

proxy_cmd = None
args = sys.argv[1:]
for idx, item in enumerate(args):
    if item == "-o" and idx + 1 < len(args) and args[idx + 1].startswith("ProxyCommand="):
        proxy_cmd = args[idx + 1][len("ProxyCommand="):]
        break

assert proxy_cmd is not None
proxy_proc = subprocess.Popen(["/bin/sh", "-c", proxy_cmd], close_fds=True)
while True:
    if proxy_proc.poll() is not None:
        break
    time.sleep(0.1)
""",
    )
    proxy_payload = _write_exec_script(
        tmp_path / "fake_proxy_cmd.py",
        """
import os, signal, sys, time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()), encoding="utf-8")
while True:
    time.sleep(0.2)
""",
    )

    def _run_parent_case(*, spawn_in_thread: bool, tag: str) -> None:
        ssh_pid_file = tmp_path / f"ssh_{tag}.pid"
        proxy_pid_file = tmp_path / f"proxy_{tag}.pid"
        thread_done_file = tmp_path / f"thread_done_{tag}.flag"
        port = allocate_loopback_port("127.0.0.1")

        parent_script = f"""
import threading, time
from pathlib import Path
from localcolab.ssh_forward import SshLoopbackForwarder

class _Adapter:
    def build_ssh_proxy_command(self, session_name, *, identity=None, force=False):
        return [{sys.executable!r}, {str(proxy_payload)!r}, {str(proxy_pid_file)!r}]

fwd = SshLoopbackForwarder(
    _Adapter(),
    "lc-m5",
    local_port={port},
    remote_port=8081,
    ssh_binary={str(ssh_wrapper)!r},
)

def _launch():
    pid = fwd.start()
    Path({str(ssh_pid_file)!r}).write_text(str(pid), encoding="utf-8")

if {spawn_in_thread!r}:
    t = threading.Thread(target=_launch)
    t.start()
    t.join()
    Path({str(thread_done_file)!r}).write_text("done", encoding="utf-8")
else:
    _launch()

while True:
    time.sleep(0.2)
"""
        parent = subprocess.Popen([sys.executable, "-c", parent_script])
        ssh_pid: int | None = None
        proxy_pid: int | None = None
        try:
            deadline = time.monotonic() + 5.0
            while (
                not ssh_pid_file.exists() or not proxy_pid_file.exists()
            ) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ssh_pid_file.exists()
            assert proxy_pid_file.exists()
            ssh_pid = int(ssh_pid_file.read_text(encoding="utf-8").strip())
            proxy_pid = int(proxy_pid_file.read_text(encoding="utf-8").strip())

            if spawn_in_thread:
                while not thread_done_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert thread_done_file.exists()
                # Thread exit must NOT kill ssh via thread-scoped PR_SET_PDEATHSIG.
                time.sleep(0.25)
                assert is_pid_alive(ssh_pid)
                assert is_pid_alive(proxy_pid)

            os.kill(parent.pid, signal.SIGKILL)
            parent.wait(timeout=3.0)

            wait_dead = time.monotonic() + 3.0
            while (is_pid_alive(ssh_pid) or is_pid_alive(proxy_pid)) and (
                time.monotonic() < wait_dead
            ):
                time.sleep(0.02)
            assert not is_pid_alive(ssh_pid)
            assert not is_pid_alive(proxy_pid)
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=2.0)
            _force_kill_pid(proxy_pid)
            _force_kill_pid(ssh_pid)

    _run_parent_case(spawn_in_thread=False, tag="main")
    _run_parent_case(spawn_in_thread=True, tag="worker_thread")


def test_colab_cli_file_and_drive_commands_include_double_dash(tmp_path: Path) -> None:
    """LC-M10: File/Drive commands separate options with '--' and reject bad session names."""
    binary = tmp_path / "colab"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    local_dash_file = tmp_path / "--local-flag"
    local_dash_file.write_text("x", encoding="utf-8")

    runner = _RecordingRunner()
    adapter = ColabCliAdapter(binary_path=binary, runner=runner)

    adapter.upload_file("s1", local_dash_file, "--session=victim")
    adapter.download_file("s1", "--session=victim", tmp_path / "--out")
    adapter.list_files("s1", "--session=victim")
    adapter.remove_file("s1", "--session=victim")
    adapter.mount_drive("s1", "--session=victim")

    assert runner.calls[0][-6:] == [
        "upload",
        "-s",
        "s1",
        "--",
        str(local_dash_file),
        "--session=victim",
    ]
    assert runner.calls[1][-6:] == [
        "download",
        "-s",
        "s1",
        "--",
        "--session=victim",
        str(tmp_path / "--out"),
    ]
    assert runner.calls[2][-5:] == ["ls", "-s", "s1", "--", "--session=victim"]
    assert runner.calls[3][-5:] == ["rm", "-s", "s1", "--", "--session=victim"]
    assert runner.calls[4][-5:] == ["drivemount", "-s", "s1", "--", "--session=victim"]

    for bad_session in ("-evil", " --all", "s1\n--all", "s1\x1b[31m", "s1\x7f", "s1\x9b", ""):
        with pytest.raises(InvalidInputError):
            adapter.provision(bad_session)
        with pytest.raises(InvalidInputError):
            adapter.get_status(bad_session)
        with pytest.raises(InvalidInputError):
            adapter.exec_code(bad_session, code="print(1)")
        with pytest.raises(InvalidInputError):
            adapter.exec_ssh_command(bad_session, ["echo", "hi"])
        with pytest.raises(InvalidInputError):
            adapter.upload_file(bad_session, local_dash_file, "/content/x")
        with pytest.raises(InvalidInputError):
            adapter.download_file(bad_session, "/content/x", tmp_path / "x")
        with pytest.raises(InvalidInputError):
            adapter.list_files(bad_session, "/content")
        with pytest.raises(InvalidInputError):
            adapter.remove_file(bad_session, "/content/x")
        with pytest.raises(InvalidInputError):
            adapter.build_ssh_proxy_command(bad_session)
        with pytest.raises(InvalidInputError):
            adapter.stop_session(bad_session)
        with pytest.raises(InvalidInputError):
            adapter.mount_drive(bad_session)

    # Ensure rejected session names never invoked the runner.
    assert len(runner.calls) == 5
