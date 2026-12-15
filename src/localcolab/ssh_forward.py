"""Private SSH loopback port forwarder and pinned-TLS HTTPS client for the Colab Agent."""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import hmac
import http.client
import json
import os
import re
import shlex
import signal
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from localcolab.agent.transfer_server import BUILD_ID_RE
from localcolab.errors import (
    AgentMismatchError,
    BuildFailureError,
    CacheCorruptError,
    DriveUploadError,
    ErrorCategory,
    GatedModelAccessError,
    InsufficientResourcesError,
    InvalidInputError,
    LocalColabError,
    ModelDownloadError,
    OomExhaustedError,
    PortUnavailableError,
    ServerStartupError,
    SshForwardError,
)
from localcolab.logging import redact_secrets
from localcolab.models import ColabAdapterProtocol
from localcolab.protocol import (
    ARCHIVE_SHA256_HEADER,
    CONTROL_SECRET_HEADER,
    DEFAULT_BUILD_DEADLINE_SECONDS,
    DEFAULT_BUILD_POLL_INTERVAL_SECONDS,
    PROTOCOL_VERSION,
    AgentMetricsPayload,
    BuildJobState,
    BuildJobStatus,
    CacheEntryMetadata,
    ControlAction,
    ControlRequest,
    ControlResponse,
    DownloadJobState,
    DriveTransferResult,
    KvCacheType,
    LlamaServerConfig,
    LlamaServerStatus,
    ModelDownloadManifest,
    ModelDownloadStatus,
    ReleaseDownloadResult,
    RemoteLogEntry,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
    parse_control_response,
)

_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_CHUNK_SIZE = 65536
_PR_SET_PDEATHSIG = 1

_PROXY_GUARD_SCRIPT = """
import os, signal, socket, subprocess, sys, threading, time

guard_hex, parent_pid_s, parent_pgid_s, *cmd = sys.argv[1:]
parent_pid = int(parent_pid_s)
parent_pgid = int(parent_pgid_s)


def _kill_group() -> None:
    try:
        own_pgid = os.getpgid(0)
    except OSError:
        own_pgid = -1
    if own_pgid > 0 and own_pgid != parent_pgid:
        try:
            os.killpg(own_pgid, signal.SIGTERM)
        except OSError:
            pass
        time.sleep(0.05)
        try:
            os.killpg(own_pgid, signal.SIGKILL)
        except OSError:
            pass


sock = None
if guard_hex:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(bytes.fromhex(guard_hex))
    except OSError:
        sock.close()
        _kill_group()
        sys.exit(1)

child = subprocess.Popen(cmd)
done = threading.Event()


def _terminate_child() -> None:
    try:
        child.terminate()
    except OSError:
        pass
    try:
        child.wait(timeout=0.15)
    except Exception:
        try:
            child.kill()
        except OSError:
            pass


def _on_sigterm(_signum: int, _frame: object) -> None:
    done.set()
    _terminate_child()
    os._exit(143)


signal.signal(signal.SIGTERM, _on_sigterm)


def _watch_parent() -> None:
    if sock is not None:
        try:
            while sock.recv(1):
                pass
        except OSError:
            pass
    else:
        while not done.is_set():
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                break
            except OSError:
                pass
            time.sleep(0.2)
    if done.is_set():
        return
    done.set()
    _terminate_child()
    try:
        own_pgid = os.getpgid(0)
    except OSError:
        own_pgid = -1
    if own_pgid > 0 and own_pgid != parent_pgid:
        try:
            os.killpg(own_pgid, signal.SIGTERM)
        except OSError:
            pass
        time.sleep(0.05)
        try:
            os.killpg(own_pgid, signal.SIGKILL)
        except OSError:
            pass
    os._exit(1)


watcher = threading.Thread(target=_watch_parent, daemon=True)
watcher.start()
try:
    rc = child.wait()
finally:
    done.set()
    if sock is not None:
        try:
            sock.close()
        except OSError:
            pass
sys.exit(rc)
""".strip()

_ACTIVE_FORWARDERS_LOCK = threading.Lock()
_ACTIVE_FORWARDERS: set[SshLoopbackForwarder] = set()
_ATEXIT_REGISTERED = False


def _make_pdeathsig_preexec(parent_pid: int) -> Callable[[], None] | None:
    """Return a Linux `preexec_fn` that sets `PR_SET_PDEATHSIG` to `SIGTERM`."""
    if sys.platform != "linux":
        return None

    def _set_pdeathsig() -> None:
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
        except (OSError, AttributeError):
            pass
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGTERM)

    return _set_pdeathsig


def _cleanup_active_forwarders() -> None:
    """Stop all tracked active SSH forwarders during interpreter exit."""
    with _ACTIVE_FORWARDERS_LOCK:
        forwarders = list(_ACTIVE_FORWARDERS)
    for forwarder in forwarders:
        try:
            forwarder.stop(timeout=2.0)
        except Exception:
            pass


def _ensure_atexit_registered() -> None:
    global _ATEXIT_REGISTERED
    with _ACTIVE_FORWARDERS_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(_cleanup_active_forwarders)
            _ATEXIT_REGISTERED = True


_EXPECTED_EXECUTABLE_BASENAMES = frozenset({"ssh", "colab", "localcolab", "python"})
_PYTHON_EXECUTABLE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")


def _read_proc_stat_full(pid: int) -> tuple[str, int, int] | None:
    """Read `(state, pgrp, starttime_ticks)` from `/proc/<pid>/stat` on Linux."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen == -1:
        return None
    fields = raw[rparen + 1 :].split()
    if len(fields) < 20:
        return None
    state = fields[0]
    try:
        pgrp = int(fields[2])
        starttime_ticks = int(fields[19])
    except ValueError:
        return None
    return state, pgrp, starttime_ticks


def _read_proc_stat(pid: int) -> tuple[str, int] | None:
    """Read `(state, pgrp)` from `/proc/<pid>/stat` on Linux, or `None` if absent."""
    details = _read_proc_stat_full(pid)
    if details is None:
        return None
    return details[0], details[1]


def read_proc_starttime(pid: int) -> int | None:
    """Return Linux `/proc/<pid>/stat` process start time in clock ticks, or `None`."""
    if pid <= 0 or not Path("/proc").is_dir():
        return None
    details = _read_proc_stat_full(pid)
    if details is None:
        return None
    return details[2]


def _read_proc_boot_time() -> float | None:
    """Read system boot time (`btime`) in seconds since epoch from `/proc/stat`."""
    try:
        raw = Path("/proc/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in raw.splitlines():
        if line.startswith("btime "):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return float(int(parts[1]))
                except ValueError:
                    return None
    return None


def read_proc_start_epoch(pid: int) -> float | None:
    """Return estimated process start timestamp in seconds since epoch, or `None`."""
    starttime_ticks = read_proc_starttime(pid)
    if starttime_ticks is None:
        return None
    btime = _read_proc_boot_time()
    if btime is None:
        return None
    try:
        clk_tck = os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError):
        return None
    if clk_tck <= 0:
        return None
    return btime + (starttime_ticks / float(clk_tck))


def _is_expected_executable_name(name: str) -> bool:
    normalized = name.strip().lower()
    if normalized.endswith(" (deleted)"):
        normalized = normalized[: -len(" (deleted)")].strip()
    if normalized.endswith(".exe"):
        normalized = normalized[:-4]
    return normalized in _EXPECTED_EXECUTABLE_BASENAMES or bool(
        _PYTHON_EXECUTABLE_RE.fullmatch(normalized)
    )


def _has_expected_executable(pid: int) -> bool:
    """Return True if `pid`'s executable matches an expected LocalColab/SSH/Python binary."""
    if pid <= 0:
        return False
    if not Path("/proc").is_dir():
        return True
    try:
        exe_target = os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return False
    return _is_expected_executable_name(Path(exe_target).name)


def _is_verified_tracked_pid(
    pid: int,
    *,
    expected_starttime: int | None = None,
    max_start_epoch: float | None = None,
    verify_executable: bool = True,
) -> bool:
    """Verify `pid` is live and matches recorded start time / expected executable."""
    if pid <= 0 or pid == os.getpid():
        return False
    if not is_pid_alive(pid):
        return False
    if Path("/proc").is_dir():
        if expected_starttime is not None:
            actual_starttime = read_proc_starttime(pid)
            if actual_starttime is None or actual_starttime != expected_starttime:
                return False
        elif max_start_epoch is not None:
            actual_start_epoch = read_proc_start_epoch(pid)
            if actual_start_epoch is None or actual_start_epoch > max_start_epoch:
                return False
        if verify_executable and not _has_expected_executable(pid):
            return False
    return True


def is_pid_alive(pid: int) -> bool:
    """Return True if `pid` currently exists and is not a Linux zombie/dead process."""
    if pid <= 0:
        return False
    if Path("/proc").is_dir():
        stat_info = _read_proc_stat(pid)
        if stat_info is None:
            return False
        state, _ = stat_info
        return state not in {"Z", "X"}
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _pgid_has_live_processes(pgid: int, *, min_starttime: int | None = None) -> bool:
    """Return True if any non-zombie process belongs to process group `pgid`."""
    if pgid <= 0:
        return False
    proc_root = Path("/proc")
    if proc_root.is_dir():
        if min_starttime is not None:
            leader_details = _read_proc_stat_full(pgid)
            if (
                leader_details is not None
                and leader_details[0] not in {"Z", "X"}
                and leader_details[2] != min_starttime
            ):
                return False
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            details = _read_proc_stat_full(int(entry.name))
            if details is None:
                continue
            state, proc_pgid, proc_starttime = details
            if proc_pgid == pgid and state not in {"Z", "X"}:
                if min_starttime is not None and proc_starttime < min_starttime:
                    continue
                return True
        return False

    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _wait_for_pgid_exit(pgid: int, *, timeout: float, min_starttime: int | None = None) -> bool:
    """Wait up to `timeout` seconds for all live processes in `pgid` to exit."""
    deadline = time.monotonic() + max(0.0, timeout)
    while _pgid_has_live_processes(pgid, min_starttime=min_starttime):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.02, remaining))
    return True


def list_active_forwarder_pids() -> list[int]:
    """Return exact PIDs of currently running registered `SshLoopbackForwarder` instances."""
    with _ACTIVE_FORWARDERS_LOCK:
        forwarders = list(_ACTIVE_FORWARDERS)
    pids: list[int] = []
    seen: set[int] = set()
    for forwarder in forwarders:
        pid = forwarder.pid
        if pid is not None and pid not in seen and forwarder.is_running():
            seen.add(pid)
            pids.append(pid)
    return pids


def check_tracked_pids_alive(
    pids: Sequence[int],
    *,
    expected_starttimes: Mapping[int, int] | None = None,
    max_start_epoch: float | None = None,
    verify_executable: bool = False,
) -> list[int]:
    """Return the deduplicated subset of tracked `pids` that are still alive."""
    starttimes = expected_starttimes or {}
    should_verify = (
        expected_starttimes is not None or max_start_epoch is not None or verify_executable
    )
    alive: list[int] = []
    seen: set[int] = set()
    for pid in pids:
        if pid <= 0 or pid in seen:
            continue
        seen.add(pid)
        if should_verify:
            if _is_verified_tracked_pid(
                pid,
                expected_starttime=starttimes.get(pid),
                max_start_epoch=max_start_epoch,
                verify_executable=verify_executable,
            ):
                alive.append(pid)
        elif is_pid_alive(pid):
            alive.append(pid)
    return alive


def _reap_if_child(pid: int) -> None:
    try:
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass


def _signal_exact_pid_or_pgid(
    pid: int,
    sig: signal.Signals,
    *,
    expected_starttime: int | None = None,
    max_start_epoch: float | None = None,
    verify_executable: bool = True,
) -> None:
    if not _is_verified_tracked_pid(
        pid,
        expected_starttime=expected_starttime,
        max_start_epoch=max_start_epoch,
        verify_executable=verify_executable,
    ):
        return
    try:
        own_pgid = os.getpgid(0)
    except OSError:
        own_pgid = -1
    try:
        target_pgid = os.getpgid(pid)
    except OSError:
        target_pgid = -1

    if target_pgid > 0 and target_pgid == pid and target_pgid != own_pgid:
        try:
            os.killpg(target_pgid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass

    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def terminate_tracked_pids(
    pids: Sequence[int],
    *,
    timeout: float = 3.0,
    expected_starttimes: Mapping[int, int] | None = None,
    max_start_epoch: float | None = None,
) -> tuple[list[int], list[int]]:
    """Terminate verified tracked PIDs cleanly via `SIGTERM`, escalating to `SIGKILL`.

    Verifies `/proc/<pid>/stat` start time (when recorded or via `max_start_epoch`)
    and expected executable (`ssh`/`colab`/`localcolab`/`python`) before signaling.
    Returns `(terminated_pids, remaining_alive_pids)`. Never kills the current
    process or broad process patterns.
    """
    current_pid = os.getpid()
    starttimes = expected_starttimes or {}
    targets: list[int] = []
    verified_starttimes: dict[int, int | None] = {}
    seen: set[int] = set()
    for pid in pids:
        if pid <= 0 or pid == current_pid or pid in seen:
            continue
        seen.add(pid)
        expected_st = starttimes.get(pid)
        if _is_verified_tracked_pid(
            pid,
            expected_starttime=expected_st,
            max_start_epoch=max_start_epoch,
            verify_executable=True,
        ):
            targets.append(pid)
            verified_starttimes[pid] = (
                expected_st if expected_st is not None else read_proc_starttime(pid)
            )

    if not targets:
        return ([], [])

    for pid in targets:
        _signal_exact_pid_or_pgid(
            pid,
            signal.SIGTERM,
            expected_starttime=verified_starttimes[pid],
            max_start_epoch=max_start_epoch,
            verify_executable=True,
        )

    def _still_same_alive(pid: int) -> bool:
        return _is_verified_tracked_pid(
            pid,
            expected_starttime=verified_starttimes[pid],
            max_start_epoch=max_start_epoch,
            verify_executable=verified_starttimes[pid] is None,
        )

    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        for pid in targets:
            _reap_if_child(pid)
        survivors = [pid for pid in targets if _still_same_alive(pid)]
        if not survivors:
            return (targets, [])
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.02, remaining))

    for pid in survivors:
        _signal_exact_pid_or_pgid(
            pid,
            signal.SIGKILL,
            expected_starttime=verified_starttimes[pid],
            max_start_epoch=max_start_epoch,
            verify_executable=verified_starttimes[pid] is None,
        )

    kill_deadline = time.monotonic() + min(1.0, max(0.2, timeout))
    while True:
        for pid in survivors:
            _reap_if_child(pid)
        still_alive = [pid for pid in targets if _still_same_alive(pid)]
        if not still_alive or time.monotonic() >= kill_deadline:
            break
        time.sleep(0.02)

    terminated = [pid for pid in targets if pid not in still_alive]
    return (terminated, still_alive)


def _validate_loopback_host(host: str) -> str:
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise InvalidInputError(
            summary=f"Refusing non-loopback host '{host}'; only 127.0.0.1 or ::1 is permitted.",
            suggested_fix="Use local_host='127.0.0.1' or local_host='::1'.",
        )
    return host


def allocate_loopback_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port strictly on a loopback interface and return its number."""
    _validate_loopback_host(host)
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])
    except OSError as exc:
        raise PortUnavailableError(
            summary=f"Failed to allocate an ephemeral loopback TCP port on {host}.",
            cause=str(exc),
        ) from exc


def _probe_loopback_port_available(host: str, port: int) -> None:
    """Raise `PortUnavailableError` if `(host, port)` is already bound on loopback."""
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        if probe.connect_ex((host, port)) == 0:
            raise PortUnavailableError(
                summary=f"Local loopback port {host}:{port} is already in use.",
                cause=f"Another process is already listening on {host}:{port}.",
            )
    with socket.socket(family, socket.SOCK_STREAM) as bind_probe:
        bind_probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            bind_probe.bind((host, port))
        except OSError as exc:
            raise PortUnavailableError(
                summary=f"Local loopback port {host}:{port} is already in use.",
                cause=f"Cannot bind {host}:{port}: {exc}",
            ) from exc


def _ipv4_to_proc_hex(host: str) -> str:
    packed = socket.inet_pton(socket.AF_INET, host)
    return f"{struct.unpack('=I', packed)[0]:08X}"


def _ipv6_bytes_to_proc_hex(packed: bytes) -> str:
    words = struct.unpack("=4I", packed)
    return "".join(f"{word:08X}" for word in words)


def _ipv6_to_proc_hex(host: str) -> str:
    return _ipv6_bytes_to_proc_hex(socket.inet_pton(socket.AF_INET6, host))


def _find_linux_listening_inodes(host: str, port: int) -> tuple[set[str], set[str]] | None:
    """Return `(exact_inodes, wildcard_inodes)` listening on `(host, port)`, or `None`."""
    if sys.platform != "linux":
        return None
    hex_port = f"{port:04X}"
    if host == "127.0.0.1":
        v4_mapped_wildcard = _ipv6_bytes_to_proc_hex(b"\x00" * 10 + b"\xff\xff\x00\x00\x00\x00")
        targets: list[tuple[Path, set[str], set[str]]] = [
            (
                Path("/proc/net/tcp"),
                {_ipv4_to_proc_hex("127.0.0.1")},
                {"00000000"},
            ),
            (
                Path("/proc/net/tcp6"),
                {_ipv6_to_proc_hex("::ffff:127.0.0.1")},
                {_ipv6_to_proc_hex("::"), v4_mapped_wildcard},
            ),
        ]
    else:
        targets = [
            (
                Path("/proc/net/tcp6"),
                {_ipv6_to_proc_hex("::1")},
                {_ipv6_to_proc_hex("::")},
            ),
        ]

    exact_inodes: set[str] = set()
    wildcard_inodes: set[str] = set()
    read_any = False
    for proc_file, exact_addrs, wildcard_addrs in targets:
        try:
            lines = proc_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        read_any = True
        for line in lines[1:]:
            fields = line.split()
            if len(fields) < 10:
                continue
            ip_hex, _, port_hex = fields[1].partition(":")
            state = fields[3]
            inode = fields[9]
            if state != "0A" or port_hex.upper() != hex_port or not inode.isdigit() or inode == "0":
                continue
            upper_ip = ip_hex.upper()
            if upper_ip in exact_addrs:
                exact_inodes.add(inode)
            elif upper_ip in wildcard_addrs:
                wildcard_inodes.add(inode)
    if not read_any:
        return None
    return exact_inodes, wildcard_inodes


def _read_pid_socket_inodes(pid: int) -> set[str] | None:
    """Return socket inode strings open in `/proc/<pid>/fd`, or `None` if unavailable."""
    fd_dir = Path(f"/proc/{pid}/fd")
    try:
        entries = list(fd_dir.iterdir())
    except OSError:
        return None
    inodes: set[str] = set()
    for entry in entries:
        try:
            target = os.readlink(entry)
        except OSError:
            continue
        if target.startswith("socket:[") and target.endswith("]"):
            inodes.add(target[8:-1])
    return inodes


def _verify_listening_socket_ownership(host: str, port: int, pid: int) -> bool | None:
    """Check whether `(host, port)` listener belongs to `pid` on Linux.

    Returns:
        `True` if owned by `pid` or `/proc` inspection is unavailable,
        `False` if owned by another PID (fail closed),
        `None` if `/proc` is readable but no `TCP_LISTEN` socket matches yet.
    """
    found = _find_linux_listening_inodes(host, port)
    if found is None:
        return True
    exact_inodes, wildcard_inodes = found
    if not exact_inodes and not wildcard_inodes:
        return None
    pid_inodes = _read_pid_socket_inodes(pid)
    if pid_inodes is None:
        return True
    if exact_inodes:
        return exact_inodes.issubset(pid_inodes)
    return bool(wildcard_inodes & pid_inodes)


def _create_proxy_guard_socket() -> tuple[socket.socket | None, str]:
    """Create a parent-held abstract AF_UNIX guard socket on Linux."""
    if sys.platform != "linux" or not hasattr(socket, "AF_UNIX"):
        return None, ""
    addr = f"\0localcolab-ssh-guard-{os.getpid()}-{uuid.uuid4().hex}".encode("ascii")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        os.set_inheritable(sock.fileno(), False)
        sock.bind(addr)
        sock.listen(8)
    except OSError:
        sock.close()
        return None, ""
    return sock, addr.hex()


def _wrap_proxy_command_argv(
    proxy_argv: Sequence[str],
    *,
    guard_addr_hex: str,
    parent_pid: int,
    parent_pgid: int,
) -> list[str]:
    """Wrap `proxy_argv` with the parent-death lifecycle monitor."""
    return [
        sys.executable,
        "-c",
        _PROXY_GUARD_SCRIPT,
        guard_addr_hex,
        str(parent_pid),
        str(parent_pgid),
        *proxy_argv,
    ]


class SshLoopbackForwarder:
    """Manages a private SSH `-L <loopback>:<local>:127.0.0.1:<remote>` tunnel."""

    def __init__(
        self,
        adapter: ColabAdapterProtocol,
        session_name: str,
        *,
        local_port: int,
        remote_port: int,
        local_host: str = "127.0.0.1",
        identity: Path | None = None,
        force: bool = False,
        ssh_binary: str = "ssh",
        server_alive_interval: int | None = 15,
        server_alive_count_max: int | None = 3,
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        _validate_loopback_host(local_host)
        if not (1 <= local_port <= 65535):
            raise InvalidInputError(
                summary=f"Invalid local_port {local_port}; must be between 1 and 65535.",
                suggested_fix="Choose a valid local TCP port on 127.0.0.1 or ::1.",
            )
        if not (1 <= remote_port <= 65535):
            raise InvalidInputError(
                summary=f"Invalid remote_port {remote_port}; must be between 1 and 65535.",
                suggested_fix="Choose a valid remote TCP port on 127.0.0.1.",
            )
        if server_alive_interval is not None and server_alive_interval <= 0:
            raise InvalidInputError(
                summary=(
                    f"Invalid server_alive_interval {server_alive_interval}; "
                    "must be a positive integer."
                ),
                suggested_fix="Provide a positive ServerAliveInterval in seconds or None.",
            )
        if server_alive_count_max is not None and server_alive_count_max <= 0:
            raise InvalidInputError(
                summary=(
                    f"Invalid server_alive_count_max {server_alive_count_max}; "
                    "must be a positive integer."
                ),
                suggested_fix="Provide a positive ServerAliveCountMax or None.",
            )

        self._adapter = adapter
        self._session_name = session_name
        self._local_host = local_host
        self._local_port = local_port
        self._remote_port = remote_port
        self._identity = identity
        self._force = force
        self._ssh_binary = ssh_binary
        self._server_alive_interval = server_alive_interval
        self._server_alive_count_max = server_alive_count_max
        self._popen_factory = popen_factory
        self._proc: Any = None
        self._pid: int | None = None
        self._pgid: int | None = None
        self._starttime: int | None = None
        self._cached_stderr: str | None = None
        self._guard_sock: socket.socket | None = None

    @property
    def local_host(self) -> str:
        return self._local_host

    @property
    def local_port(self) -> int:
        return self._local_port

    @property
    def remote_port(self) -> int:
        return self._remote_port

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def pid_starttime(self) -> int | None:
        return self._starttime

    def build_ssh_argv(self) -> list[str]:
        """Build the OpenSSH loopback forward command using the adapter's proxy command."""
        proxy_argv = self._adapter.build_ssh_proxy_command(
            self._session_name,
            identity=self._identity,
            force=self._force,
        )
        proxy_cmd = shlex.join(proxy_argv).replace("%", "%%")
        bind_host = f"[{self._local_host}]" if self._local_host == "::1" else self._local_host
        argv = [
            self._ssh_binary,
            "-F",
            "/dev/null",
            "-N",
            "-L",
            f"{bind_host}:{self._local_port}:127.0.0.1:{self._remote_port}",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "GatewayPorts=no",
            "-o",
            "ForwardAgent=no",
            "-o",
            "PermitLocalCommand=no",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ControlMaster=no",
            "-o",
            "ControlPath=none",
            "-o",
            f"ProxyCommand={proxy_cmd}",
        ]
        if self._server_alive_interval is not None:
            argv.extend(["-o", f"ServerAliveInterval={self._server_alive_interval}"])
        if self._server_alive_count_max is not None:
            argv.extend(["-o", f"ServerAliveCountMax={self._server_alive_count_max}"])
        argv.append("root@colab-runtime")
        return argv

    def start(self) -> int:
        """Spawn the SSH forwarder subprocess without a shell and record its exact PID."""
        if self.is_running() and self._pid is not None:
            return self._pid

        if self._popen_factory is None:
            _probe_loopback_port_available(self._local_host, self._local_port)

        self._cached_stderr = None
        argv = self.build_ssh_argv()
        guard_sock: socket.socket | None = None
        factory = self._popen_factory or subprocess.Popen
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "shell": False,
            "start_new_session": True,
        }
        if self._popen_factory is None:
            guard_sock, guard_addr_hex = _create_proxy_guard_socket()
            try:
                parent_pgid = os.getpgid(0)
            except OSError:
                parent_pgid = -1
            proxy_argv = self._adapter.build_ssh_proxy_command(
                self._session_name,
                identity=self._identity,
                force=self._force,
            )
            guarded_proxy = _wrap_proxy_command_argv(
                proxy_argv,
                guard_addr_hex=guard_addr_hex,
                parent_pid=os.getpid(),
                parent_pgid=parent_pgid,
            )
            guarded_opt = f"ProxyCommand={shlex.join(guarded_proxy).replace('%', '%%')}"
            argv = [guarded_opt if arg.startswith("ProxyCommand=") else arg for arg in argv]
            if threading.current_thread() is threading.main_thread():
                preexec = _make_pdeathsig_preexec(os.getpid())
                if preexec is not None:
                    popen_kwargs["preexec_fn"] = preexec
        try:
            proc = factory(argv, **popen_kwargs)
        except OSError as exc:
            if guard_sock is not None:
                try:
                    guard_sock.close()
                except OSError:
                    pass
            raise SshForwardError(
                summary="Failed to start SSH loopback forwarder.",
                cause=str(exc),
            ) from exc

        self._guard_sock = guard_sock
        self._proc = proc
        self._pid = int(proc.pid)
        if self._popen_factory is None:
            self._starttime = read_proc_starttime(self._pid)
            try:
                self._pgid = os.getpgid(self._pid)
            except OSError:
                self._pgid = self._pid
        else:
            self._starttime = None
            self._pgid = self._pid

        _ensure_atexit_registered()
        with _ACTIVE_FORWARDERS_LOCK:
            _ACTIVE_FORWARDERS.add(self)
        return self._pid

    def is_running(self) -> bool:
        """Return True if the spawned SSH forwarder process is currently running."""
        return self._proc is not None and self._proc.poll() is None

    def exit_code(self) -> int | None:
        """Return the process exit code if exited, or None if running or unstarted."""
        if self._proc is None:
            return None
        rc = self._proc.poll()
        return int(rc) if rc is not None else None

    def read_stderr_excerpt(
        self,
        max_chars: int = 400,
        *,
        extra_secrets: Iterable[str] = (),
    ) -> str:
        """Read a bounded, redacted stderr excerpt only after the SSH process has exited."""
        if max_chars <= 0:
            return ""
        if self._cached_stderr is not None:
            return redact_secrets(self._cached_stderr, extra_secrets=extra_secrets)[:max_chars]
        proc = self._proc
        if proc is None or proc.poll() is None:
            return ""
        stderr = getattr(proc, "stderr", None)
        if stderr is None:
            return ""
        try:
            raw = stderr.read()
        except (OSError, ValueError):
            return ""
        if isinstance(raw, bytes):
            text = raw.decode("utf-8", errors="replace").strip()
        else:
            text = str(raw).strip()
        redacted = redact_secrets(text, extra_secrets=extra_secrets)
        self._cached_stderr = redacted
        return redacted[:max_chars]

    def wait_ready(self, timeout: float = 15.0, poll_interval: float = 0.2) -> None:
        """Wait until the forwarded loopback TCP port accepts connections or fail fast on exit."""
        if timeout < 0:
            raise InvalidInputError(
                summary=f"Invalid wait_ready timeout {timeout}; must be >= 0.",
                suggested_fix="Provide a non-negative timeout in seconds.",
            )
        if poll_interval <= 0:
            raise InvalidInputError(
                summary=f"Invalid poll_interval {poll_interval}; must be > 0.",
                suggested_fix="Provide a positive poll_interval in seconds.",
            )

        family = socket.AF_INET6 if self._local_host == "::1" else socket.AF_INET
        connect_timeout = min(0.5, max(0.05, poll_interval))
        deadline = time.monotonic() + timeout

        while True:
            if not self.is_running():
                code = self.exit_code()
                excerpt = self.read_stderr_excerpt()
                if code is None:
                    raise SshForwardError(
                        summary="SSH loopback forwarder is not running.",
                        cause="The SSH forwarder process has not started or was already stopped.",
                    )
                detail = f"exit code {code}"
                if excerpt:
                    detail = f"{detail}: {excerpt}"
                raise SshForwardError(
                    summary=f"SSH loopback forwarder exited prematurely ({detail}).",
                    cause=excerpt or f"SSH process exited with code {code}.",
                )

            try:
                with socket.socket(family, socket.SOCK_STREAM) as sock:
                    sock.settimeout(connect_timeout)
                    if sock.connect_ex((self._local_host, self._local_port)) == 0:
                        if self._pid is not None and (
                            self._popen_factory is None or isinstance(self._proc, subprocess.Popen)
                        ):
                            ownership = _verify_listening_socket_ownership(
                                self._local_host,
                                self._local_port,
                                self._pid,
                            )
                            if ownership is False:
                                raise PortUnavailableError(
                                    summary=(
                                        f"Local loopback port "
                                        f"{self._local_host}:{self._local_port} "
                                        "is bound by an unexpected process."
                                    ),
                                    cause=(
                                        f"Listening socket on "
                                        f"{self._local_host}:{self._local_port} "
                                        f"does not belong to SSH forwarder PID {self._pid}."
                                    ),
                                )
                            if ownership is True:
                                return
                        else:
                            return
            except OSError:
                pass

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_interval, remaining))

        if not self.is_running():
            code = self.exit_code()
            excerpt = self.read_stderr_excerpt()
            detail = f"exit code {code}"
            if excerpt:
                detail = f"{detail}: {excerpt}"
            raise SshForwardError(
                summary=f"SSH loopback forwarder exited prematurely ({detail}).",
                cause=excerpt or f"SSH process exited with code {code}.",
            )

        raise SshForwardError(
            summary=(
                f"Timed out waiting for SSH loopback forwarder on "
                f"{self._local_host}:{self._local_port} after {timeout:.1f}s."
            ),
            cause=(
                f"Local forwarded port {self._local_host}:{self._local_port} -> "
                f"127.0.0.1:{self._remote_port} did not accept TCP connections before timeout."
            ),
        )

    def stop(self, timeout: float = 5.0) -> None:
        """Terminate the exact SSH forwarder PID/process group cleanly."""
        guard_sock = self._guard_sock
        self._guard_sock = None
        if guard_sock is not None:
            try:
                guard_sock.close()
            except OSError:
                pass
        proc = self._proc
        pid = self._pid
        pgid = self._pgid if self._pgid is not None else pid
        starttime = self._starttime
        if proc is None:
            self._pid = None
            self._pgid = None
            self._starttime = None
            with _ACTIVE_FORWARDERS_LOCK:
                _ACTIVE_FORWARDERS.discard(self)
            return

        try:
            proc_running = proc.poll() is None
            pgid_live = (
                self._popen_factory is None
                and pgid is not None
                and _pgid_has_live_processes(pgid, min_starttime=starttime)
            )
            if proc_running or pgid_live:
                deadline = time.monotonic() + max(0.0, timeout)
                self._signal_process(proc, pgid, signal.SIGTERM, starttime=starttime)
                if proc_running:
                    try:
                        proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        pass
                if self._popen_factory is None and pgid is not None:
                    remaining = max(0.0, deadline - time.monotonic())
                    if remaining > 0 and _pgid_has_live_processes(pgid, min_starttime=starttime):
                        _wait_for_pgid_exit(pgid, timeout=remaining, min_starttime=starttime)

                still_running = proc.poll() is None
                still_pgid_live = (
                    self._popen_factory is None
                    and pgid is not None
                    and _pgid_has_live_processes(pgid, min_starttime=starttime)
                )
                if still_running or still_pgid_live:
                    self._signal_process(proc, pgid, signal.SIGKILL, starttime=starttime)
                    if still_running:
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                    if still_pgid_live and pgid is not None:
                        _wait_for_pgid_exit(pgid, timeout=1.0, min_starttime=starttime)
        finally:
            if self._cached_stderr is None and proc.poll() is not None:
                self.read_stderr_excerpt(max_chars=2000)
            stderr = getattr(proc, "stderr", None)
            if stderr is not None and hasattr(stderr, "close"):
                try:
                    stderr.close()
                except Exception:
                    pass
            self._proc = None
            self._pid = None
            self._pgid = None
            self._starttime = None
            with _ACTIVE_FORWARDERS_LOCK:
                _ACTIVE_FORWARDERS.discard(self)

    def _signal_process(
        self,
        proc: Any,
        pgid: int | None,
        sig: signal.Signals,
        *,
        starttime: int | None = None,
    ) -> None:
        if self._popen_factory is None and pgid is not None:
            try:
                own_pgid = os.getpgid(0)
            except OSError:
                own_pgid = -1
            if pgid > 0 and pgid != own_pgid:
                pgid_reused = False
                if starttime is not None and proc.poll() is not None and Path("/proc").is_dir():
                    leader_details = _read_proc_stat_full(pgid)
                    if (
                        leader_details is not None
                        and leader_details[0] not in {"Z", "X"}
                        and leader_details[2] != starttime
                    ):
                        pgid_reused = True
                if not pgid_reused:
                    try:
                        os.killpg(pgid, sig)
                        return
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError, OSError):
            pass

    def __enter__(self) -> SshLoopbackForwarder:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class InferenceTunnel:
    """Dedicated private SSH loopback tunnel forwarding to remote `llama-server`."""

    def __init__(self, forwarder: SshLoopbackForwarder) -> None:
        self._forwarder = forwarder
        self._stopped_intentionally = False

    @property
    def upstream_host(self) -> str:
        return self._forwarder.local_host

    @property
    def upstream_port(self) -> int:
        return self._forwarder.local_port

    @property
    def remote_port(self) -> int:
        return self._forwarder.remote_port

    @property
    def pid(self) -> int | None:
        return self._forwarder.pid

    @property
    def pid_starttime(self) -> int | None:
        return self._forwarder.pid_starttime

    @property
    def forwarder(self) -> SshLoopbackForwarder:
        return self._forwarder

    def is_running(self) -> bool:
        """Return True if the dedicated inference SSH forwarder process is running."""
        return self._forwarder.is_running()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the dedicated inference SSH forwarder cleanly."""
        self._stopped_intentionally = True
        self._forwarder.stop(timeout=timeout)

    def describe_disconnect(self) -> str:
        """Return a human-readable diagnostic explaining the tunnel's disconnect state."""
        if self._stopped_intentionally:
            return (
                f"Inference SSH tunnel ({self.upstream_host}:{self.upstream_port} -> "
                f"127.0.0.1:{self.remote_port}) was stopped."
            )
        if self.is_running():
            return (
                f"Inference SSH tunnel ({self.upstream_host}:{self.upstream_port} -> "
                f"127.0.0.1:{self.remote_port}) is currently running."
            )
        code = self._forwarder.exit_code()
        excerpt = self._forwarder.read_stderr_excerpt()
        if code is not None:
            msg = (
                f"Inference SSH tunnel ({self.upstream_host}:{self.upstream_port} -> "
                f"127.0.0.1:{self.remote_port}) exited unexpectedly with code {code}"
            )
            return f"{msg}: {excerpt}" if excerpt else f"{msg}."
        return (
            f"Inference SSH tunnel ({self.upstream_host}:{self.upstream_port} -> "
            f"127.0.0.1:{self.remote_port}) is not running."
        )

    def __enter__(self) -> InferenceTunnel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


_AUTH_SSH_MARKERS: tuple[str, ...] = (
    "permission denied",
    "authentication failed",
    "publickey",
    "auth fail",
    "no supported authentication methods",
    "sign_and_send_pubkey",
    "host key verification failed",
    "ssh-rsa",
)
_PORT_COLLISION_MARKERS: tuple[str, ...] = (
    "address already in use",
    "cannot listen to port",
    "could not request local forwarding",
    "channel_setup_fwd_listener",
    "already in use",
    "cannot bind",
)
_FORWARD_SSH_MARKERS: tuple[str, ...] = (
    *_PORT_COLLISION_MARKERS,
    "administratively prohibited",
    "port forwarding failed",
    "not owned by",
    "unexpected process",
)
_CONNECT_SSH_MARKERS: tuple[str, ...] = (
    "connection refused",
    "connection timed out",
    "timed out",
    "connection closed",
    "connection reset",
    "proxycommand",
    "kex_exchange_identification",
    "no route to host",
    "network is unreachable",
)


def _classify_ssh_failure_step(text: str, *, default_step: str = "connect") -> str:
    lower = text.lower()
    if any(marker in lower for marker in _AUTH_SSH_MARKERS):
        return "auth"
    if any(marker in lower for marker in _FORWARD_SSH_MARKERS):
        return "forward"
    if any(marker in lower for marker in _CONNECT_SSH_MARKERS):
        return "connect"
    return default_step


def _is_port_collision(exc: BaseException, stderr_text: str) -> bool:
    if isinstance(exc, PortUnavailableError):
        return True
    combined = f"{exc}\n{stderr_text}".lower()
    return any(marker in combined for marker in _PORT_COLLISION_MARKERS)


def establish_loopback_tunnel(
    adapter: ColabAdapterProtocol,
    session_name: str,
    *,
    remote_port: int,
    local_host: str = "127.0.0.1",
    local_port: int | None = None,
    allow_port_fallback: bool | None = None,
    identity: Path | None = None,
    force: bool = False,
    ssh_binary: str = "ssh",
    server_alive_interval: int | None = 15,
    server_alive_count_max: int | None = 3,
    total_budget: float = 45.0,
    attempt_timeout: float = 15.0,
    initial_backoff: float = 0.5,
    max_backoff: float = 4.0,
    max_attempts: int = 4,
    probe_timeout: float = 5.0,
    wait_remote_ready: Callable[[], None] | None = None,
    probe: Callable[[int], None] | None = None,
    popen_factory: Callable[..., Any] | None = None,
    forwarder_cls: type[SshLoopbackForwarder] = SshLoopbackForwarder,
    port_allocator: Callable[[str], int] | None = None,
    wait_ready_fallback: Callable[[int, float], None] | None = None,
    extra_secrets: Iterable[str] = (),
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> SshLoopbackForwarder:
    """Establish a private SSH loopback tunnel with readiness wait, retry/backoff, and probe."""
    _validate_loopback_host(local_host)
    if total_budget <= 0:
        raise InvalidInputError(
            summary=f"Invalid total_budget {total_budget}; must be > 0.",
            suggested_fix="Provide a positive total timeout budget in seconds.",
        )
    if attempt_timeout <= 0:
        raise InvalidInputError(
            summary=f"Invalid attempt_timeout {attempt_timeout}; must be > 0.",
            suggested_fix="Provide a positive per-attempt timeout in seconds.",
        )
    if max_attempts < 1:
        raise InvalidInputError(
            summary=f"Invalid max_attempts {max_attempts}; must be >= 1.",
            suggested_fix="Provide max_attempts >= 1.",
        )

    fallback_enabled = (local_port is None) if allow_port_fallback is None else allow_port_fallback
    secrets_tuple = tuple(extra_secrets)
    allocator = port_allocator or allocate_loopback_port

    if wait_remote_ready is not None:
        wait_remote_ready()

    start_time = monotonic_fn()
    deadline = start_time + total_budget
    backoff = max(0.05, initial_backoff)

    last_step = "connect"
    last_stderr = ""
    last_exc: Exception | None = None
    last_port = local_port if local_port is not None else 0
    attempts_made = 0
    current_port = local_port

    while attempts_made < max_attempts:
        remaining_budget = deadline - monotonic_fn()
        if attempts_made > 0 and remaining_budget <= 0:
            break

        attempts_made += 1
        if current_port is None:
            current_port = allocator(local_host)
        last_port = current_port

        fwd_kwargs: dict[str, Any] = {
            "local_port": current_port,
            "remote_port": remote_port,
            "local_host": local_host,
            "identity": identity,
            "force": force,
            "ssh_binary": ssh_binary,
            "server_alive_interval": server_alive_interval,
            "server_alive_count_max": server_alive_count_max,
        }
        if popen_factory is not None:
            fwd_kwargs["popen_factory"] = popen_factory
        forwarder = forwarder_cls(adapter, session_name, **fwd_kwargs)

        failed_step = "connect"
        try:
            forwarder.start()

            step_timeout = max(0.05, min(attempt_timeout, max(0.05, deadline - monotonic_fn())))
            if hasattr(forwarder, "wait_ready"):
                forwarder.wait_ready(timeout=step_timeout)
            elif wait_ready_fallback is not None:
                wait_ready_fallback(current_port, step_timeout)

            if probe is not None:
                failed_step = "probe"
                probe_deadline = min(deadline, monotonic_fn() + max(0.2, probe_timeout))
                while True:
                    if hasattr(forwarder, "is_running") and not forwarder.is_running():
                        code = forwarder.exit_code() if hasattr(forwarder, "exit_code") else None
                        excerpt = (
                            forwarder.read_stderr_excerpt(extra_secrets=secrets_tuple)
                            if hasattr(forwarder, "read_stderr_excerpt")
                            else ""
                        )
                        detail = f"exit code {code}" if code is not None else "exited"
                        if excerpt:
                            detail = f"{detail}: {excerpt}"
                        raise SshForwardError(
                            summary=f"SSH loopback forwarder exited during probe ({detail}).",
                            cause=excerpt or f"SSH forwarder exited ({detail}).",
                        )
                    try:
                        probe(current_port)
                        break
                    except AgentMismatchError:
                        raise
                    except Exception:
                        probe_rem = probe_deadline - monotonic_fn()
                        if probe_rem <= 0:
                            raise
                        sleep_fn(min(0.25, probe_rem))

            return forwarder
        except (InvalidInputError, AgentMismatchError):
            forwarder.stop()
            raise
        except Exception as exc:
            forwarder.stop()
            last_exc = exc
            stderr_excerpt = (
                forwarder.read_stderr_excerpt(extra_secrets=secrets_tuple)
                if hasattr(forwarder, "read_stderr_excerpt")
                else ""
            )
            stderr_excerpt = redact_secrets(stderr_excerpt, extra_secrets=secrets_tuple)
            if stderr_excerpt:
                last_stderr = stderr_excerpt

            exc_detail = redact_secrets(str(exc), extra_secrets=secrets_tuple)
            if failed_step == "probe" and not stderr_excerpt:
                last_step = "probe"
            else:
                combined_diag = "\n".join(part for part in (stderr_excerpt, exc_detail) if part)
                last_step = _classify_ssh_failure_step(combined_diag, default_step=failed_step)

            collision = _is_port_collision(exc, stderr_excerpt)
            if collision and not fallback_enabled:
                if isinstance(exc, PortUnavailableError):
                    raise
                detail_msg = last_stderr or exc_detail or "Port binding failed."
                raise SshForwardError(
                    summary=(
                        f"SSH loopback tunnel failed at step 'forward' on "
                        f"{local_host}:{current_port} -> 127.0.0.1:{remote_port}: {detail_msg}"
                    ),
                    cause=detail_msg,
                    recovery_attempted=(
                        f"Stopped local SSH forwarder after port collision on "
                        f"{local_host}:{current_port}."
                    ),
                    runtime_may_be_active=True,
                ) from exc

            if collision and fallback_enabled:
                last_step = "forward"
                current_port = None
                continue

            if attempts_made >= max_attempts:
                break
            rem = deadline - monotonic_fn()
            if rem <= 0:
                break
            sleep_fn(min(backoff, rem))
            backoff = min(max_backoff, backoff * 2.0)

    detail_parts: list[str] = []
    if last_stderr:
        detail_parts.append(f"ssh stderr: {last_stderr}")
    if last_exc is not None:
        redacted_exc = redact_secrets(
            getattr(last_exc, "cause", None) or str(last_exc),
            extra_secrets=secrets_tuple,
        )
        if redacted_exc and redacted_exc not in last_stderr:
            detail_parts.append(redacted_exc)
    cause_text = "; ".join(detail_parts) or "Tunnel did not become reachable before budget expired."

    raise SshForwardError(
        summary=(
            f"SSH loopback tunnel failed at step '{last_step}' for "
            f"{local_host}:{last_port} -> 127.0.0.1:{remote_port} "
            f"after {attempts_made} attempt(s)."
        ),
        cause=cause_text,
        recovery_attempted=(
            f"Stopped local SSH forwarder after {attempts_made} attempt(s) "
            f"within {total_budget:.1f}s budget."
        ),
        runtime_may_be_active=True,
    ) from last_exc


def open_inference_tunnel(
    adapter: ColabAdapterProtocol,
    session_name: str,
    *,
    remote_port: int = 8081,
    local_host: str = "127.0.0.1",
    local_port: int | None = None,
    allow_port_fallback: bool | None = None,
    identity: Path | None = None,
    force: bool = False,
    ready_timeout: float = 15.0,
    total_budget: float | None = None,
    probe: Callable[[int], None] | None = None,
    extra_secrets: Iterable[str] = (),
    popen_factory: Callable[..., Any] | None = None,
) -> InferenceTunnel:
    """Open and wait for a dedicated SSH loopback tunnel to remote `llama-server`."""
    _validate_loopback_host(local_host)
    if total_budget is not None:
        effective_budget = total_budget
    elif ready_timeout >= 15.0:
        effective_budget = 45.0
    else:
        effective_budget = max(0.05, ready_timeout)

    attempt_timeout = min(max(0.05, ready_timeout), 15.0)
    forwarder = establish_loopback_tunnel(
        adapter,
        session_name,
        remote_port=remote_port,
        local_host=local_host,
        local_port=local_port,
        allow_port_fallback=allow_port_fallback,
        identity=identity,
        force=force,
        total_budget=effective_budget,
        attempt_timeout=attempt_timeout,
        probe=probe,
        extra_secrets=extra_secrets,
        popen_factory=popen_factory,
    )
    return InferenceTunnel(forwarder)


class AgentHttpsClient:
    """Authenticated pinned-TLS loopback HTTPS client for the in-Colab Agent."""

    def __init__(
        self,
        *,
        port: int,
        control_secret: str,
        server_cert_pem: str,
        host: str = "127.0.0.1",
        timeout: float = 60.0,
    ) -> None:
        if host not in _ALLOWED_LOOPBACK_HOSTS:
            raise InvalidInputError(
                summary=f"Refusing to connect Agent client to non-loopback host '{host}'.",
                cause="Agent HTTPS client must connect strictly to loopback (127.0.0.1 or ::1).",
                suggested_fix="Use host='127.0.0.1' for the LocalColab Agent client.",
            )
        if not (1 <= port <= 65535):
            raise InvalidInputError(
                summary=f"Invalid Agent port {port}; must be between 1 and 65535.",
                suggested_fix="Provide the loopback TCP port where the Agent is listening.",
            )
        if not control_secret:
            raise InvalidInputError(
                summary="Agent HTTPS client requires a non-empty control secret.",
                suggested_fix="Provide the per-session control secret.",
            )
        if not server_cert_pem.strip():
            raise InvalidInputError(
                summary="Agent HTTPS client requires a pinned server certificate PEM.",
                suggested_fix="Provide the ephemeral TLS certificate returned by Agent startup.",
            )

        self._host = host
        self._port = port
        self._control_secret = control_secret
        self._timeout = timeout

        ssl_ctx = ssl.create_default_context(cadata=server_cert_pem)
        ssl_ctx.check_hostname = True
        ssl_ctx.verify_mode = ssl.CERT_REQUIRED
        self._ssl_ctx = ssl_ctx

    def _open_connection(self, *, timeout: float | None = None) -> http.client.HTTPSConnection:
        return http.client.HTTPSConnection(
            self._host,
            self._port,
            timeout=self._timeout if timeout is None else timeout,
            context=self._ssl_ctx,
        )

    def _auth_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {CONTROL_SECRET_HEADER: self._control_secret}
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def _validate_build_id(build_id: str) -> None:
        if not BUILD_ID_RE.fullmatch(build_id):
            raise InvalidInputError(
                summary=f"Invalid build_id '{build_id}'.",
                suggested_fix="Use a build_id containing only [A-Za-z0-9._-].",
            )

    @staticmethod
    def _raise_for_control_error(response: ControlResponse) -> None:
        category = response.error_category or ErrorCategory.INTERNAL_ERROR.value
        message = response.error_message or "Agent control request failed."
        if category == ErrorCategory.AGENT_MISMATCH.value:
            raise AgentMismatchError(summary=message)
        if category == ErrorCategory.BUILD_FAILURE.value:
            raise BuildFailureError(summary=message)
        if category == ErrorCategory.CACHE_CORRUPT.value:
            raise CacheCorruptError(summary=message)
        if category == ErrorCategory.DRIVE_UPLOAD_FAILURE.value:
            raise DriveUploadError(summary=message)
        if category == ErrorCategory.GATED_MODEL_ACCESS.value:
            raise GatedModelAccessError(summary=message)
        if category == ErrorCategory.DOWNLOAD_FAILURE.value:
            raise ModelDownloadError(summary=message)
        if category == ErrorCategory.INSUFFICIENT_RESOURCES.value:
            raise InsufficientResourcesError(summary=message)
        if category == ErrorCategory.OOM_EXHAUSTED.value:
            raise OomExhaustedError(summary=message)
        if category == ErrorCategory.SERVER_STARTUP_FAILURE.value:
            raise ServerStartupError(summary=message)
        if category == ErrorCategory.INVALID_INPUT.value:
            raise InvalidInputError(
                summary=message,
                suggested_fix="Check the request parameters and retry.",
            )
        raise LocalColabError(
            category=ErrorCategory.INTERNAL_ERROR,
            summary=message,
            suggested_fix="Inspect LocalColab logs and retry.",
            runtime_may_be_active=True,
        )

    def _send_control(
        self,
        action: ControlAction,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> ControlResponse:
        request = ControlRequest(
            protocol_version=PROTOCOL_VERSION,
            request_id=uuid.uuid4().hex,
            action=action,
            payload=payload or {},
        )
        body = request.model_dump_json().encode("utf-8")
        conn = self._open_connection(timeout=timeout)
        try:
            conn.request(
                "POST",
                "/v1/control",
                body=body,
                headers=self._auth_headers(
                    {
                        "Content-Type": "application/json",
                        "Content-Length": str(len(body)),
                    }
                ),
            )
            resp = conn.getresponse()
            raw_body = resp.read()
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            raise SshForwardError(
                summary="Failed to communicate with the LocalColab Agent over loopback HTTPS.",
                cause=str(exc),
            ) from exc
        finally:
            conn.close()

        if resp.status == 401:
            raise AgentMismatchError(
                summary="Agent rejected the control secret (HTTP 401).",
                cause="Control secret mismatch between CLI and Agent.",
            )
        if resp.status == 400:
            error_category = None
            error_message = raw_body.decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if isinstance(parsed, dict):
                    error_category = parsed.get("error_category")
                    error_message = str(parsed.get("error_message", error_message))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
            if error_category == ErrorCategory.AGENT_MISMATCH.value:
                raise AgentMismatchError(summary=error_message)
            raise InvalidInputError(
                summary=error_message,
                suggested_fix="Ensure CLI and Agent versions match and retry.",
                exit_code=1,
            )
        if resp.status != 200:
            raise SshForwardError(
                summary=f"Agent control endpoint returned unexpected HTTP {resp.status}.",
                cause=raw_body.decode("utf-8", errors="replace"),
            )

        control_resp = parse_control_response(raw_body)
        if control_resp.request_id != request.request_id:
            raise AgentMismatchError(
                summary="Agent control response request_id did not match request.",
                cause=f"expected={request.request_id}, observed={control_resp.request_id}",
            )
        if not control_resp.ok:
            self._raise_for_control_error(control_resp)
        return control_resp

    def health(self) -> dict[str, Any]:
        """Call `GET /v1/health` and verify protocol version compatibility."""
        conn = self._open_connection()
        try:
            conn.request("GET", "/v1/health", headers=self._auth_headers())
            resp = conn.getresponse()
            raw_body = resp.read()
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            raise SshForwardError(
                summary="Failed to reach Agent health endpoint over loopback HTTPS.",
                cause=str(exc),
            ) from exc
        finally:
            conn.close()

        if resp.status == 401:
            raise AgentMismatchError(
                summary="Agent rejected the control secret on /v1/health (HTTP 401).",
            )
        if resp.status != 200:
            raise SshForwardError(
                summary=f"Agent health endpoint returned HTTP {resp.status}.",
                cause=raw_body.decode("utf-8", errors="replace"),
            )

        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidInputError(
                summary="Agent health endpoint returned malformed JSON.",
                cause=str(exc),
                suggested_fix="Ensure CLI and Agent versions match.",
                exit_code=1,
            ) from exc

        if not isinstance(data, dict):
            raise InvalidInputError(
                summary="Agent health response must be a JSON object.",
                suggested_fix="Ensure CLI and Agent versions match.",
                exit_code=1,
            )
        observed_protocol = data.get("protocol_version")
        if observed_protocol != PROTOCOL_VERSION:
            raise AgentMismatchError(
                summary=(
                    f"Unsupported Agent protocol version '{observed_protocol}' "
                    f"(expected '{PROTOCOL_VERSION}')."
                ),
            )
        return data

    def inspect_runtime(self) -> RuntimeEnvironmentInfo:
        """Inspect GPU/CUDA/toolchain/memory metadata inside the Colab runtime."""
        resp = self._send_control(ControlAction.INSPECT_RUNTIME)
        return RuntimeEnvironmentInfo.model_validate(resp.data)

    def start_build_llama(
        self, *, work_dir: str | None = None
    ) -> BuildJobStatus | CacheEntryMetadata:
        """Start an asynchronous `llama.cpp` build inside Colab and return its initial status."""
        payload: dict[str, Any] = {}
        if work_dir is not None:
            payload["work_dir"] = work_dir
        resp = self._send_control(ControlAction.BUILD_LLAMA, payload)
        if "state" in resp.data and "build_id" in resp.data:
            return BuildJobStatus.model_validate(resp.data)
        return CacheEntryMetadata.model_validate(resp.data)

    def get_build_status(
        self,
        build_id: str,
        *,
        tail_lines: int = 20,
    ) -> BuildJobStatus:
        """Poll the current status and recent `build.log` tail for an active/finished build job."""
        self._validate_build_id(build_id)
        resp = self._send_control(
            ControlAction.BUILD_STATUS,
            {"build_id": build_id, "tail_lines": tail_lines},
        )
        return BuildJobStatus.model_validate(resp.data)

    def download_build_log(self, build_id: str, dest_path: Path) -> Path:
        """Download the full `build.log` for `build_id` over loopback HTTPS."""
        self._validate_build_id(build_id)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.parent / f".{dest_path.name}.tmp"

        conn = self._open_connection()
        try:
            conn.request(
                "GET",
                f"/v1/builds/{build_id}/log",
                headers=self._auth_headers(),
            )
            resp = conn.getresponse()
            if resp.status == 401:
                resp.read()
                raise AgentMismatchError(
                    summary=(
                        "Agent rejected the control secret during build log download (HTTP 401)."
                    ),
                )
            if resp.status == 404:
                resp.read()
                raise BuildFailureError(
                    summary=f"Build log for '{build_id}' was not found on the Agent.",
                )
            if resp.status != 200:
                body = resp.read().decode("utf-8", errors="replace")
                raise SshForwardError(
                    summary=f"Build log download failed with HTTP {resp.status}.",
                    cause=body,
                )
            with tmp_path.open("wb") as handle:
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            tmp_path.unlink(missing_ok=True)
            raise SshForwardError(
                summary=f"Failed while downloading build log for '{build_id}' from Agent.",
                cause=str(exc),
            ) from exc
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        finally:
            conn.close()

        os.replace(tmp_path, dest_path)
        return dest_path

    def build_llama(
        self,
        *,
        work_dir: str | None = None,
        poll_interval: float = DEFAULT_BUILD_POLL_INTERVAL_SECONDS,
        overall_deadline_seconds: float = DEFAULT_BUILD_DEADLINE_SECONDS,
        max_consecutive_poll_errors: int = 5,
        tail_lines: int = 20,
        on_progress: Callable[[BuildJobStatus, list[str]], None] | None = None,
        log_save_path: Path | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> CacheEntryMetadata:
        """Start pinned `llama.cpp` build inside Colab and poll until completion."""
        initial = self.start_build_llama(work_dir=work_dir)
        if isinstance(initial, CacheEntryMetadata):
            return initial

        now_fn = clock or time.monotonic
        sleep_fn = sleeper or time.sleep
        deadline = now_fn() + overall_deadline_seconds
        consecutive_errors = 0
        seen_log_lines = 0

        def _emit_progress(status: BuildJobStatus) -> None:
            nonlocal seen_log_lines
            new_lines: list[str] = []
            if status.log_total_lines > seen_log_lines and status.log_tail:
                delta = status.log_total_lines - seen_log_lines
                new_lines = status.log_tail[-min(delta, len(status.log_tail)) :]
                seen_log_lines = status.log_total_lines
            if on_progress is not None:
                on_progress(status, new_lines)

        def _save_log_best_effort(build_id: str) -> str | None:
            if log_save_path is None:
                return None
            try:
                saved = self.download_build_log(build_id, log_save_path)
                return str(saved)
            except Exception:
                return None

        status = initial
        _emit_progress(status)

        while status.state == BuildJobState.RUNNING:
            if now_fn() >= deadline:
                saved_path = _save_log_best_effort(status.build_id)
                raise BuildFailureError(
                    summary=(
                        f"In-Colab llama.cpp build '{status.build_id}' exceeded the "
                        f"{overall_deadline_seconds:.0f}s overall deadline."
                    ),
                    cause=f"Last stage: {status.stage}; last progress: {status.progress}",
                    build_log_path=saved_path or status.build_log_path,
                    runtime_may_be_active=True,
                )

            sleep_fn(poll_interval)

            try:
                status = self.get_build_status(status.build_id, tail_lines=tail_lines)
                consecutive_errors = 0
            except (SshForwardError, OSError, ssl.SSLError, http.client.HTTPException) as exc:
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_poll_errors:
                    saved_path = _save_log_best_effort(status.build_id)
                    raise BuildFailureError(
                        summary=(
                            f"Lost communication with LocalColab Agent while polling build "
                            f"'{status.build_id}' ({consecutive_errors} consecutive failures)."
                        ),
                        cause=str(exc),
                        build_log_path=saved_path or status.build_log_path,
                        runtime_may_be_active=True,
                    ) from exc
                continue

            _emit_progress(status)

        saved_path = _save_log_best_effort(status.build_id)

        if status.state == BuildJobState.FAILED:
            raise BuildFailureError(
                summary=status.error_message or f"llama.cpp build '{status.build_id}' failed.",
                cause=status.error_message,
                build_log_path=saved_path or status.build_log_path,
                runtime_may_be_active=True,
            )

        if status.metadata is None:
            raise BuildFailureError(
                summary=f"Build '{status.build_id}' reported DONE without metadata.",
                build_log_path=saved_path or status.build_log_path,
                runtime_may_be_active=True,
            )
        return status.metadata

    def verify_cached_build(
        self,
        build_id: str,
        *,
        expected_archive_sha256: str,
        expected_binary_sha256: str,
    ) -> RemoteSmokeTestResult:
        """Verify and smoke-test an uploaded cached build inside Colab."""
        self._validate_build_id(build_id)
        resp = self._send_control(
            ControlAction.VERIFY_CACHED_BUILD,
            {
                "build_id": build_id,
                "expected_archive_sha256": expected_archive_sha256,
                "expected_binary_sha256": expected_binary_sha256,
            },
        )
        return RemoteSmokeTestResult.model_validate(resp.data)

    def download_build(
        self,
        build_id: str,
        dest_path: Path,
        expected_sha256: str,
    ) -> Path:
        """Stream a build archive to `.tmp`, verify SHA-256, then atomically replace `dest_path`."""
        self._validate_build_id(build_id)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.parent / f".{dest_path.name}.tmp"

        conn = self._open_connection()
        hasher = hashlib.sha256()
        try:
            conn.request(
                "GET",
                f"/v1/builds/{build_id}",
                headers=self._auth_headers(),
            )
            resp = conn.getresponse()
            if resp.status == 401:
                resp.read()
                raise AgentMismatchError(
                    summary="Agent rejected the control secret during build download (HTTP 401).",
                )
            if resp.status == 404:
                resp.read()
                raise CacheCorruptError(
                    summary=f"Build archive '{build_id}' was not found on the Agent.",
                )
            if resp.status != 200:
                body = resp.read().decode("utf-8", errors="replace")
                raise SshForwardError(
                    summary=f"Build download failed with HTTP {resp.status}.",
                    cause=body,
                )

            header_sha = resp.getheader(ARCHIVE_SHA256_HEADER)
            with tmp_path.open("wb") as handle:
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    hasher.update(chunk)
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            tmp_path.unlink(missing_ok=True)
            raise SshForwardError(
                summary=f"Failed while downloading build '{build_id}' from Agent.",
                cause=str(exc),
            ) from exc
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        finally:
            conn.close()

        actual_sha256 = hasher.hexdigest()
        if not hmac.compare_digest(actual_sha256.lower(), expected_sha256.lower()):
            tmp_path.unlink(missing_ok=True)
            raise CacheCorruptError(
                summary=f"Downloaded build '{build_id}' failed SHA-256 verification.",
                cause=f"expected={expected_sha256}, actual={actual_sha256}",
                recovery_attempted=f"Removed unverified temporary file '{tmp_path.name}'.",
            )
        if header_sha and not hmac.compare_digest(actual_sha256.lower(), header_sha.lower()):
            tmp_path.unlink(missing_ok=True)
            raise CacheCorruptError(
                summary=(f"Downloaded build '{build_id}' did not match server SHA-256 header."),
                cause=f"header={header_sha}, actual={actual_sha256}",
                recovery_attempted=f"Removed unverified temporary file '{tmp_path.name}'.",
            )

        os.replace(tmp_path, dest_path)
        return dest_path

    def upload_build(
        self,
        build_id: str,
        archive_path: Path,
        expected_sha256: str,
    ) -> None:
        """Stream a local build archive in 64 KiB chunks to the Agent with SHA-256 header."""
        self._validate_build_id(build_id)
        if not archive_path.is_file():
            raise CacheCorruptError(
                summary=f"Local build archive '{archive_path}' does not exist.",
            )

        size_bytes = archive_path.stat().st_size
        conn = self._open_connection()
        try:
            conn.putrequest("PUT", f"/v1/builds/{build_id}")
            conn.putheader(CONTROL_SECRET_HEADER, self._control_secret)
            conn.putheader(ARCHIVE_SHA256_HEADER, expected_sha256)
            conn.putheader("Content-Type", "application/gzip")
            conn.putheader("Content-Length", str(size_bytes))
            conn.endheaders()

            with archive_path.open("rb") as handle:
                while True:
                    chunk = handle.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    conn.send(chunk)

            resp = conn.getresponse()
            raw_body = resp.read()
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            raise SshForwardError(
                summary=f"Failed while uploading build '{build_id}' to Agent.",
                cause=str(exc),
            ) from exc
        finally:
            conn.close()

        if resp.status == 401:
            raise AgentMismatchError(
                summary="Agent rejected the control secret during build upload (HTTP 401).",
            )
        if resp.status == 422:
            raise CacheCorruptError(
                summary=f"Agent rejected uploaded build '{build_id}' due to SHA-256 mismatch.",
                cause=raw_body.decode("utf-8", errors="replace"),
                runtime_may_be_active=True,
            )
        if resp.status != 200:
            raise SshForwardError(
                summary=f"Build upload failed with HTTP {resp.status}.",
                cause=raw_body.decode("utf-8", errors="replace"),
            )

    def upload_to_drive(
        self,
        build_id: str,
        *,
        expected_sha256: str,
        drive_mount_dir: str = "/content/drive",
    ) -> DriveTransferResult:
        """Request optional copy of a verified build to mounted Google Drive."""
        self._validate_build_id(build_id)
        resp = self._send_control(
            ControlAction.UPLOAD_DRIVE,
            {
                "build_id": build_id,
                "expected_sha256": expected_sha256,
                "drive_mount_dir": drive_mount_dir,
            },
        )
        return DriveTransferResult.model_validate(resp.data)

    def start_model_download(
        self,
        manifest: ModelDownloadManifest,
        *,
        hf_token: str | None = None,
    ) -> ModelDownloadStatus:
        """Start an asynchronous model download inside Colab over loopback HTTPS."""
        payload: dict[str, Any] = {"manifest": manifest.model_dump(mode="json")}
        if hf_token:
            payload["hf_token"] = hf_token
        resp = self._send_control(ControlAction.DOWNLOAD_MODEL, payload)
        return ModelDownloadStatus.model_validate(resp.data)

    def get_download_status(self, download_id: str) -> ModelDownloadStatus:
        """Poll progress and verification status for an in-Colab model download."""
        resp = self._send_control(
            ControlAction.DOWNLOAD_STATUS,
            {"download_id": download_id},
        )
        return ModelDownloadStatus.model_validate(resp.data)

    def download_model(
        self,
        manifest: ModelDownloadManifest,
        *,
        hf_token: str | None = None,
        poll_interval: float = 1.0,
        overall_deadline_seconds: float = 3600.0,
        max_consecutive_poll_errors: int = 5,
        on_progress: Callable[[ModelDownloadStatus], None] | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> ModelDownloadStatus:
        """Download a GGUF model inside Colab and poll until verified completion."""
        status = self.start_model_download(manifest, hf_token=hf_token)
        if on_progress is not None:
            on_progress(status)

        now_fn = clock or time.monotonic
        sleep_fn = sleeper or time.sleep
        deadline = now_fn() + overall_deadline_seconds
        consecutive_errors = 0

        while status.state == DownloadJobState.RUNNING:
            if now_fn() >= deadline:
                raise ModelDownloadError(
                    summary=(
                        f"In-Colab model download '{status.download_id}' exceeded the "
                        f"{overall_deadline_seconds:.0f}s deadline."
                    ),
                    cause=(
                        f"Last file: {status.current_file}; "
                        f"downloaded {status.downloaded_bytes}/{status.total_bytes} bytes."
                    ),
                    runtime_may_be_active=True,
                )

            sleep_fn(poll_interval)
            try:
                status = self.get_download_status(status.download_id)
                consecutive_errors = 0
            except (SshForwardError, OSError, ssl.SSLError, http.client.HTTPException) as exc:
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_poll_errors:
                    raise ModelDownloadError(
                        summary=(
                            f"Lost communication with LocalColab Agent while polling model "
                            f"download '{status.download_id}' "
                            f"({consecutive_errors} consecutive failures)."
                        ),
                        cause=str(exc),
                        runtime_may_be_active=True,
                    ) from exc
                continue

            if on_progress is not None:
                on_progress(status)

        if status.state == DownloadJobState.FAILED:
            raise ModelDownloadError(
                summary=status.error_message
                or f"In-Colab model download '{status.download_id}' failed.",
                cause=status.error_message,
                runtime_may_be_active=True,
            )

        return status

    def start_server(
        self,
        config: LlamaServerConfig | None = None,
        *,
        build_id: str | None = None,
        model_path: str | None = None,
        mmproj_path: str | None = None,
        alias: str | None = None,
        context_length: int | None = None,
        total_ctx_size: int | None = None,
        parallel_slots: int | None = None,
        gpu_layers: int = 999,
        cache_type_k: KvCacheType = KvCacheType.F16,
        cache_type_v: KvCacheType = KvCacheType.F16,
        flash_attn: bool = True,
        batch_size: int = 2048,
        ubatch_size: int = 512,
        enable_jinja: bool = True,
        chat_template: str | None = None,
        port: int = 8081,
        host: str = "127.0.0.1",
        max_oom_attempts: int = 5,
        readiness_timeout: float = 120.0,
        poll_interval: float = 0.5,
        verify_tool_calling: bool = True,
    ) -> LlamaServerStatus:
        """Start `llama-server` on the Agent with bounded OOM recovery and readiness checks."""
        payload: dict[str, Any] = {
            "max_oom_attempts": max_oom_attempts,
            "readiness_timeout": readiness_timeout,
            "poll_interval": poll_interval,
            "verify_tool_calling": verify_tool_calling,
        }
        if config is not None:
            payload["config"] = config.model_dump(mode="json")
            if build_id is not None:
                self._validate_build_id(build_id)
                payload["build_id"] = build_id
        elif build_id is not None:
            self._validate_build_id(build_id)
            if not model_path or not alias or context_length is None or total_ctx_size is None:
                raise InvalidInputError(
                    summary="Missing required server parameters for build_id launch.",
                    suggested_fix=(
                        "Provide model_path, alias, context_length, total_ctx_size, "
                        "and parallel_slots."
                    ),
                )
            payload.update(
                {
                    "build_id": build_id,
                    "model_path": model_path,
                    "mmproj_path": mmproj_path,
                    "alias": alias,
                    "context_length": context_length,
                    "total_ctx_size": total_ctx_size,
                    "parallel_slots": parallel_slots if parallel_slots is not None else 1,
                    "gpu_layers": gpu_layers,
                    "cache_type_k": cache_type_k.value,
                    "cache_type_v": cache_type_v.value,
                    "flash_attn": flash_attn,
                    "batch_size": batch_size,
                    "ubatch_size": ubatch_size,
                    "enable_jinja": enable_jinja,
                    "chat_template": chat_template,
                    "port": port,
                    "host": host,
                }
            )
        else:
            raise InvalidInputError(
                summary="Either `config` or `build_id` must be provided to start_server.",
                suggested_fix="Pass a LlamaServerConfig or verified build_id.",
            )

        control_timeout = max(self._timeout, readiness_timeout * (max_oom_attempts + 1) + 30.0)
        resp = self._send_control(ControlAction.START_SERVER, payload, timeout=control_timeout)
        return LlamaServerStatus.model_validate(resp.data)

    def get_server_status(self) -> LlamaServerStatus:
        """Query the live status of the Agent-managed `llama-server` process."""
        resp = self._send_control(ControlAction.SERVER_STATUS)
        return LlamaServerStatus.model_validate(resp.data)

    def stop_server(self) -> LlamaServerStatus:
        """Stop the Agent-managed `llama-server` process cleanly."""
        resp = self._send_control(ControlAction.STOP_SERVER)
        return LlamaServerStatus.model_validate(resp.data)

    def download_release_build(
        self,
        build_id: str,
        *,
        url: str,
        expected_archive_sha256: str,
        expected_size_bytes: int | None = None,
        timeout: float = 600.0,
    ) -> ReleaseDownloadResult:
        """Instruct the Agent to download and verify a pinned prebuilt release over HTTPS."""
        self._validate_build_id(build_id)
        payload: dict[str, Any] = {
            "build_id": build_id,
            "url": url,
            "expected_archive_sha256": expected_archive_sha256,
        }
        if expected_size_bytes is not None:
            payload["expected_size_bytes"] = expected_size_bytes
        resp = self._send_control(
            ControlAction.DOWNLOAD_RELEASE_BUILD,
            payload,
            timeout=timeout,
        )
        return ReleaseDownloadResult.model_validate(resp.data)

    def collect_metrics(self, *, timeout: float = 15.0) -> AgentMetricsPayload:
        """Collect live GPU VRAM and `llama-server` slot metrics from the Agent."""
        resp = self._send_control(ControlAction.COLLECT_METRICS, timeout=timeout)
        return AgentMetricsPayload.model_validate(resp.data)

    def get_logs(self, *, max_lines: int = 200, timeout: float = 15.0) -> list[RemoteLogEntry]:
        """Fetch recent redacted Agent and `llama-server` log entries."""
        resp = self._send_control(
            ControlAction.GET_LOGS,
            {"max_lines": max_lines},
            timeout=timeout,
        )
        raw_entries = resp.data.get("entries", [])
        if not isinstance(raw_entries, list):
            return []
        return [RemoteLogEntry.model_validate(item) for item in raw_entries]

    def shutdown(self) -> None:
        """Request graceful shutdown of the remote Agent loopback server."""
        self._send_control(ControlAction.SHUTDOWN)
