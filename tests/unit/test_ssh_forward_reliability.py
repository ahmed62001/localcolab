"""Mocked reliability and diagnostic tests for SSH loopback tunnel establishment."""

from __future__ import annotations

import io
import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from localcolab.errors import InvalidInputError, PortUnavailableError, SshForwardError
from localcolab.lifecycle import SessionLifecycle
from localcolab.models import ColabSessionInfo, SessionStatus, StopResult
from localcolab.ssh_forward import (
    SshLoopbackForwarder,
    allocate_loopback_port,
    establish_loopback_tunnel,
    open_inference_tunnel,
)
from localcolab.state import SessionStore


class _StubAdapter:
    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        if identity is not None and identity.name == "id_rsa":
            raise InvalidInputError(
                summary=f"RSA SSH key '{identity}' is not accepted by Google Colab.",
                cause="Google Colab SSH servers reject ssh-rsa keys.",
                suggested_fix="Use an ed25519 or ecdsa SSH key instead.",
            )
        return ["colab", "ssh", "--proxy-mode", "-s", session_name]

    def detect_and_verify(self) -> str:
        return "0.8.1"

    def check_auth(self) -> None:
        return None

    def normalize_gpu(self, gpu: str) -> str:
        return gpu.upper()

    def provision(
        self,
        session_name: str,
        gpu: str | None = None,
        *,
        high_mem: bool = False,
    ) -> ColabSessionInfo:
        _ = high_mem
        return ColabSessionInfo(
            name=session_name,
            endpoint="ep-123",
            hardware=gpu or "T4",
            shape="standard",
            variant="GPU",
            status="running",
        )

    def stop_session(self, session_name: str, *, endpoint: str | None = None) -> StopResult:
        _ = endpoint
        return StopResult(
            session_name=session_name,
            confirmed=True,
            message="Stopped and confirmed.",
            still_active_on_backend=False,
        )


class _FakeProc:
    def __init__(self, *, pid: int, rc: int | None = None, stderr_text: str = "") -> None:
        self.pid = pid
        self._rc = rc
        self.stderr = io.BytesIO(stderr_text.encode("utf-8"))
        self.terminated = False

    def poll(self) -> int | None:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True
        if self._rc is None:
            self._rc = 0

    def kill(self) -> None:
        self.terminated = True
        if self._rc is None:
            self._rc = -9

    def wait(self, timeout: float | None = None) -> int:
        _ = timeout
        if self._rc is None:
            self._rc = 0
        return self._rc


def _start_listener() -> tuple[socket.socket, int, threading.Event, threading.Thread]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = int(srv.getsockname()[1])
    stop_ev = threading.Event()

    def _accept_loop() -> None:
        srv.settimeout(0.1)
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
                conn.close()
            except OSError:
                continue

    t = threading.Thread(target=_accept_loop, daemon=True)
    t.start()
    return srv, port, stop_ev, t


def test_establish_tunnel_waits_remote_ready_and_retries_connect_with_backoff() -> None:
    srv, listen_port, stop_ev, thread = _start_listener()
    ready_called = False
    sleeps: list[float] = []
    procs: list[_FakeProc] = []

    def _wait_remote() -> None:
        nonlocal ready_called
        ready_called = True

    def _popen(argv: list[str], **kwargs: Any) -> _FakeProc:
        _ = (argv, kwargs)
        if len(procs) == 0:
            proc = _FakeProc(pid=1001, rc=255, stderr_text="kex_exchange_identification: reset")
        else:
            proc = _FakeProc(pid=1002, rc=None)
        procs.append(proc)
        return proc

    try:
        fwd = establish_loopback_tunnel(
            _StubAdapter(),  # type: ignore[arg-type]
            "lc-retry",
            remote_port=8081,
            local_port=listen_port,
            wait_remote_ready=_wait_remote,
            popen_factory=_popen,
            sleep_fn=sleeps.append,
            total_budget=10.0,
            attempt_timeout=1.0,
            initial_backoff=0.25,
        )
        assert ready_called is True
        assert len(procs) == 2
        assert sleeps == [0.25]
        assert procs[0].stderr.closed is True
        assert fwd.is_running()
        fwd.stop()
    finally:
        stop_ev.set()
        thread.join(timeout=2.0)
        srv.close()


def test_establish_tunnel_falls_back_to_free_local_port_on_collision() -> None:
    srv, good_port, stop_ev, thread = _start_listener()
    colliding_port = allocate_loopback_port("127.0.0.1")
    allocated = iter([colliding_port, good_port])
    attempted_ports: list[int] = []

    def _popen(argv: list[str], **kwargs: Any) -> _FakeProc:
        _ = kwargs
        fwd_spec = argv[argv.index("-L") + 1]
        local_p = int(fwd_spec.split(":")[1])
        attempted_ports.append(local_p)
        if local_p == colliding_port:
            return _FakeProc(pid=2001, rc=255, stderr_text="bind: Address already in use")
        return _FakeProc(pid=2002, rc=None)

    try:
        fwd = establish_loopback_tunnel(
            _StubAdapter(),  # type: ignore[arg-type]
            "lc-collision",
            remote_port=8081,
            port_allocator=lambda _host: next(allocated),
            popen_factory=_popen,
            total_budget=10.0,
            attempt_timeout=1.0,
        )
        assert attempted_ports == [colliding_port, good_port]
        assert fwd.local_port == good_port
        fwd.stop()
    finally:
        stop_ev.set()
        thread.join(timeout=2.0)
        srv.close()


def test_establish_tunnel_retries_probe_until_endpoint_answers() -> None:
    srv, listen_port, stop_ev, thread = _start_listener()
    probe_calls = 0

    def _probe(port: int) -> None:
        nonlocal probe_calls
        assert port == listen_port
        probe_calls += 1
        if probe_calls < 3:
            raise ConnectionResetError("EOF while agent initializes")

    try:
        fwd = establish_loopback_tunnel(
            _StubAdapter(),  # type: ignore[arg-type]
            "lc-probe-retry",
            remote_port=8081,
            local_port=listen_port,
            probe=_probe,
            probe_timeout=2.0,
            popen_factory=lambda argv, **kw: _FakeProc(pid=3001, rc=None),
            sleep_fn=lambda _s: None,
        )
        assert probe_calls == 3
        fwd.stop()
    finally:
        stop_ev.set()
        thread.join(timeout=2.0)
        srv.close()


@pytest.mark.parametrize(
    ("stderr_msg", "expected_step"),
    [
        ("Permission denied (publickey).", "auth"),
        ("Connection refused by proxy", "connect"),
        ("Could not request local forwarding.", "forward"),
    ],
)
def test_establish_tunnel_failure_names_step_and_redacts_secrets(
    stderr_msg: str,
    expected_step: str,
) -> None:
    secret = "lc_sk_super_secret_token_999"
    full_stderr = f"{stderr_msg} token={secret}"
    procs: list[_FakeProc] = []

    def _popen(argv: list[str], **kwargs: Any) -> _FakeProc:
        _ = (argv, kwargs)
        proc = _FakeProc(pid=4000 + len(procs), rc=255, stderr_text=full_stderr)
        procs.append(proc)
        return proc

    with pytest.raises(SshForwardError) as exc_info:
        establish_loopback_tunnel(
            _StubAdapter(),  # type: ignore[arg-type]
            "lc-fail-diag",
            remote_port=8081,
            max_attempts=2,
            total_budget=5.0,
            attempt_timeout=0.5,
            extra_secrets=(secret,),
            popen_factory=_popen,
            sleep_fn=lambda _s: None,
        )

    err = exc_info.value
    assert f"step '{expected_step}'" in err.summary
    assert err.cause is not None
    assert stderr_msg in err.cause
    assert secret not in err.summary
    assert secret not in err.cause
    assert "[REDACTED]" in err.cause
    assert err.runtime_may_be_active is True
    assert all(p.stderr.closed for p in procs)


def test_establish_tunnel_failure_at_probe_step_names_probe() -> None:
    srv, listen_port, stop_ev, thread = _start_listener()
    now = [0.0]

    def _monotonic() -> float:
        return now[0]

    def _sleep(sec: float) -> None:
        now[0] += sec

    def _always_fail_probe(port: int) -> None:
        _ = port
        raise TimeoutError("agent health timed out")

    try:
        with pytest.raises(SshForwardError) as exc_info:
            establish_loopback_tunnel(
                _StubAdapter(),  # type: ignore[arg-type]
                "lc-probe-fail",
                remote_port=8081,
                local_port=listen_port,
                max_attempts=2,
                total_budget=5.0,
                attempt_timeout=1.0,
                probe_timeout=0.3,
                probe=_always_fail_probe,
                popen_factory=lambda argv, **kw: _FakeProc(pid=4500, rc=None),
                sleep_fn=_sleep,
                monotonic_fn=_monotonic,
            )
        assert "step 'probe'" in exc_info.value.summary
    finally:
        stop_ev.set()
        thread.join(timeout=2.0)
        srv.close()


def test_rsa_identity_rejected_immediately_without_retries(tmp_path: Path) -> None:
    rsa_key = tmp_path / "id_rsa"
    rsa_key.write_text("dummy", encoding="utf-8")
    calls = 0

    def _popen(argv: list[str], **kwargs: Any) -> _FakeProc:
        nonlocal calls
        calls += 1
        return _FakeProc(pid=5000, rc=None)

    with pytest.raises(InvalidInputError, match="RSA"):
        establish_loopback_tunnel(
            _StubAdapter(),  # type: ignore[arg-type]
            "lc-rsa",
            remote_port=8081,
            identity=rsa_key,
            max_attempts=3,
            popen_factory=_popen,
        )
    assert calls == 0


def test_stop_preserves_cached_stderr_after_closing_pipe() -> None:
    proc = _FakeProc(pid=6001, rc=255, stderr_text="ssh: connect to host colab: timed out")
    fwd = SshLoopbackForwarder(
        _StubAdapter(),  # type: ignore[arg-type]
        "lc-stderr-cache",
        local_port=19555,
        remote_port=8081,
        popen_factory=lambda argv, **kw: proc,
    )
    fwd.start()
    fwd.stop()
    assert "timed out" in fwd.read_stderr_excerpt()


def test_tunnel_failure_triggers_lifecycle_cleanup_and_confirms_release(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "state")
    adapter = _StubAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adapter)  # type: ignore[arg-type]

    def _hook(record: Any, colab_info: Any) -> None:
        _ = colab_info
        open_inference_tunnel(
            adapter,  # type: ignore[arg-type]
            record.colab_session_name,
            remote_port=8081,
            local_port=allocate_loopback_port("127.0.0.1"),
            ready_timeout=0.2,
            popen_factory=lambda argv, **kw: _FakeProc(
                pid=7001, rc=255, stderr_text="Connection refused"
            ),
        )

    with pytest.raises(SshForwardError) as exc_info:
        lifecycle.start_session("org/model", gpu="T4", post_provision_hook=_hook)

    err = exc_info.value
    assert "step 'connect'" in err.summary
    assert err.runtime_may_be_active is False
    assert err.recovery_attempted is not None
    assert "confirmed removal" in err.recovery_attempted.lower()
    assert store.get_active() is None
    last = store.get_last()
    assert last is not None
    assert last.status == SessionStatus.FAILED


def test_port_unavailable_on_explicit_port_not_retried() -> None:
    prebound = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    prebound.bind(("127.0.0.1", 0))
    prebound.listen(1)
    port = int(prebound.getsockname()[1])
    try:
        with pytest.raises(PortUnavailableError):
            establish_loopback_tunnel(
                _StubAdapter(),  # type: ignore[arg-type]
                "lc-explicit-busy",
                remote_port=8081,
                local_port=port,
                max_attempts=3,
            )
    finally:
        prebound.close()
