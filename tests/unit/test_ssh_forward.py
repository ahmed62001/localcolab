"""Unit tests for SshLoopbackForwarder argv construction and PID lifecycle."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from localcolab.errors import (
    ErrorCategory,
    GatedModelAccessError,
    InsufficientResourcesError,
    InvalidInputError,
    ModelDownloadError,
    OomExhaustedError,
    ServerStartupError,
    SshForwardError,
)
from localcolab.protocol import (
    ControlAction,
    ControlResponse,
    DownloadFileSpec,
    DownloadJobState,
    LlamaServerState,
    ModelDownloadManifest,
)
from localcolab.ssh_forward import AgentHttpsClient, SshLoopbackForwarder


class _FakeAdapter:
    def __init__(self) -> None:
        self.proxy_calls: list[tuple[str, Path | None, bool]] = []

    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        self.proxy_calls.append((session_name, identity, force))
        argv = ["/usr/local/bin/colab", "ssh", session_name, "--proxy"]
        if identity is not None:
            argv.extend(["--identity", str(identity)])
        if force:
            argv.append("--force")
        return argv


class _FakePopen:
    def __init__(
        self,
        *,
        pid: int = 42424,
        timeout_on_first_wait: bool = False,
    ) -> None:
        self.pid = pid
        self._running = True
        self._timeout_on_first_wait = timeout_on_first_wait
        self.terminated = False
        self.killed = False
        self.wait_calls: list[float | None] = []

    def poll(self) -> int | None:
        return None if self._running else 0

    def terminate(self) -> None:
        self.terminated = True
        if not self._timeout_on_first_wait:
            self._running = False

    def kill(self) -> None:
        self.killed = True
        self._running = False

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls.append(timeout)
        if self._timeout_on_first_wait and not self.killed:
            raise subprocess.TimeoutExpired(cmd="ssh", timeout=timeout or 1.0)
        self._running = False
        return 0


def test_build_ssh_argv_uses_adapter_proxy_and_binds_loopback(tmp_path: Path) -> None:
    adapter = _FakeAdapter()
    identity = tmp_path / "id_ed25519"
    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-1",
        local_port=18443,
        remote_port=28443,
        identity=identity,
        force=True,
    )

    argv = forwarder.build_ssh_argv()

    assert adapter.proxy_calls == [("lc-session-1", identity, True)]
    assert argv[0] == "ssh"
    assert "-N" in argv
    assert "-L" in argv
    forward_spec = argv[argv.index("-L") + 1]
    assert forward_spec == "127.0.0.1:18443:127.0.0.1:28443"
    assert "0.0.0.0" not in " ".join(argv)
    assert "ExitOnForwardFailure=yes" in argv
    assert "ControlMaster=no" in argv
    assert "ControlPath=none" in argv
    assert any(
        arg.startswith("ProxyCommand=/usr/local/bin/colab ssh lc-session-1 --proxy") for arg in argv
    )
    assert argv[-1] == "root@colab-runtime"


def test_invalid_ports_rejected() -> None:
    adapter = _FakeAdapter()
    with pytest.raises(InvalidInputError):
        SshLoopbackForwarder(
            adapter,  # type: ignore[arg-type]
            "lc-session-1",
            local_port=0,
            remote_port=8443,
        )
    with pytest.raises(InvalidInputError):
        SshLoopbackForwarder(
            adapter,  # type: ignore[arg-type]
            "lc-session-1",
            local_port=8443,
            remote_port=70000,
        )


def test_start_and_stop_pid_lifecycle_with_mocked_popen() -> None:
    adapter = _FakeAdapter()
    fake_proc = _FakePopen(pid=51515)
    recorded_calls: list[tuple[list[str], dict[str, Any]]] = []

    def _factory(argv: list[str], **kwargs: Any) -> _FakePopen:
        recorded_calls.append((argv, kwargs))
        return fake_proc

    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-2",
        local_port=18080,
        remote_port=28080,
        popen_factory=_factory,
    )

    assert not forwarder.is_running()
    pid = forwarder.start()
    assert pid == 51515
    assert forwarder.pid == 51515
    assert forwarder.is_running()
    assert len(recorded_calls) == 1
    assert recorded_calls[0][1]["shell"] is False
    assert recorded_calls[0][1]["start_new_session"] is True

    # Calling start() again while running returns the same PID without spawning another process
    assert forwarder.start() == 51515
    assert len(recorded_calls) == 1

    forwarder.stop(timeout=3.0)
    assert fake_proc.terminated is True
    assert fake_proc.killed is False
    assert not forwarder.is_running()
    assert forwarder.pid is None


def test_stop_escalates_to_sigkill_on_timeout() -> None:
    adapter = _FakeAdapter()
    fake_proc = _FakePopen(pid=61616, timeout_on_first_wait=True)

    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-3",
        local_port=18081,
        remote_port=28081,
        popen_factory=lambda argv, **kwargs: fake_proc,
    )
    forwarder.start()
    forwarder.stop(timeout=1.0)

    assert fake_proc.terminated is True
    assert fake_proc.killed is True
    assert not forwarder.is_running()


def test_start_raises_ssh_forward_error_on_os_error() -> None:
    adapter = _FakeAdapter()

    def _failing_factory(argv: list[str], **kwargs: Any) -> Any:
        raise FileNotFoundError("ssh binary not found")

    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-4",
        local_port=18082,
        remote_port=28082,
        popen_factory=_failing_factory,
    )

    with pytest.raises(SshForwardError):
        forwarder.start()


@pytest.mark.parametrize(
    ("category", "expected_exc"),
    [
        (ErrorCategory.GATED_MODEL_ACCESS.value, GatedModelAccessError),
        (ErrorCategory.DOWNLOAD_FAILURE.value, ModelDownloadError),
        (ErrorCategory.INSUFFICIENT_RESOURCES.value, InsufficientResourcesError),
        (ErrorCategory.OOM_EXHAUSTED.value, OomExhaustedError),
        (ErrorCategory.SERVER_STARTUP_FAILURE.value, ServerStartupError),
    ],
)
def test_agent_https_client_maps_phase3_control_errors(
    category: str,
    expected_exc: type[Exception],
) -> None:
    resp = ControlResponse(
        request_id="req-1",
        ok=False,
        error_category=category,
        error_message=f"Simulated {category}",
    )
    with pytest.raises(expected_exc, match=category):
        AgentHttpsClient._raise_for_control_error(resp)


def test_agent_https_client_phase3_download_and_server_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build a client with a dummy PEM cert (only _send_control is monkeypatched here).
    import tempfile

    from localcolab.agent.transfer_server import generate_ephemeral_loopback_cert

    with tempfile.TemporaryDirectory() as tmp:
        _, _, cert_pem = generate_ephemeral_loopback_cert(Path(tmp))
        client = AgentHttpsClient(
            port=18443,
            control_secret="secret-token",
            server_cert_pem=cert_pem,
        )

    sent: list[tuple[ControlAction, dict[str, Any]]] = []
    responses = [
        ControlResponse(
            request_id="1",
            ok=True,
            data={
                "download_id": "dl-1",
                "state": DownloadJobState.RUNNING.value,
                "current_file": "model.gguf",
                "completed_files": 0,
                "total_files": 1,
                "downloaded_bytes": 50,
                "total_bytes": 100,
                "speed_bytes_per_sec": 50.0,
                "elapsed_seconds": 1.0,
            },
        ),
        ControlResponse(
            request_id="2",
            ok=True,
            data={
                "download_id": "dl-1",
                "state": DownloadJobState.DONE.value,
                "current_file": "",
                "completed_files": 1,
                "total_files": 1,
                "downloaded_bytes": 100,
                "total_bytes": 100,
                "speed_bytes_per_sec": 100.0,
                "elapsed_seconds": 1.0,
                "model_dir": "/content/models/dl-1",
                "primary_model_path": "/content/models/dl-1/model.gguf",
                "verified_files": ["model.gguf"],
            },
        ),
        ControlResponse(
            request_id="3",
            ok=True,
            data={
                "state": LlamaServerState.READY.value,
                "pid": 12345,
                "host": "127.0.0.1",
                "port": 8081,
            },
        ),
        ControlResponse(
            request_id="4",
            ok=True,
            data={"state": LlamaServerState.READY.value, "pid": 12345, "port": 8081},
        ),
        ControlResponse(
            request_id="5",
            ok=True,
            data={"state": LlamaServerState.STOPPED.value, "pid": None, "port": None},
        ),
    ]

    def fake_send(
        action: ControlAction,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> ControlResponse:
        _ = timeout
        sent.append((action, dict(payload or {})))
        return responses.pop(0)

    monkeypatch.setattr(client, "_send_control", fake_send)

    manifest = ModelDownloadManifest(
        download_id="dl-1",
        repo_id="org/model-gguf",
        revision="main",
        quant_name="Q4_K_M",
        primary_file_relative_path="model.gguf",
        files=[
            DownloadFileSpec(
                repo_path="model.gguf",
                relative_dest="model.gguf",
                url="https://huggingface.co/org/model-gguf/resolve/main/model.gguf",
                expected_size_bytes=100,
            )
        ],
        total_size_bytes=100,
    )
    progress_events: list[DownloadJobState] = []
    dl_done = client.download_model(
        manifest,
        hf_token="hf_secret_12345",
        poll_interval=0.0,
        sleeper=lambda _: None,
        on_progress=lambda st: progress_events.append(st.state),
    )
    assert dl_done.state == DownloadJobState.DONE
    assert dl_done.primary_model_path == "/content/models/dl-1/model.gguf"
    assert progress_events == [DownloadJobState.RUNNING, DownloadJobState.DONE]
    assert sent[0][0] == ControlAction.DOWNLOAD_MODEL
    assert sent[0][1]["hf_token"] == "hf_secret_12345"
    assert sent[1][0] == ControlAction.DOWNLOAD_STATUS

    srv = client.start_server(
        build_id="build-t4-001",
        model_path="/content/models/dl-1/model.gguf",
        alias="org/model-gguf",
        context_length=8192,
        total_ctx_size=32768,
        parallel_slots=4,
    )
    assert srv.state == LlamaServerState.READY
    assert sent[2][0] == ControlAction.START_SERVER
    assert sent[2][1]["build_id"] == "build-t4-001"

    assert client.get_server_status().state == LlamaServerState.READY
    assert client.stop_server().state == LlamaServerState.STOPPED


def test_open_live_agent_session_uses_cold_kernel_timeout_and_propagates_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from localcolab.agent_bundle import COLD_KERNEL_EXEC_TIMEOUT_SECONDS
    from localcolab.errors import ColabProvisioningError, ErrorCategory
    from localcolab.logging import SecretRegistry
    from localcolab.models import SessionRecord
    from localcolab.protocol import AgentArtifactManifest
    from localcolab.serve_orchestrator import _open_live_agent_session

    exec_timeouts: list[float] = []

    class _FakeLaunchAdapter:
        def exec_code(
            self,
            session_name: str,
            *,
            code: str | None = None,
            file_path: Path | None = None,
            timeout: float = 60.0,
            env: dict[str, str] | None = None,
        ) -> Any:
            _ = (session_name, code, file_path, env)
            exec_timeouts.append(timeout)
            raise ColabProvisioningError(
                summary=f"Timed out executing code on Colab session '{session_name}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                suggested_fix="Retry.",
                runtime_may_be_active=True,
            )

    monkeypatch.setattr(
        "localcolab.serve_orchestrator.AgentDeployer.deploy_and_verify",
        lambda self, adapter, session_name: AgentArtifactManifest(
            agent_version="0.1.0",
            filename="localcolab-agent-0.1.0.pyz",
            sha256="a" * 64,
            size_bytes=123,
        ),
    )

    now = datetime.now(UTC)
    rec = SessionRecord(
        session_id="sess-cold",
        colab_session_name="localcolab-cold1",
        model_input="org/model",
        created_at=now,
        updated_at=now,
    )
    with pytest.raises(ColabProvisioningError) as exc_info:
        _open_live_agent_session(
            _FakeLaunchAdapter(),  # type: ignore[arg-type]
            rec,
            SecretRegistry(),
        )
    assert exc_info.value.category == ErrorCategory.RUNTIME_DISCONNECT
    assert exec_timeouts == [COLD_KERNEL_EXEC_TIMEOUT_SECONDS]
    assert exec_timeouts[0] == 150.0


# ---------------------------------------------------------------------------
# Phase 4 tests: keepalive flags, IPv6 loopback, wait_ready, InferenceTunnel
# ---------------------------------------------------------------------------


def test_build_ssh_argv_ipv6_loopback_and_keepalive_flags() -> None:
    adapter = _FakeAdapter()
    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-ipv6",
        local_port=19001,
        remote_port=8081,
        local_host="::1",
        server_alive_interval=15,
        server_alive_count_max=3,
    )

    argv = forwarder.build_ssh_argv()

    assert argv[argv.index("-L") + 1] == "[::1]:19001:127.0.0.1:8081"
    assert "ServerAliveInterval=15" in argv
    assert "ServerAliveCountMax=3" in argv
    assert argv[-1] == "root@colab-runtime"


def test_build_ssh_argv_omits_keepalive_when_none() -> None:
    adapter = _FakeAdapter()
    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-no-ka",
        local_port=19002,
        remote_port=8081,
        server_alive_interval=None,
        server_alive_count_max=None,
    )

    argv = forwarder.build_ssh_argv()

    assert not any(arg.startswith("ServerAliveInterval=") for arg in argv)
    assert not any(arg.startswith("ServerAliveCountMax=") for arg in argv)
    assert argv[-1] == "root@colab-runtime"


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "localhost", "192.168.1.10", ""])
def test_non_loopback_host_rejected_by_forwarder_and_allocator(bad_host: str) -> None:
    from localcolab.ssh_forward import allocate_loopback_port

    adapter = _FakeAdapter()
    with pytest.raises(InvalidInputError):
        SshLoopbackForwarder(
            adapter,  # type: ignore[arg-type]
            "lc-session-bad-host",
            local_port=19003,
            remote_port=8081,
            local_host=bad_host,
        )
    with pytest.raises(InvalidInputError):
        allocate_loopback_port(bad_host)


def test_invalid_keepalive_options_rejected() -> None:
    adapter = _FakeAdapter()
    with pytest.raises(InvalidInputError):
        SshLoopbackForwarder(
            adapter,  # type: ignore[arg-type]
            "lc-session-bad-ka",
            local_port=19004,
            remote_port=8081,
            server_alive_interval=0,
        )
    with pytest.raises(InvalidInputError):
        SshLoopbackForwarder(
            adapter,  # type: ignore[arg-type]
            "lc-session-bad-ka2",
            local_port=19005,
            remote_port=8081,
            server_alive_count_max=-1,
        )


def test_exit_code_and_read_stderr_excerpt_never_read_live_pipe() -> None:
    import io

    class _StrictLiveStderr:
        def read(self) -> bytes:
            raise AssertionError("Must not read stderr while process is still running!")

    class _LiveOrDeadProc:
        def __init__(self) -> None:
            self.pid = 7777
            self.rc: int | None = None
            self.stderr: Any = _StrictLiveStderr()

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            self.rc = 0

        def kill(self) -> None:
            self.rc = -9

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            if self.rc is None:
                self.rc = 0
            return self.rc

    adapter = _FakeAdapter()
    proc = _LiveOrDeadProc()
    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-stderr",
        local_port=19006,
        remote_port=8081,
        popen_factory=lambda argv, **kwargs: proc,
    )

    assert forwarder.exit_code() is None
    assert forwarder.read_stderr_excerpt() == ""

    forwarder.start()
    assert forwarder.exit_code() is None
    assert forwarder.read_stderr_excerpt() == ""

    # Simulate process exit with stderr bytes.
    proc.rc = 255
    proc.stderr = io.BytesIO(b"  Bind to port 19006 failed: Address already in use.  \n")
    assert forwarder.exit_code() == 255
    excerpt = forwarder.read_stderr_excerpt(max_chars=30)
    assert excerpt == "Bind to port 19006 failed: Add"
    # Second call uses cached stderr rather than reading drained pipe again.
    assert forwarder.read_stderr_excerpt(max_chars=12) == "Bind to port"
    forwarder.stop()


def test_wait_ready_succeeds_when_loopback_tcp_listens() -> None:
    import socket
    import threading
    import time

    from localcolab.ssh_forward import allocate_loopback_port

    port = allocate_loopback_port("127.0.0.1")
    adapter = _FakeAdapter()
    fake_proc = _FakePopen(pid=8888)
    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-ready",
        local_port=port,
        remote_port=8081,
        popen_factory=lambda argv, **kwargs: fake_proc,
    )
    forwarder.start()

    ready_evt = threading.Event()
    stop_evt = threading.Event()

    def _delayed_listener() -> None:
        time.sleep(0.05)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", port))
            srv.listen(4)
            srv.settimeout(0.2)
            ready_evt.set()
            while not stop_evt.is_set():
                try:
                    conn, _ = srv.accept()
                    conn.close()
                except TimeoutError:
                    continue

    thread = threading.Thread(target=_delayed_listener, daemon=True)
    thread.start()
    try:
        forwarder.wait_ready(timeout=2.0, poll_interval=0.02)
    finally:
        stop_evt.set()
        thread.join(timeout=1.0)
        forwarder.stop()


def test_wait_ready_fails_fast_on_premature_exit_with_exit_code_and_stderr() -> None:
    import io

    from localcolab.ssh_forward import allocate_loopback_port

    class _DeadProc:
        def __init__(self) -> None:
            self.pid = 9991
            self.stderr = io.BytesIO(b"Permission denied (publickey).")

        def poll(self) -> int | None:
            return 255

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return 255

    port = allocate_loopback_port("127.0.0.1")
    adapter = _FakeAdapter()
    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-dead",
        local_port=port,
        remote_port=8081,
        popen_factory=lambda argv, **kwargs: _DeadProc(),
    )
    forwarder.start()

    with pytest.raises(SshForwardError) as exc_info:
        forwarder.wait_ready(timeout=5.0, poll_interval=0.5)

    msg = str(exc_info.value)
    assert "255" in msg
    assert "Permission denied (publickey)." in msg


def test_wait_ready_raises_on_timeout_when_port_never_opens() -> None:
    from localcolab.ssh_forward import allocate_loopback_port

    port = allocate_loopback_port("127.0.0.1")
    adapter = _FakeAdapter()
    fake_proc = _FakePopen(pid=9992)
    forwarder = SshLoopbackForwarder(
        adapter,  # type: ignore[arg-type]
        "lc-session-timeout",
        local_port=port,
        remote_port=8081,
        popen_factory=lambda argv, **kwargs: fake_proc,
    )
    forwarder.start()
    try:
        with pytest.raises(SshForwardError, match="Timed out waiting"):
            forwarder.wait_ready(timeout=0.06, poll_interval=0.02)
    finally:
        forwarder.stop()


def test_open_inference_tunnel_context_and_describe_disconnect() -> None:
    import socket
    import threading

    from localcolab.protocol import InferenceTunnelProtocol
    from localcolab.ssh_forward import allocate_loopback_port, open_inference_tunnel

    port = allocate_loopback_port("127.0.0.1")
    adapter = _FakeAdapter()
    fake_proc = _FakePopen(pid=13579)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(4)
        srv.settimeout(0.5)
        accept_done = threading.Event()

        def _accept_once() -> None:
            try:
                conn, _ = srv.accept()
                conn.close()
            except TimeoutError:
                pass
            finally:
                accept_done.set()

        t = threading.Thread(target=_accept_once, daemon=True)
        t.start()

        tunnel = open_inference_tunnel(
            adapter,  # type: ignore[arg-type]
            "lc-session-inf",
            remote_port=8081,
            local_host="127.0.0.1",
            local_port=port,
            ready_timeout=2.0,
            popen_factory=lambda argv, **kwargs: fake_proc,
        )
        accept_done.wait(timeout=1.0)

    proto_view: InferenceTunnelProtocol = tunnel
    assert proto_view.upstream_host == "127.0.0.1"
    assert proto_view.upstream_port == port
    assert tunnel.remote_port == 8081
    assert tunnel.pid == 13579
    assert tunnel.is_running()
    assert "running" in tunnel.describe_disconnect().lower()

    with tunnel as entered:
        assert entered is tunnel
    assert not tunnel.is_running()
    assert fake_proc.terminated is True
    assert "stopped" in tunnel.describe_disconnect().lower()


def test_open_inference_tunnel_stops_forwarder_and_never_falls_back_on_failure() -> None:
    import io

    from localcolab.ssh_forward import allocate_loopback_port, open_inference_tunnel

    class _FailingProc:
        def __init__(self) -> None:
            self.pid = 24680
            self.terminated = False
            self.killed = False
            self.stderr = io.BytesIO(b"Address already in use")

        def poll(self) -> int | None:
            return 1

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return 1

    requested_port = allocate_loopback_port("127.0.0.1")
    adapter = _FakeAdapter()
    spawned_argvs: list[list[str]] = []
    failing_proc = _FailingProc()

    def _factory(argv: list[str], **kwargs: Any) -> _FailingProc:
        _ = kwargs
        spawned_argvs.append(argv)
        return failing_proc

    with pytest.raises(SshForwardError, match="Address already in use"):
        open_inference_tunnel(
            adapter,  # type: ignore[arg-type]
            "lc-session-no-fallback",
            remote_port=8081,
            local_port=requested_port,
            ready_timeout=1.0,
            popen_factory=_factory,
        )

    assert len(spawned_argvs) == 1
    assert f"127.0.0.1:{requested_port}:127.0.0.1:8081" in spawned_argvs[0]


def test_inference_tunnel_describe_disconnect_after_unexpected_exit() -> None:
    import io

    from localcolab.ssh_forward import InferenceTunnel

    class _CrashedProc:
        def __init__(self) -> None:
            self.pid = 31337
            self.rc: int | None = None
            self.stderr = io.BytesIO(b"Connection closed by remote host")

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            self.rc = 0

        def kill(self) -> None:
            self.rc = -9

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return self.rc or 0

    proc = _CrashedProc()
    forwarder = SshLoopbackForwarder(
        _FakeAdapter(),  # type: ignore[arg-type]
        "lc-session-crash",
        local_port=19010,
        remote_port=8081,
        popen_factory=lambda argv, **kwargs: proc,
    )
    forwarder.start()
    tunnel = InferenceTunnel(forwarder)
    proc.rc = 255
    desc = tunnel.describe_disconnect()
    assert "255" in desc
    assert "Connection closed by remote host" in desc
    tunnel.stop()


def test_open_live_agent_session_disables_ssh_keepalives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json
    from datetime import UTC, datetime

    from localcolab.agent.main import build_control_handler
    from localcolab.agent.transfer_server import AgentHttpsServer, generate_ephemeral_loopback_cert
    from localcolab.logging import SecretRegistry
    from localcolab.models import ExecResult, SessionRecord
    from localcolab.protocol import AgentArtifactManifest
    from localcolab.serve_orchestrator import _open_live_agent_session
    from localcolab.ssh_forward import allocate_loopback_port

    work_dir = tmp_path / "agent_work"
    builds_dir = work_dir / "builds"
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(work_dir / "certs")
    captured_secret: dict[str, str] = {}
    captured_forwarder: dict[str, Any] = {}

    class _FakeAgentAdapter(_FakeAdapter):
        def exec_code(
            self,
            session_name: str,
            *,
            code: str | None = None,
            file_path: Path | None = None,
            timeout: float = 60.0,
            env: dict[str, str] | None = None,
        ) -> ExecResult:
            _ = (session_name, file_path, timeout)
            assert env is None
            assert code is not None
            captured_secret["code"] = code
            return ExecResult(
                returncode=0,
                stdout=json.dumps(
                    {
                        "status": "ready",
                        "host": "127.0.0.1",
                        "port": captured_forwarder["server_port"],
                        "cert_pem": cert_pem,
                    }
                ),
                stderr="",
            )

    monkeypatch.setattr(
        "localcolab.serve_orchestrator.AgentDeployer.deploy_and_verify",
        lambda self, adapter, session_name: AgentArtifactManifest(
            agent_version="0.1.0",
            filename="localcolab-agent-0.1.0.pyz",
            sha256="a" * 64,
            size_bytes=123,
        ),
    )

    import threading

    shutdown_event = threading.Event()
    control_handler = build_control_handler(
        work_dir=work_dir,
        builds_dir=builds_dir,
        shutdown_event=shutdown_event,
        allow_non_colab_for_tests=True,
    )
    # Pre-generate secret in adapter env via deterministic monkeypatch.
    monkeypatch.setattr(
        "localcolab.serve_orchestrator.generate_control_secret",
        lambda: "agent-secret-keepalive-test",
    )
    server = AgentHttpsServer(
        control_secret="agent-secret-keepalive-test",
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        control_handler=control_handler,
        host="127.0.0.1",
        port=0,
    )

    with server:
        captured_forwarder["server_port"] = server.port
        monkeypatch.setattr(
            "localcolab.serve_orchestrator._allocate_loopback_port",
            lambda: server.port,
        )

        orig_cls = SshLoopbackForwarder

        def _spy_forwarder(
            adapter: Any,
            session_name: str,
            *,
            local_port: int,
            remote_port: int,
            **kwargs: Any,
        ) -> SshLoopbackForwarder:
            captured_forwarder["kwargs"] = dict(kwargs)
            fwd = orig_cls(
                adapter,
                session_name,
                local_port=local_port,
                remote_port=remote_port,
                popen_factory=lambda argv, **kw: _FakePopen(pid=44444),
                **kwargs,
            )
            captured_forwarder["argv"] = fwd.build_ssh_argv()
            return fwd

        monkeypatch.setattr("localcolab.serve_orchestrator.SshLoopbackForwarder", _spy_forwarder)

        now = datetime.now(UTC)
        rec = SessionRecord(
            session_id="sess-ka",
            colab_session_name="localcolab-ka1",
            model_input="org/model",
            created_at=now,
            updated_at=now,
        )
        handle = _open_live_agent_session(
            _FakeAgentAdapter(),  # type: ignore[arg-type]
            rec,
            SecretRegistry(),
        )
        handle.close()

    assert "agent-secret-keepalive-test" in captured_secret["code"]
    assert captured_forwarder["kwargs"]["server_alive_interval"] is None
    assert captured_forwarder["kwargs"]["server_alive_count_max"] is None
    joined = " ".join(captured_forwarder["argv"])
    assert "ServerAliveInterval" not in joined
    assert "ServerAliveCountMax" not in joined
    _ = allocate_loopback_port


def test_open_inference_tunnel_retains_15s_3_keepalive_defaults() -> None:
    import socket
    import threading

    from localcolab.ssh_forward import allocate_loopback_port, open_inference_tunnel

    # Open a real loopback listener so wait_ready() succeeds immediately.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listen_port = int(listener.getsockname()[1])
    stop_accept = threading.Event()

    def _drain() -> None:
        listener.settimeout(0.2)
        while not stop_accept.is_set():
            try:
                conn, _ = listener.accept()
                conn.close()
            except OSError:
                continue

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    spawned_argvs: list[list[str]] = []
    fake_proc = _FakePopen(pid=55555)
    try:
        tunnel = open_inference_tunnel(
            _FakeAdapter(),  # type: ignore[arg-type]
            "lc-session-inf-ka",
            remote_port=8081,
            local_port=listen_port,
            ready_timeout=2.0,
            popen_factory=lambda argv, **kw: spawned_argvs.append(argv) or fake_proc,
        )
        tunnel.stop()
    finally:
        stop_accept.set()
        t.join(timeout=2.0)
        listener.close()

    assert len(spawned_argvs) == 1
    argv = spawned_argvs[0]
    assert "ServerAliveInterval=15" in argv
    assert "ServerAliveCountMax=3" in argv
    _ = allocate_loopback_port


# ---------------------------------------------------------------------------
# Phase 5 tests: SSH cleanup hardening, exact-PID helpers, Agent client APIs
# ---------------------------------------------------------------------------


def _write_python_wrapper(path: Path, body: str) -> Path:
    import sys

    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_real_subprocess_stop_kills_child_and_grandchild_in_pgid(tmp_path: Path) -> None:
    import sys
    import time

    from localcolab.ssh_forward import (
        check_tracked_pids_alive,
        is_pid_alive,
        list_active_forwarder_pids,
    )

    grandchild_pid_file = tmp_path / "grandchild.pid"
    wrapper = _write_python_wrapper(
        tmp_path / "ssh_wrapper.py",
        f"""
import signal
import subprocess
import sys
import time
from pathlib import Path

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
grand = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ]
)
Path({str(grandchild_pid_file)!r}).write_text(str(grand.pid), encoding="utf-8")
while True:
    time.sleep(0.5)
""",
    )

    forwarder = SshLoopbackForwarder(
        _FakeAdapter(),  # type: ignore[arg-type]
        "lc-session-pgid",
        local_port=19020,
        remote_port=8081,
        ssh_binary=str(wrapper),
    )
    child_pid = forwarder.start()
    try:
        deadline = time.monotonic() + 5.0
        while not grandchild_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert grandchild_pid_file.exists()
        grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())

        assert child_pid in list_active_forwarder_pids()
        assert check_tracked_pids_alive([child_pid, grandchild_pid]) == [child_pid, grandchild_pid]

        # Even if direct child exits first, stop() must still kill the grandchild in pgid.
        forwarder.stop(timeout=0.25)
        assert child_pid not in list_active_forwarder_pids()

        wait_dead = time.monotonic() + 3.0
        while (is_pid_alive(child_pid) or is_pid_alive(grandchild_pid)) and (
            time.monotonic() < wait_dead
        ):
            time.sleep(0.02)

        assert not is_pid_alive(child_pid)
        assert not is_pid_alive(grandchild_pid)
        assert check_tracked_pids_alive([child_pid, grandchild_pid]) == []
    finally:
        if forwarder.is_running():
            forwarder.stop(timeout=1.0)
        _ = sys.executable


@pytest.mark.skipif(
    __import__("sys").platform != "linux",
    reason="PR_SET_PDEATHSIG is Linux-specific.",
)
def test_pdeathsig_kills_child_when_parent_receives_sigkill(tmp_path: Path) -> None:
    import os
    import signal
    import sys
    import time

    from localcolab.ssh_forward import is_pid_alive

    child_pid_file = tmp_path / "ssh_child.pid"
    wrapper = _write_python_wrapper(
        tmp_path / "ssh_child.py",
        "import time\nwhile True:\n    time.sleep(0.5)\n",
    )

    parent_script = f"""
import time
from pathlib import Path
from localcolab.ssh_forward import SshLoopbackForwarder

class _Adapter:
    def build_ssh_proxy_command(self, session_name, *, identity=None, force=False):
        return ["echo", session_name]

fwd = SshLoopbackForwarder(
    _Adapter(),
    "lc-pdeathsig",
    local_port=19021,
    remote_port=8081,
    ssh_binary={str(wrapper)!r},
)
pid = fwd.start()
Path({str(child_pid_file)!r}).write_text(str(pid), encoding="utf-8")
while True:
    time.sleep(0.5)
"""
    parent = subprocess.Popen([sys.executable, "-c", parent_script])
    try:
        deadline = time.monotonic() + 5.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert child_pid_file.exists()
        ssh_child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        assert is_pid_alive(ssh_child_pid)

        # Simulate unclean parent crash (SIGKILL). Kernel PR_SET_PDEATHSIG must terminate child.
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=3.0)

        wait_dead = time.monotonic() + 3.0
        while is_pid_alive(ssh_child_pid) and time.monotonic() < wait_dead:
            time.sleep(0.02)
        assert not is_pid_alive(ssh_child_pid)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2.0)


def test_atexit_cleanup_stops_registered_forwarders() -> None:
    from localcolab.ssh_forward import (
        _cleanup_active_forwarders,
        list_active_forwarder_pids,
    )

    fake_proc = _FakePopen(pid=654321)
    forwarder = SshLoopbackForwarder(
        _FakeAdapter(),  # type: ignore[arg-type]
        "lc-session-atexit",
        local_port=19022,
        remote_port=8081,
        popen_factory=lambda argv, **kwargs: fake_proc,
    )
    pid = forwarder.start()
    assert pid in list_active_forwarder_pids()

    _cleanup_active_forwarders()

    assert fake_proc.terminated is True
    assert not forwarder.is_running()
    assert pid not in list_active_forwarder_pids()


def test_exact_pid_helpers_check_and_terminate_with_sigkill_escalation() -> None:
    import sys

    from localcolab.ssh_forward import (
        check_tracked_pids_alive,
        is_pid_alive,
        terminate_tracked_pids,
    )

    # Spawn a process that ignores SIGTERM to force SIGKILL escalation.
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
        ],
        start_new_session=True,
    )
    try:
        assert is_pid_alive(proc.pid) is True
        assert check_tracked_pids_alive([proc.pid, proc.pid, -1, 999_999_999]) == [proc.pid]

        terminated, remaining = terminate_tracked_pids([proc.pid, -5], timeout=0.15)
        assert terminated == [proc.pid]
        assert remaining == []
        assert is_pid_alive(proc.pid) is False
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_agent_https_client_phase5_methods_over_loopback_https(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from localcolab.agent.transfer_server import AgentHttpsServer, generate_ephemeral_loopback_cert
    from localcolab.protocol import (
        AgentMetricsPayload,
        ControlRequest,
        MetricQuality,
        ReleaseDownloadResult,
        RemoteLogEntry,
        generate_control_secret,
    )

    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()
    now = datetime.now(UTC)

    def _handler(req: ControlRequest) -> ControlResponse:
        if req.action == ControlAction.DOWNLOAD_RELEASE_BUILD:
            res = ReleaseDownloadResult(
                build_id=req.payload["build_id"],
                url=req.payload["url"],
                archive_sha256=req.payload["expected_archive_sha256"],
                archive_size_bytes=int(req.payload.get("expected_size_bytes", 123)),
                elapsed_seconds=1.25,
                verified=True,
            )
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data=res.model_dump(mode="json"),
            )
        if req.action == ControlAction.COLLECT_METRICS:
            metrics = AgentMetricsPayload(
                gpu_name="Tesla T4",
                vram_total_mib=15360,
                vram_used_mib=4096,
                vram_free_mib=11264,
                vram_quality=MetricQuality.MEASURED,
                agent_healthy=True,
                llama_server_state="ready",
                llama_server_pid=2222,
                llama_server_healthy=True,
                llama_slots_active=1,
                llama_slots_idle=3,
                captured_at=now,
            )
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data=metrics.model_dump(mode="json"),
            )
        if req.action == ControlAction.GET_LOGS:
            entries = [
                RemoteLogEntry(timestamp="2026-12-13T04:00:00Z", source="agent", message="started"),
                RemoteLogEntry(source="llama-server", message="slot 0 ready"),
            ]
            return ControlResponse(
                request_id=req.request_id,
                ok=True,
                data={"entries": [e.model_dump(mode="json") for e in entries]},
            )
        return ControlResponse(request_id=req.request_id, ok=False, error_message="unexpected")

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=tmp_path / "builds",
        cert_path=cert_path,
        key_path=key_path,
        control_handler=_handler,
        host="127.0.0.1",
        port=0,
    ) as server:
        client = AgentHttpsClient(
            port=server.port,
            control_secret=secret,
            server_cert_pem=cert_pem,
        )

        dl = client.download_release_build(
            "llama-v1.1.1-sm75-cuda13.0-1579b025",
            url="https://example.invalid/build.tar.gz",
            expected_archive_sha256="a" * 64,
            expected_size_bytes=456,
        )
        assert dl.verified is True
        assert dl.archive_size_bytes == 456

        metrics = client.collect_metrics()
        assert metrics.vram_quality == MetricQuality.MEASURED
        assert metrics.vram_used_mib == 4096
        assert metrics.llama_slots_active == 1

        logs = client.get_logs(max_lines=50)
        assert len(logs) == 2
        assert logs[0].source == "agent"
        assert logs[1].source == "llama-server"
