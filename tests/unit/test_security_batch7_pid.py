"""Batch 7 security regression tests for LC-M20 (PID-reuse and executable safety)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from localcolab.lifecycle import SessionLifecycle
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ExecResult,
    SessionRecord,
    SessionStatus,
    StopResult,
)
from localcolab.ssh_forward import (
    SshLoopbackForwarder,
    is_pid_alive,
    read_proc_starttime,
    terminate_tracked_pids,
)
from localcolab.state import SessionStore


class _FakeStopAdapter:
    def detect_and_verify(self) -> str:
        return "0.8.1"

    def check_auth(self, *, timeout: float = 15.0) -> None:
        _ = timeout

    def check_version(self) -> str:
        return "0.8.1"

    def get_auth_guidance(self) -> str:
        return ""

    def normalize_gpu(self, gpu: str) -> str:
        return gpu.strip().upper()

    def provision(
        self,
        session_name: str,
        gpu: str | None = None,
        *,
        high_mem: bool = False,
        timeout: float = 180.0,
    ) -> ColabSessionInfo:
        _ = (gpu, high_mem, timeout)
        return ColabSessionInfo(
            name=session_name,
            endpoint="m-s-test",
            hardware="T4",
            shape="STANDARD",
            variant="GPU",
        )

    def list_sessions(self) -> list[ColabSessionInfo]:
        return []

    def get_status(self, session_name: str) -> ColabSessionInfo | None:
        _ = session_name
        return None

    def exec_code(
        self,
        session_name: str,
        *,
        code: str | None = None,
        file_path: Path | None = None,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        _ = (session_name, code, file_path, timeout, env)
        return ExecResult(returncode=0, stdout="", stderr="")

    def exec_ssh_command(
        self,
        session_name: str,
        command: Sequence[str],
        *,
        identity: Path | None = None,
        force: bool = False,
        timeout: float = 60.0,
    ) -> ExecResult:
        _ = (session_name, command, identity, force, timeout)
        return ExecResult(returncode=0, stdout="", stderr="")

    def upload_file(
        self,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout: float = 300.0,
    ) -> None:
        _ = (session_name, local_path, remote_path, timeout)

    def download_file(
        self,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        timeout: float = 300.0,
    ) -> None:
        _ = (session_name, remote_path, local_path, timeout)

    def list_files(self, session_name: str, remote_path: str = "content") -> list[str]:
        _ = (session_name, remote_path)
        return []

    def remove_file(self, session_name: str, remote_path: str) -> None:
        _ = (session_name, remote_path)

    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        _ = (identity, force)
        return ["colab", "ssh", "--proxy-mode", "-s", session_name]

    def stop_session(self, session_name: str, *, endpoint: str | None = None) -> StopResult:
        _ = endpoint
        return StopResult(
            session_name=session_name,
            confirmed=True,
            message="Stopped.",
            still_active_on_backend=False,
        )

    def mount_drive(
        self,
        session_name: str,
        mount_path: str = "/content/drive",
        *,
        timeout: float = 600.0,
    ) -> None:
        _ = (session_name, mount_path, timeout)


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("sleep") is None,
    reason="Linux /proc and sleep binary required for PID reuse verification.",
)
def test_stop_does_not_kill_pid_reused_unrelated_process(tmp_path: Path) -> None:
    """LC-M20: stale active_session.json or PID reuse must never kill unrelated processes."""
    innocent_sleep = subprocess.Popen(["sleep", "60"])
    innocent_pgroup = subprocess.Popen(["sleep", "60"], start_new_session=True)
    innocent_python = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        sleep_start = read_proc_starttime(innocent_sleep.pid)
        pgroup_start = read_proc_starttime(innocent_pgroup.pid)
        python_start = read_proc_starttime(innocent_python.pid)
        assert sleep_start is not None
        assert pgroup_start is not None
        assert python_start is not None

        # 1) Direct terminate_tracked_pids rejects unrelated executables and mismatched starttimes.
        term_unrel, rem_unrel = terminate_tracked_pids(
            [innocent_sleep.pid, innocent_pgroup.pid],
            timeout=0.2,
        )
        assert term_unrel == []
        assert rem_unrel == []

        term_py, rem_py = terminate_tracked_pids(
            [innocent_python.pid],
            timeout=0.2,
            expected_starttimes={innocent_python.pid: python_start + 999},
        )
        assert term_py == []
        assert rem_py == []

        # 2) stop_session with mismatched recorded starttimes leaves all unrelated processes alive.
        store_mismatch = SessionStore(tmp_path / "state_mismatch")
        lifecycle_mismatch = SessionLifecycle(store=store_mismatch, adapter=_FakeStopAdapter())
        stale_ts = datetime.now(UTC) - timedelta(minutes=10)
        store_mismatch.begin_provisioning(
            SessionRecord(
                session_id="sess-stale-mismatch",
                colab_session_name="localcolab-stale1",
                colab_endpoint="m-s-stale1",
                model_input="org/model",
                auth_mode=AuthMode.OAUTH2,
                status=SessionStatus.READY,
                created_at=stale_ts,
                updated_at=stale_ts,
                local_process_pid=innocent_pgroup.pid,
                local_process_starttime=pgroup_start + 999,
                tunnel_pids=[innocent_sleep.pid, innocent_python.pid],
                tunnel_pid_starttimes={
                    innocent_sleep.pid: sleep_start + 999,
                    innocent_python.pid: python_start + 999,
                },
            )
        )

        res_mismatch = lifecycle_mismatch.stop_session()
        assert res_mismatch.confirmed is True
        assert res_mismatch.terminated_local_pids == []
        assert res_mismatch.orphaned_pids == []
        assert res_mismatch.local_access_closed is True
        assert innocent_sleep.poll() is None and is_pid_alive(innocent_sleep.pid)
        assert innocent_pgroup.poll() is None and is_pid_alive(innocent_pgroup.pid)
        assert innocent_python.poll() is None and is_pid_alive(innocent_python.pid)

        # 3) Legacy active_session.json (no recorded starttimes) with stale updated_at also refuses.
        store_legacy = SessionStore(tmp_path / "state_legacy")
        lifecycle_legacy = SessionLifecycle(store=store_legacy, adapter=_FakeStopAdapter())
        store_legacy.begin_provisioning(
            SessionRecord(
                session_id="sess-stale-legacy",
                colab_session_name="localcolab-stale2",
                colab_endpoint="m-s-stale2",
                model_input="org/model",
                auth_mode=AuthMode.OAUTH2,
                status=SessionStatus.READY,
                created_at=stale_ts,
                updated_at=stale_ts,
                local_process_pid=innocent_pgroup.pid,
                tunnel_pids=[innocent_sleep.pid, innocent_python.pid],
            )
        )

        res_legacy = lifecycle_legacy.stop_session()
        assert res_legacy.confirmed is True
        assert res_legacy.terminated_local_pids == []
        assert res_legacy.orphaned_pids == []
        assert res_legacy.local_access_closed is True
        assert innocent_sleep.poll() is None and is_pid_alive(innocent_sleep.pid)
        assert innocent_pgroup.poll() is None and is_pid_alive(innocent_pgroup.pid)
        assert innocent_python.poll() is None and is_pid_alive(innocent_python.pid)
    finally:
        for proc in (innocent_sleep, innocent_pgroup, innocent_python):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)


def test_session_record_starttime_fields_backward_compatible() -> None:
    """Legacy JSON without starttime fields still validates and new fields round-trip."""
    now = datetime.now(UTC)
    legacy_json = SessionRecord(
        session_id="sess-compat",
        colab_session_name="localcolab-compat",
        model_input="org/model",
        created_at=now,
        updated_at=now,
        local_process_pid=1234,
        tunnel_pids=[5678],
    ).model_dump_json()

    parsed_legacy = SessionRecord.model_validate_json(legacy_json)
    assert parsed_legacy.local_process_starttime is None
    assert parsed_legacy.tunnel_pid_starttimes == {}

    with_ticks = SessionRecord(
        session_id="sess-ticks",
        colab_session_name="localcolab-ticks",
        model_input="org/model",
        created_at=now,
        updated_at=now,
        local_process_pid=1234,
        local_process_starttime=98765,
        tunnel_pids=[5678],
        tunnel_pid_starttimes={5678: 43210},
    )
    reparsed = SessionRecord.model_validate_json(with_ticks.model_dump_json())
    assert reparsed.local_process_starttime == 98765
    assert reparsed.tunnel_pid_starttimes == {5678: 43210}


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc required for pid_starttime.")
def test_forwarder_records_and_clears_pid_starttime(tmp_path: Path) -> None:
    """SshLoopbackForwarder records `/proc/<pid>/stat` start time on start and clears on stop."""
    wrapper = tmp_path / "ssh_wrapper.py"
    wrapper.write_text(
        f"#!{sys.executable}\nimport time\nwhile True:\n    time.sleep(0.5)\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    forwarder = SshLoopbackForwarder(
        _FakeStopAdapter(),
        "lc-starttime",
        local_port=19029,
        remote_port=8081,
        ssh_binary=str(wrapper),
    )
    pid = forwarder.start()
    try:
        expected = read_proc_starttime(pid)
        assert expected is not None
        assert forwarder.pid_starttime == expected
        time.sleep(0.05)
        forwarder.stop(timeout=1.0)
        assert forwarder.pid_starttime is None
    finally:
        if forwarder.is_running():
            forwarder.stop(timeout=1.0)
