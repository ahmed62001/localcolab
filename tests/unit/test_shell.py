"""Unit tests for the interactive LocalColab REPL shell."""

from __future__ import annotations

import io
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab import __version__
from localcolab.cli import CliRuntime, app
from localcolab.config import LocalColabConfig
from localcolab.errors import SessionConflictError
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry
from localcolab.models import AuthMode, ColabSessionInfo, SessionRecord, SessionStatus, StopResult
from localcolab.shell import InteractiveShell
from localcolab.state import SessionStore

runner = CliRunner()


class _StubAdapter:
    def __init__(self, *, confirm_stop: bool = True) -> None:
        self.stop_calls: list[str] = []
        self.confirm_stop = confirm_stop

    def detect_and_verify(self) -> str:
        return "0.8.1"

    def check_auth(self) -> None:
        return None

    def normalize_gpu(self, gpu: str) -> str:
        return gpu.upper()

    def get_status(self, session_name: str) -> ColabSessionInfo | None:
        _ = session_name
        return None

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
            endpoint="ep-1",
            hardware=gpu or "T4",
            shape="standard",
            variant="GPU",
            status="running",
        )

    def stop_session(self, session_name: str, *, endpoint: str | None = None) -> StopResult:
        _ = endpoint
        self.stop_calls.append(session_name)
        return StopResult(
            session_name=session_name,
            confirmed=self.confirm_stop,
            message="Stopped" if self.confirm_stop else "Not confirmed",
            still_active_on_backend=not self.confirm_stop,
        )


def _make_runtime(
    tmp_path: Path, *, adapter: _StubAdapter | None = None
) -> tuple[CliRuntime, _StubAdapter]:
    cfg = LocalColabConfig.from_env(
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
    )
    registry = SecretRegistry()
    store = SessionStore(cfg.state_dir, secret_registry=registry)
    adp = adapter or _StubAdapter()
    lifecycle = SessionLifecycle(store=store, adapter=adp, logger=logging.getLogger("test-shell"))  # type: ignore[arg-type]
    rt = CliRuntime(
        config=cfg,
        registry=registry,
        logger=logging.getLogger("test-shell"),
        store=store,
        adapter=adp,  # type: ignore[arg-type]
        lifecycle=lifecycle,
    )
    return rt, adp


def _make_record(
    *,
    session_id: str = "sess-123",
    status: SessionStatus = SessionStatus.READY,
    local_port: int = 18080,
    local_pid: int | None = None,
) -> SessionRecord:
    now = datetime.now(UTC)
    return SessionRecord(
        session_id=session_id,
        colab_session_name="localcolab-abc",
        model_input="org/model",
        repo_id="org/model",
        requested_gpu="T4",
        actual_gpu="T4",
        local_port=local_port,
        local_process_pid=local_pid,
        status=status,
        created_at=now,
        updated_at=now,
    )


def test_non_tty_no_args_prints_help_and_exits_zero() -> None:
    res = runner.invoke(app, [])
    assert res.exit_code == 0
    assert "Usage:" in res.stdout
    assert "shell" in res.stdout


def test_tty_no_args_and_shell_subcommand_carry_global_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeShell:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

        def run(self) -> int:
            return 0

    monkeypatch.setattr("localcolab.shell.InteractiveShell", _FakeShell)
    monkeypatch.setattr("localcolab.cli._is_interactive_tty", lambda: True)

    cfg_path = tmp_path / "colab.json"
    res1 = runner.invoke(app, ["--auth", "adc", "--verbose", "--colab-config", str(cfg_path)])
    assert res1.exit_code == 0

    monkeypatch.setattr("localcolab.cli._is_interactive_tty", lambda: False)
    res2 = runner.invoke(app, ["--auth", "adc", "shell"])
    assert res2.exit_code == 0

    assert len(captured) == 2
    assert captured[0]["auth_mode"] == AuthMode.ADC
    assert captured[0]["verbose"] is True
    assert captured[0]["colab_config"] == cfg_path
    assert captured[1]["auth_mode"] == AuthMode.ADC


def test_banner_states_and_stale_provisioned_warning(tmp_path: Path) -> None:
    rt, adp = _make_runtime(tmp_path)
    out = io.StringIO()
    err = io.StringIO()
    shell = InteractiveShell(
        runtime=rt,
        stdin=io.StringIO("exit\n"),
        stdout=out,
        stderr=err,
        is_tty=False,
    )
    assert shell.run() == 0
    assert f"LocalColab {__version__}" in out.getvalue()
    assert "no active session" in out.getvalue()
    assert "Type 'help' for commands, 'exit' to quit." in out.getvalue()

    # Stale provisioned session triggers warning with status/stop remedy.
    rt.store.begin_provisioning(
        _make_record(session_id="sess-stale-99", status=SessionStatus.PROVISIONED)
    )
    out2 = io.StringIO()
    err2 = io.StringIO()
    shell2 = InteractiveShell(
        runtime=rt,
        stdin=io.StringIO("quit\n"),
        stdout=out2,
        stderr=err2,
        is_tty=False,
    )
    assert shell2.run() == 0
    assert "sess-stale-99" in out2.getvalue()
    assert "Warning:" in err2.getvalue()
    assert "status" in err2.getvalue()
    assert "stop" in err2.getvalue()
    # Leaving shell never stops active Colab session.
    assert adp.stop_calls == []


def test_shell_command_dispatch_help_unknown_syntax_clear_and_eof(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    dispatched: list[list[str]] = []

    def _cli_runner(argv: list[str]) -> int:
        dispatched.append(argv)
        return 0

    commands = "\n".join(
        [
            "help",
            "status",
            "run org/model --gpu T4 --port 8080 --skip-model-check",
            "logs -n 10",
            "restart",
            "stop",
            "cache list",
            "doctor",
            "update",
            "clear",
            "bogus_cmd",
            '"unclosed quote',
        ]
    )
    out = io.StringIO()
    err = io.StringIO()
    shell = InteractiveShell(
        auth_mode=AuthMode.ADC,
        colab_config=tmp_path / "cfg.json",
        verbose=True,
        runtime=rt,
        stdin=io.StringIO(commands + "\n"),  # ends with EOF
        stdout=out,
        stderr=err,
        is_tty=False,
        cli_runner=_cli_runner,
    )
    assert shell.run() == 0

    assert "Available commands:" in out.getvalue()
    assert "Unknown command 'bogus_cmd'" in err.getvalue()
    assert "Syntax error:" in err.getvalue()
    assert [cmd[5] for cmd in dispatched] == [
        "status",
        "run",
        "logs",
        "restart",
        "stop",
        "cache",
        "doctor",
        "update",
    ]
    for argv in dispatched:
        assert argv[:4] == ["--auth", "adc", "--colab-config", str(tmp_path / "cfg.json")]
        assert "--verbose" in argv


def test_shell_chat_requires_session_and_posts_to_gateway(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    out = io.StringIO()
    err = io.StringIO()
    shell = InteractiveShell(
        runtime=rt,
        stdin=io.StringIO("chat hello\nexit\n"),
        stdout=out,
        stderr=err,
        is_tty=False,
    )
    assert shell.run() == 0
    assert "No active LocalColab session" in err.getvalue()

    import os

    rt.store.begin_provisioning(
        _make_record(
            session_id="sess-chat",
            status=SessionStatus.READY,
            local_port=19123,
            local_pid=os.getpid(),
        )
    )
    seen_reqs: list[dict[str, Any]] = []
    secret_key = "lc_sk_chat_secret_value_abc"

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": "pong from colab"}}]}).encode(
                "utf-8"
            )

    def _fake_open(req: Any, timeout: float = 30.0) -> _FakeResp:
        _ = timeout
        seen_reqs.append(
            {
                "url": req.full_url,
                "auth": req.headers.get("Authorization"),
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeResp()

    out2 = io.StringIO()
    err2 = io.StringIO()
    shell2 = InteractiveShell(
        runtime=rt,
        stdin=io.StringIO(f"chat --api-key {secret_key} ping?\nexit\n"),
        stdout=out2,
        stderr=err2,
        is_tty=False,
        http_open=_fake_open,
    )
    assert shell2.run() == 0
    assert "pong from colab" in out2.getvalue()
    assert secret_key not in out2.getvalue()
    assert secret_key not in err2.getvalue()
    assert seen_reqs[0]["url"] == "http://127.0.0.1:19123/v1/chat/completions"
    assert seen_reqs[0]["auth"] == f"Bearer {secret_key}"
    assert seen_reqs[0]["body"]["messages"][0]["content"] == "ping?"


def test_shell_session_conflict_stays_in_loop_and_points_to_status_stop(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    rt.store.begin_provisioning(_make_record())

    def _conflict_runner(argv: list[str]) -> int:
        _ = argv
        raise SessionConflictError(summary="Another LocalColab session is already active.")

    out = io.StringIO()
    err = io.StringIO()
    shell = InteractiveShell(
        runtime=rt,
        stdin=io.StringIO("run org/other\nhelp\nexit\n"),
        stdout=out,
        stderr=err,
        is_tty=False,
        cli_runner=_conflict_runner,
    )
    assert shell.run() == 0
    assert "session_conflict" in err.getvalue()
    assert "status" in err.getvalue()
    assert "stop" in err.getvalue()
    assert "Available commands:" in out.getvalue()


def test_shell_ctrl_c_at_prompt_logs_follow_and_interrupted_run(tmp_path: Path) -> None:
    rt, adp = _make_runtime(tmp_path)

    class _InterruptingStdin:
        def __init__(self) -> None:
            self._lines = iter(["logs --follow", "run org/model", "exit"])
            self._raised_prompt_interrupt = False

        def isatty(self) -> bool:
            return False

        def readline(self) -> str:
            if not self._raised_prompt_interrupt:
                self._raised_prompt_interrupt = True
                raise KeyboardInterrupt()
            try:
                return next(self._lines) + "\n"
            except StopIteration:
                return ""

    def _interrupt_runner(argv: list[str]) -> int:
        if "run" in argv:
            # Simulate a run that provisioned before being interrupted without cleanup.
            rt.store.begin_provisioning(
                _make_record(session_id="sess-interrupted", status=SessionStatus.PROVISIONED)
            )
            raise KeyboardInterrupt()
        if "logs" in argv:
            raise KeyboardInterrupt()
        return 0

    out = io.StringIO()
    err = io.StringIO()
    shell = InteractiveShell(
        runtime=rt,
        stdin=_InterruptingStdin(),  # type: ignore[arg-type]
        stdout=out,
        stderr=err,
        is_tty=False,
        cli_runner=_interrupt_runner,
    )
    assert shell.run() == 0
    assert "Interrupted." in err.getvalue()
    assert "sess-interrupted" in err.getvalue()
    assert "stop" in err.getvalue()
    assert adp.stop_calls == []


def test_lifecycle_cleans_up_on_keyboard_interrupt_during_hook(tmp_path: Path) -> None:
    rt, adp = _make_runtime(tmp_path, adapter=_StubAdapter(confirm_stop=True))

    def _hook(rec: Any, info: Any) -> None:
        _ = (rec, info)
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        rt.lifecycle.start_session("org/model", gpu="T4", post_provision_hook=_hook)

    assert len(adp.stop_calls) == 1
    assert rt.store.get_active() is None


def test_shell_uses_in_memory_readline_only_no_history_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import readline

    write_calls: list[Any] = []
    read_calls: list[Any] = []
    added: list[str] = []

    monkeypatch.setattr(readline, "write_history_file", lambda *a: write_calls.append(a))
    monkeypatch.setattr(readline, "read_history_file", lambda *a: read_calls.append(a))
    monkeypatch.setattr(readline, "add_history", lambda s: added.append(s))

    rt, _ = _make_runtime(tmp_path)
    out = io.StringIO()
    err = io.StringIO()
    shell = InteractiveShell(
        runtime=rt,
        stdin=io.StringIO("exit\n"),
        stdout=out,
        stderr=err,
        is_tty=True,
    )
    shell._setup_in_memory_readline()
    assert shell._readline is readline
    assert write_calls == []
    assert read_calls == []
    assert added == []
