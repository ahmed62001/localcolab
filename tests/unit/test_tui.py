"""Textual pilot and entry-point unit tests for the LocalColab TUI."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from textual.containers import Container
from textual.widgets import Input, ListView, Static
from typer.testing import CliRunner

from localcolab import __version__
from localcolab.cli import CliRuntime, app
from localcolab.config import LocalColabConfig
from localcolab.errors import ColabAuthError
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry
from localcolab.models import AuthMode, ColabSessionInfo, SessionRecord, SessionStatus, StopResult
from localcolab.progress import RunStage, StageProgressReporter
from localcolab.state import SessionStore
from localcolab.tui import (
    TUI_COMMANDS,
    CommandListItem,
    ConfirmStopModal,
    HelpModal,
    LocalColabTuiApp,
    _TuiLineStream,
    launch_tui,
)

runner = CliRunner()


class _StubAdapter:
    def __init__(self, *, confirm_stop: bool = True) -> None:
        self.stop_calls: list[str] = []
        self.login_calls: int = 0
        self.logout_calls: int = 0
        self.confirm_stop = confirm_stop

    def detect_and_verify(self) -> str:
        return "0.8.1"

    def check_auth(self) -> None:
        return None

    def get_auth_summary(self) -> tuple[str, str | None]:
        return ("oauth2", "alice@example.com")

    def login(self) -> str:
        self.login_calls += 1
        return "Google Colab OAuth2 credentials are present."

    def logout(self) -> str:
        self.logout_calls += 1
        return "Signed out of Google Colab."

    def normalize_gpu(self, gpu: str) -> str:
        return gpu.upper()

    def get_status(self, session_name: str) -> ColabSessionInfo | None:
        _ = session_name
        return None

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
    lifecycle = SessionLifecycle(store=store, adapter=adp, logger=logging.getLogger("test-tui"))  # type: ignore[arg-type]
    rt = CliRuntime(
        config=cfg,
        registry=registry,
        logger=logging.getLogger("test-tui"),
        store=store,
        adapter=adp,  # type: ignore[arg-type]
        lifecycle=lifecycle,
    )
    return rt, adp


def _make_record(
    *,
    session_id: str = "sess-tui-1",
    status: SessionStatus = SessionStatus.READY,
    local_port: int = 18080,
    local_pid: int | None = None,
) -> SessionRecord:
    now = datetime.now(UTC)
    return SessionRecord(
        session_id=session_id,
        colab_session_name="localcolab-tui",
        model_input="org/model",
        repo_id="org/model",
        requested_gpu="T4",
        actual_gpu="L4",
        local_port=local_port,
        local_process_pid=local_pid,
        status=status,
        created_at=now,
        updated_at=now,
    )


async def _wait_until(pilot: Any, predicate: Callable[[], bool], *, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        await pilot.pause(0.02)
        if predicate():
            return
    raise AssertionError("Timed out waiting for TUI condition")


def test_tui_startup_header_and_all_14_commands_visible(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)

    async def _run() -> None:
        tui = LocalColabTuiApp(runtime=rt)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            header = str(tui.query_one("#header-bar", Static).render())
            assert f"LocalColab v{__version__}" in header
            assert "Auth: oauth2 (alice@example.com)" in header
            assert "Session: none" in header

            cmd_panel = tui.query_one("#commands-panel")
            assert cmd_panel.border_title == "Available commands"

            cmd_list = tui.query_one("#commands-list", ListView)
            items = [child for child in cmd_list.children if isinstance(child, CommandListItem)]
            assert len(items) == 14
            expected_names = [
                "help",
                "login",
                "logout",
                "status",
                "run <model> [opts]",
                "logs [opts]",
                "chat [message]",
                "restart",
                "stop",
                "cache <subcommand>",
                "doctor",
                "update",
                "clear",
                "exit | quit",
            ]
            assert [item.spec.name for item in items] == expected_names
            assert all(item.spec.description.strip() for item in items)

            banner = tui.query_one("#stale-banner", Static)
            assert not banner.has_class("visible")

    asyncio.run(_run())


def test_tui_selecting_status_doctor_and_prefill_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, _ = _make_runtime(tmp_path)
    dispatched: list[list[str]] = []

    def _cli_runner(argv: list[str]) -> int:
        dispatched.append(argv)
        return 0

    async def _run() -> None:
        tui = LocalColabTuiApp(
            auth_mode=AuthMode.ADC,
            colab_config=tmp_path / "cfg.json",
            verbose=True,
            runtime=rt,
            cli_runner=_cli_runner,
        )
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            cmd_list = tui.query_one("#commands-list", ListView)

            # Index 3 is `status`, index 10 is `doctor`.
            status_idx = next(i for i, c in enumerate(TUI_COMMANDS) if c.name == "status")
            doctor_idx = next(i for i, c in enumerate(TUI_COMMANDS) if c.name == "doctor")
            run_idx = next(i for i, c in enumerate(TUI_COMMANDS) if c.name.startswith("run "))
            chat_idx = next(i for i, c in enumerate(TUI_COMMANDS) if c.name.startswith("chat "))

            cmd_list.index = status_idx
            cmd_list.action_select_cursor()
            await _wait_until(pilot, lambda: any("status" in argv for argv in dispatched))

            cmd_list.index = doctor_idx
            cmd_list.action_select_cursor()
            await _wait_until(pilot, lambda: any("doctor" in argv for argv in dispatched))

            # Selecting run/chat pre-fills input line and focuses it without executing.
            cmd_list.index = run_idx
            cmd_list.action_select_cursor()
            await pilot.pause(0.02)
            inp = tui.query_one("#command-input", Input)
            assert inp.value == "run "
            assert inp.has_focus

            cmd_list.index = chat_idx
            cmd_list.action_select_cursor()
            await pilot.pause(0.02)
            assert inp.value == "chat "
            assert inp.has_focus

            for argv in dispatched:
                assert argv[:4] == ["--auth", "adc", "--colab-config", str(tmp_path / "cfg.json")]
                assert "--verbose" in argv

    _ = monkeypatch
    asyncio.run(_run())


def test_tui_real_cli_status_and_doctor_output_render_in_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, _ = _make_runtime(tmp_path)
    monkeypatch.setattr(
        "localcolab.doctor.run_doctor",
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        "localcolab.doctor.format_doctor_report",
        lambda _checks, **_kwargs: ("Doctor: all mocked checks passed.", 0),
    )

    async def _run() -> None:
        tui = LocalColabTuiApp(runtime=rt)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            tui.execute_command_line("status")
            await _wait_until(
                pilot, lambda: "No active LocalColab session" in tui.get_output_text()
            )

            tui.execute_command_line("doctor")
            await _wait_until(
                pilot, lambda: "Doctor: all mocked checks passed." in tui.get_output_text()
            )

    asyncio.run(_run())


def test_tui_stale_banner_and_active_header_with_base_url(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    rt.store.begin_provisioning(
        _make_record(session_id="sess-stale-77", status=SessionStatus.PROVISIONED)
    )

    async def _run_stale() -> None:
        tui = LocalColabTuiApp(runtime=rt)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            header = str(tui.query_one("#header-bar", Static).render())
            assert "Session: provisioned" in header
            assert "Model: org/model" in header
            assert "GPU: L4" in header

            banner = tui.query_one("#stale-banner", Static)
            assert banner.has_class("visible")
            banner_text = str(banner.render())
            assert "sess-stale-77" in banner_text
            assert "status" in banner_text
            assert "stop" in banner_text

    asyncio.run(_run_stale())

    # Active READY session shows `running` and Base URL in header, no stale warning.
    rt.store.clear_active(SessionStatus.STOPPED)
    rt.store.begin_provisioning(
        _make_record(
            session_id="sess-live-88",
            status=SessionStatus.READY,
            local_port=19555,
            local_pid=os.getpid(),
        )
    )

    async def _run_live() -> None:
        tui = LocalColabTuiApp(runtime=rt)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            header = str(tui.query_one("#header-bar", Static).render())
            assert "Session: running" in header
            assert "Model: org/model" in header
            assert "GPU: L4" in header
            assert "Base URL: http://127.0.0.1:19555/v1" in header
            assert not tui.query_one("#stale-banner", Static).has_class("visible")

    asyncio.run(_run_live())


def test_tui_logout_refuses_while_session_active_and_succeeds_after_clear(tmp_path: Path) -> None:
    rt, adp = _make_runtime(tmp_path)
    rt.store.begin_provisioning(
        _make_record(session_id="sess-active-logout", status=SessionStatus.PROVISIONED)
    )

    async def _run() -> None:
        tui = LocalColabTuiApp(runtime=rt)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            tui.execute_command_line("logout")
            await pilot.pause(0.05)
            out = tui.get_output_text()
            assert "sess-active-logout" in out
            assert "runtime proxy tokens" in out
            assert "stop" in out
            assert adp.logout_calls == 0

            # Once cleared (as after `stop`), logout runs.
            rt.store.clear_active(SessionStatus.STOPPED)
            tui.execute_command_line("logout")
            await pilot.pause(0.05)
            assert adp.logout_calls == 1
            assert "Signed out of Google Colab." in tui.get_output_text()

    asyncio.run(_run())


def test_tui_login_suspends_cleanly_in_oauth2_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, adp = _make_runtime(tmp_path)
    events_order: list[str] = []

    class _LoginTrackingAdapter(_StubAdapter):
        def login(self) -> str:
            events_order.append("adapter_login")
            return super().login()

    tracking = _LoginTrackingAdapter()
    rt.adapter = tracking  # type: ignore[assignment]

    async def _run() -> None:
        tui = LocalColabTuiApp(auth_mode=AuthMode.OAUTH2, runtime=rt)

        @contextlib.contextmanager
        def _mock_suspend() -> Iterator[None]:
            events_order.append("suspend_enter")
            try:
                yield
            finally:
                events_order.append("suspend_exit")

        monkeypatch.setattr(tui, "suspend", _mock_suspend)

        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            tui.execute_command_line("login")
            await pilot.pause(0.05)
            assert events_order == ["suspend_enter", "adapter_login", "suspend_exit"]
            assert tracking.login_calls == 1
            assert "Google Colab OAuth2 credentials are present." in tui.get_output_text()

    _ = adp
    asyncio.run(_run())


def test_tui_stop_confirmation_and_quit_leaves_session_untouched(tmp_path: Path) -> None:
    rt, adp = _make_runtime(tmp_path)
    rt.store.begin_provisioning(
        _make_record(session_id="sess-keep-alive", status=SessionStatus.PROVISIONED)
    )

    # Quitting via `exit` or `Ctrl+Q` never stops the active Colab session.
    async def _run_quit() -> None:
        tui = LocalColabTuiApp(runtime=rt)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            await pilot.press("ctrl+q")
            await pilot.pause(0.05)
        assert adp.stop_calls == []
        assert rt.store.get_active() is not None

    asyncio.run(_run_quit())

    # Clicking `stop` opens confirmation modal; cancel keeps session, confirm runs stop.
    stopped_via_cli: list[list[str]] = []

    def _stop_runner(argv: list[str]) -> int:
        stopped_via_cli.append(argv)
        rt.store.clear_active(SessionStatus.STOPPED)
        return 0

    async def _run_stop_modal() -> None:
        tui = LocalColabTuiApp(runtime=rt, cli_runner=_stop_runner)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            cmd_list = tui.query_one("#commands-list", ListView)
            stop_idx = next(i for i, c in enumerate(TUI_COMMANDS) if c.name == "stop")

            cmd_list.index = stop_idx
            cmd_list.action_select_cursor()
            await pilot.pause(0.05)
            assert isinstance(tui.screen, ConfirmStopModal)
            await pilot.click("#stop-cancel")
            await pilot.pause(0.05)
            assert stopped_via_cli == []
            assert "Stop cancelled." in tui.get_output_text()

            cmd_list.index = stop_idx
            cmd_list.action_select_cursor()
            await pilot.pause(0.05)
            assert isinstance(tui.screen, ConfirmStopModal)
            await pilot.click("#stop-confirm")
            await _wait_until(pilot, lambda: len(stopped_via_cli) == 1)
            assert rt.store.get_active() is None

    asyncio.run(_run_stop_modal())


def test_tui_small_terminal_fallback_in_app_and_launcher(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)

    # Inside app: small terminal shows overlay instead of broken layout.
    async def _run_small() -> None:
        tui = LocalColabTuiApp(runtime=rt)
        async with tui.run_test(size=(60, 15)) as pilot:
            await pilot.pause(0.05)
            overlay = tui.query_one("#small-terminal-overlay", Container)
            assert overlay.has_class("visible")
            msg = str(tui.query_one("#small-terminal-message", Static).render())
            assert "60x15" in msg
            assert "80x20" in msg
            assert "localcolab shell --plain" in msg

            await pilot.click("#btn-plain-shell")
            await pilot.pause(0.05)
            assert tui.fallback_to_plain is True

    asyncio.run(_run_small())

    # Pre-launch terminal check offers plain shell cleanly without launching broken TUI.
    out = io.StringIO()
    err = io.StringIO()
    rc = launch_tui(
        runtime=rt,
        stdin=io.StringIO("exit\n"),
        stdout=out,
        stderr=err,
        terminal_size=(60, 15),
        confirm_plain=lambda: True,
    )
    assert rc == 0
    assert "too small" in out.getvalue()
    assert "localcolab shell --plain" in out.getvalue()
    assert "Available commands:" not in out.getvalue()
    assert "Type 'help' for commands, 'exit' to quit." in out.getvalue()


def test_tui_ctrl_c_interrupts_without_quitting_and_secrets_never_appear(tmp_path: Path) -> None:
    rt, adp = _make_runtime(tmp_path)
    secret_key = "lc_sk_tui_secret_987654"
    oauth_secret = "ya29.secret_oauth_token_abc"
    rt.registry.register(secret_key)
    rt.registry.register(oauth_secret)

    class _FailingAuthAdapter(_StubAdapter):
        def login(self) -> str:
            raise ColabAuthError(
                summary="OAuth login failed.",
                cause=f"Token {oauth_secret} Bearer {secret_key}",
                suggested_fix="Retry login.",
            )

    rt.adapter = _FailingAuthAdapter()  # type: ignore[assignment]
    started = threading.Event()
    release = threading.Event()

    def _blocking_runner(argv: list[str]) -> int:
        if "run" in argv:
            rt.store.begin_provisioning(
                _make_record(session_id="sess-interrupt-tui", status=SessionStatus.PROVISIONED)
            )
            started.set()
            release.wait(timeout=2.0)
        return 0

    async def _run() -> None:
        tui = LocalColabTuiApp(runtime=rt, cli_runner=_blocking_runner)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            # Trigger login error with secrets -> secrets redacted.
            tui.execute_command_line("login")
            await pilot.pause(0.05)

            # Submit chat command with secret -> never stored in in-memory history or shown.
            inp = tui.query_one("#command-input", Input)
            inp.value = f"chat --api-key {secret_key} ping"
            await pilot.press("enter")
            await pilot.pause(0.05)
            assert tui._history == []
            assert secret_key not in tui.get_output_text()
            assert oauth_secret not in tui.get_output_text()

            # Start blocking run, then press Ctrl+C -> interrupts without quitting or stopping.
            tui.execute_command_line("run org/model")
            await _wait_until(pilot, started.is_set)
            await pilot.press("ctrl+c")
            await pilot.pause(0.05)
            release.set()

            out = tui.get_output_text()
            assert "Interrupted." in out
            assert "sess-interrupt-tui" in out
            assert "stop" in out
            assert tui.is_running
            assert adp.stop_calls == []

            # F1 opens HelpModal and Esc closes it.
            await pilot.press("f1")
            await pilot.pause(0.05)
            assert isinstance(tui.screen, HelpModal)
            await pilot.press("escape")
            await pilot.pause(0.05)
            assert not isinstance(tui.screen, HelpModal)

    asyncio.run(_run())


def test_tui_staged_progress_and_chat_render_cleanly(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    rt.store.begin_provisioning(
        _make_record(
            session_id="sess-tui-chat",
            status=SessionStatus.READY,
            local_port=19222,
            local_pid=os.getpid(),
        )
    )

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": "hello from tui"}}]}).encode(
                "utf-8"
            )

    async def _run() -> None:
        tui = LocalColabTuiApp(runtime=rt, http_open=lambda *_a, **_kw: _FakeResp())
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause(0.05)
            # Verify StageProgressReporter through _TuiLineStream emits zero ANSI escapes.
            lines: list[str] = []
            stream = _TuiLineStream(lines.append)
            reporter = StageProgressReporter(stream=stream, verbose=False)
            try:
                reporter.start_stage(RunStage.RESOLVING_MODEL, detail="org/model")
                reporter.finish_stage(RunStage.RESOLVING_MODEL)
            finally:
                reporter.close()
            stream.flush()
            for line in lines:
                assert "\x1b" not in line
                tui._append_log(line)

            out = tui.get_output_text()
            assert "[stage] resolving model..." in out
            assert "[done] resolving model (" in out

            secret = "lc_sk_chat_tui_secret"
            rt.registry.register(secret)
            tui.execute_command_line(f"chat --api-key {secret} hi")
            await _wait_until(pilot, lambda: "hello from tui" in tui.get_output_text())
            assert secret not in tui.get_output_text()

    asyncio.run(_run())


def test_cli_entry_points_tui_shell_plain_and_non_tty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tui_calls: list[dict[str, Any]] = []
    shell_calls: list[dict[str, Any]] = []

    def _fake_launch_tui(**kwargs: Any) -> int:
        tui_calls.append(kwargs)
        return 0

    class _FakeShell:
        def __init__(self, **kwargs: Any) -> None:
            shell_calls.append(kwargs)

        def run(self) -> int:
            return 0

    monkeypatch.setattr("localcolab.tui.launch_tui", _fake_launch_tui)
    monkeypatch.setattr("localcolab.shell.InteractiveShell", _FakeShell)

    # Non-TTY `localcolab` prints help and exits 0.
    monkeypatch.setattr("localcolab.cli._is_interactive_tty", lambda: False)
    res_help = runner.invoke(app, [])
    assert res_help.exit_code == 0
    assert "Usage:" in res_help.stdout
    assert "tui" in res_help.stdout

    # Explicit `localcolab tui` opens TUI with global options.
    cfg = tmp_path / "colab.json"
    res_tui = runner.invoke(app, ["--auth", "adc", "--verbose", "--colab-config", str(cfg), "tui"])
    assert res_tui.exit_code == 0
    assert len(tui_calls) == 1
    assert tui_calls[0]["auth_mode"] == AuthMode.ADC
    assert tui_calls[0]["verbose"] is True
    assert tui_calls[0]["colab_config"] == cfg

    # `localcolab shell --plain` opens plain shell.
    res_plain = runner.invoke(app, ["shell", "--plain"])
    assert res_plain.exit_code == 0
    assert len(shell_calls) == 1
