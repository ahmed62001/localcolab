"""Full-screen Textual TUI interface for LocalColab."""

from __future__ import annotations

import io
import shlex
import shutil
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TextIO

from textual import events
from textual.app import App, ComposeResult, SuspendNotSupported
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical
from textual.screen import ModalScreen
from textual.suggester import SuggestFromList
from textual.widgets import Button, Footer, Input, Label, ListItem, ListView, RichLog, Static

from localcolab import __version__
from localcolab.errors import ErrorCategory, LocalColabError
from localcolab.logging import redact_secrets, sanitize_control_chars, sanitize_terminal_text
from localcolab.models import AuthMode, SessionRecord, SessionStatus
from localcolab.progress import format_elapsed
from localcolab.shell import (
    _RUNTIME_ACTIVE_STATUSES,
    InteractiveShell,
    _default_cli_invoker,
    _format_banner_session_summary,
    _line_looks_sensitive,
    execute_chat_command,
    resolve_auth_summary,
)

if TYPE_CHECKING:
    from localcolab.cli import CliRuntime

MIN_TUI_WIDTH = 80
MIN_TUI_HEIGHT = 20

CommandActionKind = Literal["run_direct", "confirm_stop", "prefill", "clear", "exit", "help"]


@dataclass(frozen=True, slots=True)
class TuiCommandSpec:
    """Descriptor for one entry in the always-visible Available commands panel."""

    name: str
    description: str
    action_kind: CommandActionKind
    prefill_text: str = ""


TUI_COMMANDS: tuple[TuiCommandSpec, ...] = (
    TuiCommandSpec(
        name="help",
        description="Show this command summary",
        action_kind="help",
    ),
    TuiCommandSpec(
        name="login",
        description="Start official Google Colab OAuth2 sign-in (`colab usage`)",
        action_kind="run_direct",
        prefill_text="login",
    ),
    TuiCommandSpec(
        name="logout",
        description="Sign out local OAuth2 credentials (`colab logout`)",
        action_kind="run_direct",
        prefill_text="logout",
    ),
    TuiCommandSpec(
        name="status",
        description="Inspect current LocalColab and Colab session status",
        action_kind="run_direct",
        prefill_text="status",
    ),
    TuiCommandSpec(
        name="run <model> [opts]",
        description="Provision a Colab GPU runtime and start the local gateway",
        action_kind="prefill",
        prefill_text="run ",
    ),
    TuiCommandSpec(
        name="logs [opts]",
        description="Show logs (use `logs --follow`; Ctrl+C returns to TUI)",
        action_kind="prefill",
        prefill_text="logs ",
    ),
    TuiCommandSpec(
        name="chat [message]",
        description="Send a quick test chat request to the active local gateway",
        action_kind="prefill",
        prefill_text="chat ",
    ),
    TuiCommandSpec(
        name="restart",
        description="Restart the active or previous session",
        action_kind="run_direct",
        prefill_text="restart",
    ),
    TuiCommandSpec(
        name="stop",
        description="Stop the active session and release the Colab runtime",
        action_kind="confirm_stop",
        prefill_text="stop",
    ),
    TuiCommandSpec(
        name="cache <subcommand>",
        description="Inspect, verify, or delete cached llama.cpp builds",
        action_kind="prefill",
        prefill_text="cache ",
    ),
    TuiCommandSpec(
        name="doctor",
        description="Check local installation, colab CLI, SSH keys, and state",
        action_kind="run_direct",
        prefill_text="doctor",
    ),
    TuiCommandSpec(
        name="update",
        description="Update LocalColab when installed via uv tool or pipx",
        action_kind="run_direct",
        prefill_text="update",
    ),
    TuiCommandSpec(
        name="clear",
        description="Clear the output area",
        action_kind="clear",
    ),
    TuiCommandSpec(
        name="exit | quit",
        description="Exit LocalColab TUI (does not stop an active Colab session)",
        action_kind="exit",
    ),
)

COMMAND_COMPLETIONS: list[str] = [
    "help",
    "login",
    "logout",
    "status",
    "run",
    "logs",
    "chat",
    "restart",
    "stop",
    "cache",
    "doctor",
    "update",
    "clear",
    "exit",
    "quit",
]

_CLI_SUBCOMMANDS = frozenset(
    {"status", "run", "logs", "restart", "stop", "cache", "doctor", "update"}
)


def _get_terminal_size() -> tuple[int, int]:
    """Return `(columns, lines)` for the current terminal."""
    size = shutil.get_terminal_size(fallback=(80, 24))
    return (size.columns, size.lines)


class _TuiLineStream(io.StringIO):
    """Non-TTY line-buffered text stream forwarding lines safely into the TUI log."""

    def __init__(self, on_line: Callable[[str], None]) -> None:
        super().__init__()
        self._on_line = on_line
        self._buffer = ""
        self._lock = threading.Lock()

    def isatty(self) -> bool:
        # Force StageProgressReporter into clean non-ANSI line mode inside the TUI.
        return False

    def write(self, s: str) -> int:
        if not s:
            return 0
        text = s.decode("utf-8", errors="replace") if isinstance(s, (bytes, bytearray)) else s
        with self._lock:
            normalized = text.replace("\r\n", "\n").replace("\r", "\n")
            self._buffer += normalized
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                self._on_line(line)
        return len(text)

    def flush(self) -> None:
        with self._lock:
            if self._buffer:
                remainder = self._buffer
                self._buffer = ""
                self._on_line(remainder)


class ConfirmStopModal(ModalScreen[bool]):
    """Confirmation dialog before stopping an active Colab session."""

    DEFAULT_CSS = """
    ConfirmStopModal {
        align: center middle;
    }
    #confirm-stop-box {
        width: 60;
        height: auto;
        border: round $warning;
        background: $surface;
        padding: 1 2;
    }
    #confirm-stop-buttons {
        height: auto;
        align: right middle;
        margin-top: 1;
    }
    #confirm-stop-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("n", "cancel", "No"),
        Binding("y", "confirm", "Yes"),
    ]

    def __init__(self, session_summary: str) -> None:
        super().__init__()
        self._session_summary = session_summary

    def compose(self) -> ComposeResult:
        with Container(id="confirm-stop-box"):
            yield Label("Confirm stop", classes="modal-title")
            yield Static(
                f"Stop the active LocalColab session and release its Colab runtime?\n"
                f"{sanitize_control_chars(self._session_summary)}"
            )
            with Horizontal(id="confirm-stop-buttons"):
                yield Button("Cancel", id="stop-cancel", variant="default")
                yield Button("Stop Session", id="stop-confirm", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "stop-confirm")

    def action_cancel(self) -> None:
        self.dismiss(False)

    def action_confirm(self) -> None:
        self.dismiss(True)


class HelpModal(ModalScreen[None]):
    """Modal overlay displaying all commands and key bindings."""

    DEFAULT_CSS = """
    HelpModal {
        align: center middle;
    }
    #help-box {
        width: 82%;
        max-width: 96;
        height: auto;
        max-height: 85%;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #help-body {
        height: auto;
        margin-top: 1;
        margin-bottom: 1;
    }
    #help-close-row {
        height: auto;
        align: right middle;
    }
    """

    BINDINGS = [
        Binding("escape", "close_help", "Close"),
        Binding("f1", "close_help", "Close"),
        Binding("enter", "close_help", "Close"),
    ]

    def compose(self) -> ComposeResult:
        lines = [
            "LocalColab TUI Help",
            "",
            "Commands:",
            *[f"  {cmd.name:<20} {cmd.description}" for cmd in TUI_COMMANDS],
            "",
            "Key Bindings:",
            "  Tab                  Switch focus (Input / Available commands / Output)",
            "  Up / Down            Browse in-memory command history (when input focused)",
            "  Ctrl+C               Interrupt running command (never stops Colab session)",
            "  Ctrl+Q               Exit TUI (never stops Colab session)",
            "  F1                   Toggle this help overlay",
        ]
        with Container(id="help-box"):
            yield Static("\n".join(lines), id="help-body")
            with Horizontal(id="help-close-row"):
                yield Button("Close", id="help-close", variant="primary")

    def on_button_pressed(self, _event: Button.Pressed) -> None:
        self.dismiss(None)

    def action_close_help(self) -> None:
        self.dismiss(None)


class CommandListItem(ListItem):
    """List item carrying its associated `TuiCommandSpec`."""

    def __init__(self, spec: TuiCommandSpec, index: int) -> None:
        label = f"{spec.name}\n  {spec.description}"
        super().__init__(Label(label), id=f"cmd-item-{index}")
        self.spec = spec


class LocalColabTuiApp(App[int]):
    """Textual TUI application wrapping LocalColab commands and live status."""

    TITLE = "LocalColab"

    DEFAULT_CSS = """
    Screen {
        layout: vertical;
        background: $background;
    }
    #header-bar {
        height: auto;
        min-height: 2;
        padding: 0 1;
        background: $panel;
        border-bottom: solid $primary;
        color: $text;
    }
    #stale-banner {
        display: none;
        height: auto;
        padding: 0 1;
        background: $warning 20%;
        border-bottom: solid $warning;
        color: $text;
    }
    #stale-banner.visible {
        display: block;
    }
    #main-body {
        height: 1fr;
        layout: horizontal;
    }
    #commands-panel {
        width: 42;
        height: 1fr;
        border: round $primary;
        padding: 0 1;
    }
    #commands-list {
        height: 1fr;
    }
    #commands-list > ListItem {
        padding: 0 1;
    }
    #output-panel {
        width: 1fr;
        height: 1fr;
        border: round $secondary;
        padding: 0 1;
    }
    #run-status {
        display: none;
        height: auto;
        background: $accent 20%;
        color: $text;
        padding: 0 1;
        margin-bottom: 1;
    }
    #run-status.visible {
        display: block;
    }
    #output-log {
        height: 1fr;
    }
    #input-bar {
        height: auto;
        padding: 0 1;
        border-top: solid $primary;
        background: $panel;
        align: left middle;
    }
    #input-prompt {
        width: auto;
        padding: 0 1 0 0;
        color: $accent;
        text-style: bold;
    }
    #command-input {
        width: 1fr;
    }
    #small-terminal-overlay {
        display: none;
        height: 1fr;
        padding: 1 2;
        align: center middle;
    }
    #small-terminal-overlay.visible {
        display: block;
    }
    #small-terminal-buttons {
        height: auto;
        margin-top: 1;
    }
    #small-terminal-buttons Button {
        margin-right: 1;
    }
    .hidden-for-small {
        display: none !important;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "interrupt_command", "Interrupt", show=True, priority=True),
        Binding("ctrl+q", "quit_tui", "Quit", show=True, priority=True),
        Binding("tab", "switch_focus", "Switch Panel", show=True),
        Binding("f1", "show_help", "Help", show=True, priority=True),
    ]

    def __init__(
        self,
        *,
        auth_mode: AuthMode = AuthMode.OAUTH2,
        colab_config: Path | None = None,
        verbose: bool = False,
        runtime: CliRuntime | None = None,
        runtime_factory: Callable[[], CliRuntime] | None = None,
        cli_runner: Callable[[list[str]], int] | None = None,
        http_open: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__()
        self._auth_mode = auth_mode
        self._colab_config = colab_config
        self._verbose = verbose
        self._runtime = runtime
        self._runtime_factory = runtime_factory
        self._cli_runner = cli_runner
        self._http_open = http_open

        self._history: list[str] = []
        self._history_idx: int | None = None

        self._run_lock = threading.Lock()
        self._active_run_id: int = 0
        self._running_command: str | None = None
        self._running_started_at: float = 0.0
        self._running_stage: str = ""
        self._cancel_event = threading.Event()
        self.fallback_to_plain: bool = False

    def compose(self) -> ComposeResult:
        yield Static("", id="header-bar")
        yield Static("", id="stale-banner")
        with Horizontal(id="main-body"):
            with Vertical(id="commands-panel") as cmd_panel:
                cmd_panel.border_title = "Available commands"
                yield ListView(
                    *[CommandListItem(spec, idx) for idx, spec in enumerate(TUI_COMMANDS)],
                    id="commands-list",
                )
            with Vertical(id="output-panel") as out_panel:
                out_panel.border_title = "Output & Logs"
                yield Static("", id="run-status")
                yield RichLog(id="output-log", markup=False, highlight=False, wrap=True)
        with Horizontal(id="input-bar"):
            yield Label("localcolab> ", id="input-prompt")
            yield Input(
                placeholder="Type a command or click one on the left...",
                suggester=SuggestFromList(COMMAND_COMPLETIONS, case_sensitive=False),
                id="command-input",
            )
        with Container(id="small-terminal-overlay"):
            yield Static("", id="small-terminal-message")
            with Horizontal(id="small-terminal-buttons"):
                yield Button("Switch to plain shell", id="btn-plain-shell", variant="primary")
                yield Button("Quit", id="btn-small-quit", variant="default")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_status()
        self.set_interval(2.0, self.refresh_status)
        self.set_interval(0.5, self._refresh_run_status)
        self._apply_terminal_size_layout(self.size.width, self.size.height)
        self._append_log(
            f"LocalColab {__version__} TUI ready. Select a command on the left or type below."
        )
        self.query_one("#command-input", Input).focus()

    def on_resize(self, event: events.Resize) -> None:
        self._apply_terminal_size_layout(event.size.width, event.size.height)

    def _apply_terminal_size_layout(self, width: int, height: int) -> None:
        too_small = width < MIN_TUI_WIDTH or height < MIN_TUI_HEIGHT
        overlay = self.query_one("#small-terminal-overlay", Container)
        msg = self.query_one("#small-terminal-message", Static)
        main_body = self.query_one("#main-body", Horizontal)
        input_bar = self.query_one("#input-bar", Horizontal)
        if too_small:
            msg.update(
                f"Terminal size {width}x{height} is too small for the LocalColab TUI "
                f"(minimum {MIN_TUI_WIDTH}x{MIN_TUI_HEIGHT}).\n\n"
                "Resize your terminal window, or switch to the plain shell "
                "(`localcolab shell --plain`)."
            )
            overlay.add_class("visible")
            main_body.add_class("hidden-for-small")
            input_bar.add_class("hidden-for-small")
        else:
            overlay.remove_class("visible")
            main_body.remove_class("hidden-for-small")
            input_bar.remove_class("hidden-for-small")

    def _get_runtime(self) -> CliRuntime:
        if self._runtime is None:
            if self._runtime_factory is not None:
                self._runtime = self._runtime_factory()
            else:
                from localcolab.cli import build_runtime

                self._runtime = build_runtime(
                    auth_mode=self._auth_mode,
                    colab_config=self._colab_config,
                    verbose=self._verbose,
                )
        return self._runtime

    def _extra_secrets(self) -> tuple[str, ...]:
        if self._runtime is not None:
            return self._runtime.registry.values()
        return ()

    def _sanitize_text(self, text: str) -> str:
        return sanitize_terminal_text(redact_secrets(text, extra_secrets=self._extra_secrets()))

    def _global_argv(self) -> list[str]:
        args: list[str] = ["--auth", self._auth_mode.value]
        if self._colab_config is not None:
            args.extend(["--colab-config", str(self._colab_config)])
        if self._verbose:
            args.append("--verbose")
        return args

    def _format_header_text(self, active_record: SessionRecord | None) -> str:
        runtime = self._runtime
        if runtime is None:
            try:
                runtime = self._get_runtime()
            except Exception:
                runtime = None
        mode, account = resolve_auth_summary(
            runtime,
            self._auth_mode,
            extra_secrets=self._extra_secrets(),
        )
        auth_part = f"Auth: {mode} ({account})" if account else f"Auth: {mode}"

        if active_record is None:
            session_part = "Session: none"
        else:
            model = sanitize_control_chars(active_record.repo_id or active_record.model_input)
            gpu = sanitize_control_chars(
                active_record.actual_gpu or active_record.requested_gpu or "auto"
            )
            if active_record.status == SessionStatus.READY:
                base_url = f"http://127.0.0.1:{active_record.local_port}/v1"
                session_part = (
                    f"Session: running | Model: {model} | GPU: {gpu} | Base URL: {base_url}"
                )
            else:
                session_part = (
                    f"Session: {active_record.status.value} | Model: {model} | GPU: {gpu}"
                )
        return self._sanitize_text(f"LocalColab v{__version__}  |  {auth_part}  |  {session_part}")

    def refresh_status(self) -> None:
        """Refresh the header bar and stale-session warning banner from current state."""
        active_record: SessionRecord | None = None
        state_error: str | None = None
        try:
            active_record = self._get_runtime().store.get_active()
        except Exception as exc:
            state_error = self._sanitize_text(f"Warning: Could not inspect session state: {exc}")

        header = self.query_one("#header-bar", Static)
        header.update(self._format_header_text(active_record))

        banner = self.query_one("#stale-banner", Static)
        if state_error:
            banner.update(state_error)
            banner.add_class("visible")
            return

        _, warning = _format_banner_session_summary(active_record)
        if warning:
            banner.update(self._sanitize_text(warning))
            banner.add_class("visible")
        else:
            banner.update("")
            banner.remove_class("visible")

    def _refresh_run_status(self) -> None:
        status_widget = self.query_one("#run-status", Static)
        if self._running_command is None:
            status_widget.update("")
            status_widget.remove_class("visible")
            return
        elapsed = format_elapsed(time.monotonic() - self._running_started_at)
        stage_suffix = f" | {self._running_stage}" if self._running_stage else ""
        text = self._sanitize_text(
            f"Running `{self._running_command}` ({elapsed}){stage_suffix}  [Ctrl+C to interrupt]"
        )
        status_widget.update(text)
        status_widget.add_class("visible")

    def _append_log(self, text: str) -> None:
        """Append redacted, sanitized text to `#output-log`."""
        cleaned = self._sanitize_text(text)
        log_widget = self.query_one("#output-log", RichLog)
        for line in cleaned.splitlines() or [""]:
            log_widget.write(line)

    def _append_log_threadsafe(self, run_id: int, text: str) -> None:
        def _deliver() -> None:
            if run_id != self._active_run_id:
                return
            stripped = text.strip()
            if stripped.startswith("[stage] "):
                self._running_stage = stripped[len("[stage] ") :].rstrip(".")
                self._refresh_run_status()
            elif stripped.startswith("[done] ") or stripped.startswith("[FAIL] "):
                self._running_stage = ""
                self._refresh_run_status()
            self._append_log(text)

        try:
            self.call_from_thread(_deliver)
        except RuntimeError:
            # Already on app thread or app is closing.
            if threading.current_thread() is threading.main_thread() and self.is_running:
                _deliver()

    def get_output_text(self) -> str:
        """Return plain text currently rendered in `#output-log`."""
        log_widget = self.query_one("#output-log", RichLog)
        return "\n".join(line.text for line in log_widget.lines)

    def _report_command_error(self, exc: Exception) -> None:
        secrets = self._extra_secrets()
        if isinstance(exc, LocalColabError):
            msg = redact_secrets(exc.format_user_message(), extra_secrets=secrets)
            self._append_log(msg)
            return
        err = LocalColabError(
            category=ErrorCategory.INTERNAL_ERROR,
            summary="Command failed with an unexpected error.",
            cause=redact_secrets(str(exc) or exc.__class__.__name__, extra_secrets=secrets),
            suggested_fix="Check `status` or `logs`, or re-run with `--verbose`.",
            runtime_may_be_active=False,
        )
        self._append_log(err.format_user_message())

    def _warn_if_run_left_active_session(self) -> None:
        try:
            active = self._get_runtime().store.get_active()
        except Exception:
            return
        if active is not None and active.status in _RUNTIME_ACTIVE_STATUSES:
            self._append_log(
                f"Warning: Interrupted `run` left session '{active.session_id}' "
                f"({active.colab_session_name}, status={active.status.value}); "
                "a Colab runtime may still be active and consuming compute units.\n"
                "Run 'status' to inspect or 'stop' to release the runtime."
            )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-plain-shell":
            self.fallback_to_plain = True
            self.exit(0)
        elif event.button.id == "btn-small-quit":
            self.exit(0)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if not isinstance(item, CommandListItem):
            return
        self._activate_command_spec(item.spec)

    def _activate_command_spec(self, spec: TuiCommandSpec) -> None:
        kind = spec.action_kind
        if kind == "help":
            self.action_show_help()
            return
        if kind == "clear":
            self.query_one("#output-log", RichLog).clear()
            return
        if kind == "exit":
            self.exit(0)
            return
        if kind == "prefill":
            inp = self.query_one("#command-input", Input)
            inp.value = spec.prefill_text
            inp.cursor_position = len(spec.prefill_text)
            inp.focus()
            return
        if kind == "confirm_stop":
            self._prompt_confirm_stop()
            return
        if kind == "run_direct":
            self.execute_command_line(spec.prefill_text)

    def _prompt_confirm_stop(self) -> None:
        summary = "No active session recorded."
        try:
            rec = self._get_runtime().store.get_active()
            if rec is not None:
                model = rec.repo_id or rec.model_input
                summary = f"{rec.colab_session_name} (id={rec.session_id}, model={model})"
        except Exception:
            pass

        def _on_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self.execute_command_line("stop")
            else:
                self._append_log("Stop cancelled.")

        self.push_screen(ConfirmStopModal(summary), callback=_on_confirm)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "command-input":
            return
        line = event.value
        event.input.value = ""
        self._history_idx = None
        if line.strip() and not _line_looks_sensitive(line):
            self._history.append(line)
        self.execute_command_line(line)

    def on_key(self, event: events.Key) -> None:
        inp = self.query_one("#command-input", Input)
        if not inp.has_focus or not self._history:
            return
        if event.key == "up":
            if self._history_idx is None:
                self._history_idx = len(self._history) - 1
            elif self._history_idx > 0:
                self._history_idx -= 1
            inp.value = self._history[self._history_idx]
            inp.cursor_position = len(inp.value)
            event.stop()
        elif event.key == "down":
            if self._history_idx is None:
                return
            if self._history_idx < len(self._history) - 1:
                self._history_idx += 1
                inp.value = self._history[self._history_idx]
            else:
                self._history_idx = None
                inp.value = ""
            inp.cursor_position = len(inp.value)
            event.stop()

    def execute_command_line(self, line: str) -> None:
        """Parse and execute one command line inside the TUI."""
        stripped = line.strip()
        if not stripped:
            return

        try:
            tokens = shlex.split(stripped)
        except ValueError as exc:
            self._append_log(f"Syntax error: {exc}")
            return

        if not tokens:
            return

        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd in {"exit", "quit"}:
            self.exit(0)
            return

        if cmd == "help":
            self.action_show_help()
            return

        if cmd == "clear":
            self.query_one("#output-log", RichLog).clear()
            return

        if self._running_command is not None:
            self._append_log(
                f"Another command (`{self._running_command}`) is still running. "
                "Press Ctrl+C to interrupt it first."
            )
            return

        safe_echo = (
            f"{cmd} [REDACTED]"
            if _line_looks_sensitive(stripped)
            else self._sanitize_text(stripped)
        )
        self._append_log(f"> {safe_echo}")

        if cmd == "login":
            self._run_login(args)
            return

        if cmd == "logout":
            self._run_logout(args)
            return

        if cmd == "chat":
            self._start_worker(cmd, lambda _run_id: self._exec_chat(args))
            return

        if cmd in _CLI_SUBCOMMANDS:
            self._start_worker(cmd, lambda run_id: self._exec_cli_subcommand(run_id, cmd, args))
            return

        self._append_log(
            f"Unknown command '{sanitize_control_chars(tokens[0])}'. "
            "Check the Available commands panel or press F1."
        )

    def _run_login(self, args: list[str]) -> None:
        if args:
            if args in (["--help"], ["-h"]):
                self._append_log(
                    "Usage: login\n"
                    "Start official Google Colab OAuth2 login (`colab usage`) or "
                    "print ADC guidance."
                )
                return
            self._report_command_error(
                LocalColabError(
                    category=ErrorCategory.INVALID_INPUT,
                    summary=f"Unexpected argument(s) for `login`: {' '.join(args)}",
                    suggested_fix="Run `login` with no extra arguments (set `--auth` at startup).",
                    exit_code=2,
                )
            )
            return

        try:
            runtime = self._get_runtime()
            login_fn = getattr(runtime.adapter, "login", None)
            if not callable(login_fn):
                raise LocalColabError(
                    category=ErrorCategory.AUTH_FAILURE,
                    summary="Configured adapter does not support interactive login.",
                    suggested_fix=runtime.adapter.get_auth_guidance()
                    if hasattr(runtime.adapter, "get_auth_guidance")
                    else "Run `colab usage` to authenticate.",
                )

            if self._auth_mode == AuthMode.OAUTH2:
                try:
                    with self.suspend():
                        message = str(login_fn())
                except SuspendNotSupported:
                    message = str(login_fn())
            else:
                message = str(login_fn())

            self._append_log(message)
        except Exception as exc:
            self._report_command_error(exc)
        finally:
            self.refresh_status()

    def _run_logout(self, args: list[str]) -> None:
        if args:
            if args in (["--help"], ["-h"]):
                self._append_log(
                    "Usage: logout\n"
                    "Sign out local OAuth2 credentials (`colab logout`). "
                    "Refused while a Colab session is active."
                )
                return
            self._report_command_error(
                LocalColabError(
                    category=ErrorCategory.INVALID_INPUT,
                    summary=f"Unexpected argument(s) for `logout`: {' '.join(args)}",
                    suggested_fix=(
                        "Run `logout` with no arguments (after `stop` if a session is active)."
                    ),
                    exit_code=2,
                )
            )
            return

        try:
            runtime = self._get_runtime()
            active = runtime.store.get_active()
            if active is not None:
                raise LocalColabError(
                    category=ErrorCategory.SESSION_CONFLICT,
                    summary=(
                        f"Cannot `logout` while session '{active.session_id}' "
                        f"({active.colab_session_name}, status={active.status.value}) is active."
                    ),
                    cause=(
                        "`colab logout` clears cached local runtime proxy tokens, and a signed-out "
                        "CLI cannot stop or release the running Colab runtime (which would keep "
                        "consuming compute units)."
                    ),
                    suggested_fix=(
                        "Run `status` to inspect or `stop` to release the Colab runtime first, "
                        "then run `logout`."
                    ),
                    runtime_may_be_active=True,
                )

            logout_fn = getattr(runtime.adapter, "logout", None)
            if not callable(logout_fn):
                raise LocalColabError(
                    category=ErrorCategory.AUTH_FAILURE,
                    summary="Configured adapter does not support logout.",
                    suggested_fix="Run `colab logout` directly in a terminal.",
                )
            message = str(logout_fn())
            self._append_log(message)
        except Exception as exc:
            self._report_command_error(exc)
        finally:
            self.refresh_status()

    def _exec_chat(self, args: list[str]) -> str | None:
        runtime = self._get_runtime()
        return execute_chat_command(runtime, args, http_open=self._http_open)

    def _exec_cli_subcommand(self, run_id: int, cmd: str, args: list[str]) -> str | None:
        argv = [*self._global_argv(), cmd, *args]
        if self._cli_runner is not None:
            exit_code = self._cli_runner(argv)
        else:
            stream = _TuiLineStream(lambda line: self._append_log_threadsafe(run_id, line))
            exit_code = _default_cli_invoker(
                argv,
                runtime=self._runtime,
                auth_mode=self._auth_mode,
                colab_config=self._colab_config,
                verbose=self._verbose,
                stdout=stream,
                stderr=stream,
            )
            stream.flush()
        if cmd == "run" and exit_code != 0:
            try:
                active = self._get_runtime().store.get_active()
            except Exception:
                active = None
            if active is not None:
                return "Hint: Run 'status' to inspect the active session or 'stop' to release it."
        return None

    def _start_worker(self, cmd: str, fn: Callable[[int], str | None]) -> None:
        with self._run_lock:
            self._active_run_id += 1
            run_id = self._active_run_id
            self._running_command = cmd
            self._running_started_at = time.monotonic()
            self._running_stage = ""
            self._cancel_event.clear()
        self._refresh_run_status()

        def _worker() -> None:
            output_msg: str | None = None
            caught_exc: Exception | None = None
            interrupted = False
            try:
                output_msg = fn(run_id)
            except KeyboardInterrupt:
                interrupted = True
            except Exception as exc:
                caught_exc = exc

            def _finish() -> None:
                if run_id != self._active_run_id:
                    return
                finished_cmd = self._running_command
                self._running_command = None
                self._running_stage = ""
                self._refresh_run_status()
                if interrupted:
                    self._append_log("Interrupted.")
                    if finished_cmd == "run":
                        self._warn_if_run_left_active_session()
                elif caught_exc is not None:
                    self._report_command_error(caught_exc)
                elif output_msg:
                    self._append_log(output_msg)
                self.refresh_status()

            try:
                self.call_from_thread(_finish)
            except RuntimeError:
                pass

        thread = threading.Thread(
            target=_worker,
            name=f"localcolab-tui-{cmd}",
            daemon=True,
        )
        thread.start()

    def action_interrupt_command(self) -> None:
        """Interrupt any running command without quitting the TUI or stopping Colab."""
        with self._run_lock:
            cmd = self._running_command
            if cmd is None:
                inp = self.query_one("#command-input", Input)
                if inp.value:
                    inp.value = ""
                else:
                    self._append_log(
                        "No command running. Use `exit`, `quit`, or Ctrl+Q to leave the TUI."
                    )
                return
            self._active_run_id += 1
            self._cancel_event.set()
            self._running_command = None
            self._running_stage = ""

        self._refresh_run_status()
        self._append_log("Interrupted.")
        if cmd == "run":
            self._warn_if_run_left_active_session()
        self.refresh_status()

    def action_quit_tui(self) -> None:
        """Exit the TUI explicitly (never stops an active Colab session)."""
        self.exit(0)

    def action_switch_focus(self) -> None:
        """Cycle keyboard focus between input, available commands, and output log."""
        if len(self.screen_stack) > 1:
            return
        if self.query_one("#small-terminal-overlay", Container).has_class("visible"):
            return
        targets = [
            self.query_one("#command-input", Input),
            self.query_one("#commands-list", ListView),
            self.query_one("#output-log", RichLog),
        ]
        for idx, widget in enumerate(targets):
            if widget.has_focus:
                targets[(idx + 1) % len(targets)].focus()
                return
        targets[0].focus()

    def action_show_help(self) -> None:
        """Open the help overlay if not already active."""
        if isinstance(self.screen, HelpModal):
            self.screen.dismiss(None)
            return
        self.push_screen(HelpModal())


def launch_tui(
    *,
    auth_mode: AuthMode = AuthMode.OAUTH2,
    colab_config: Path | None = None,
    verbose: bool = False,
    runtime: CliRuntime | None = None,
    runtime_factory: Callable[[], CliRuntime] | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    terminal_size: tuple[int, int] | None = None,
    confirm_plain: Callable[[], bool] | None = None,
) -> int:
    """Launch the full Textual TUI, falling back cleanly if the terminal is too small."""
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    in_stream = stdin if stdin is not None else sys.stdin

    cols, rows = terminal_size if terminal_size is not None else _get_terminal_size()
    if cols < MIN_TUI_WIDTH or rows < MIN_TUI_HEIGHT:
        out_stream.write(
            f"Terminal size {cols}x{rows} is too small for the LocalColab TUI "
            f"(minimum {MIN_TUI_WIDTH}x{MIN_TUI_HEIGHT}).\n"
            "You can use the plain shell (`localcolab shell --plain`) or resize your terminal.\n"
        )
        out_stream.flush()
        use_plain = False
        if confirm_plain is not None:
            use_plain = confirm_plain()
        elif bool(getattr(in_stream, "isatty", lambda: False)()):
            out_stream.write("Start plain shell now? [Y/n]: ")
            out_stream.flush()
            ans = in_stream.readline().strip().lower()
            use_plain = ans in {"", "y", "yes"}
        if use_plain:
            return InteractiveShell(
                auth_mode=auth_mode,
                colab_config=colab_config,
                verbose=verbose,
                runtime=runtime,
                runtime_factory=runtime_factory,
                stdin=in_stream,
                stdout=out_stream,
                stderr=err_stream,
            ).run()
        return 0

    tui_app = LocalColabTuiApp(
        auth_mode=auth_mode,
        colab_config=colab_config,
        verbose=verbose,
        runtime=runtime,
        runtime_factory=runtime_factory,
    )
    result = tui_app.run()
    if tui_app.fallback_to_plain:
        return InteractiveShell(
            auth_mode=auth_mode,
            colab_config=colab_config,
            verbose=verbose,
            runtime=runtime,
            runtime_factory=runtime_factory,
            stdin=in_stream,
            stdout=out_stream,
            stderr=err_stream,
        ).run()
    return int(result) if isinstance(result, int) else 0


__all__ = [
    "COMMAND_COMPLETIONS",
    "MIN_TUI_HEIGHT",
    "MIN_TUI_WIDTH",
    "TUI_COMMANDS",
    "CommandListItem",
    "ConfirmStopModal",
    "HelpModal",
    "LocalColabTuiApp",
    "TuiCommandSpec",
    "launch_tui",
]
