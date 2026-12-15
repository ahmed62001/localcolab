"""Full-screen Textual TUI interface for LocalColab."""

from __future__ import annotations

import io
import os
import shlex
import shutil
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TextIO

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult, SuspendNotSupported
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.suggester import SuggestFromList
from textual.widgets import Button, Footer, Input, Label, ListItem, ListView, RichLog, Static
from textual.worker import Worker

from localcolab import __version__
from localcolab.doctor import format_doctor_report, run_doctor
from localcolab.errors import (
    CacheCorruptError,
    DriveUploadError,
    ErrorCategory,
    InvalidInputError,
    InvalidStateError,
    LocalColabError,
)
from localcolab.logging import (
    follow_redacted_logs,
    read_combined_redacted_logs,
    redact_secrets,
    sanitize_control_chars,
    sanitize_terminal_text,
)
from localcolab.models import AuthMode, SessionRecord, SessionStatus
from localcolab.monitoring import build_status_snapshot, format_status_snapshot
from localcolab.progress import StageProgressReporter, format_elapsed
from localcolab.protocol import BuildTransferMode
from localcolab.shell import (
    InteractiveShell,
    _format_banner_session_summary,
    _line_looks_sensitive,
    execute_chat_command,
    resolve_auth_summary,
)
from localcolab.updater import run_update

if TYPE_CHECKING:
    from localcolab.cli import CliRuntime

MIN_TUI_WIDTH = 80
MIN_TUI_HEIGHT = 20

CommandActionKind = Literal[
    "run_direct",
    "confirm_stop",
    "confirm_restart",
    "prefill",
    "clear",
    "exit",
    "help",
]

_ALLOWED_LOG_SOURCES = frozenset({"all", "cli", "agent", "llama-server"})
_MUTATING_COMMANDS = frozenset({"run", "restart", "stop", "login", "logout", "update"})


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
        description="Show logs (use `logs --follow`; Ctrl+C interrupts)",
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
        action_kind="confirm_restart",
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


def is_no_color_env(env: Mapping[str, str] | None = None) -> bool:
    """Return True when `NO_COLOR` is set and non-empty (per no-color.org)."""
    source = os.environ if env is None else env
    return bool(source.get("NO_COLOR", ""))


def is_dumb_terminal(env: Mapping[str, str] | None = None) -> bool:
    """Return True when `TERM` is set to `dumb`."""
    source = os.environ if env is None else env
    return source.get("TERM", "").strip().lower() == "dumb"


def sanitize_tui_text(text: str, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact secrets and strip ANSI/OSC/control chars including U+2028/U+2029."""
    redacted = redact_secrets(text, extra_secrets=extra_secrets)
    cleaned = sanitize_terminal_text(redacted)
    return cleaned.replace("\u2028", "").replace("\u2029", "")


def _get_terminal_size() -> tuple[int, int]:
    """Return `(columns, lines)` for the current terminal."""
    size = shutil.get_terminal_size(fallback=(80, 24))
    return (size.columns, size.lines)


class _TuiLineStream(io.StringIO):
    """Non-TTY line-buffered text stream forwarding lines safely into an explicit sink."""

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


class TuiOutputSink:
    """Explicit thread-safe output and progress sink routing lines to the TUI log."""

    def __init__(self, emit_line: Callable[[str], None]) -> None:
        self._emit_line = emit_line

    def write_line(self, line: str) -> None:
        for part in line.splitlines() or [""]:
            self._emit_line(part)

    def as_text_stream(self) -> _TuiLineStream:
        return _TuiLineStream(self.write_line)


class ConfirmActionModal(ModalScreen[bool]):
    """Modal confirmation dialog for destructive or session-disrupting actions."""

    DEFAULT_CSS = """
    ConfirmActionModal {
        align: center middle;
    }
    #confirm-action-box {
        width: 64;
        height: auto;
        border: round $warning;
        background: $surface;
        padding: 1 2;
    }
    #confirm-action-buttons {
        height: auto;
        align: right middle;
        margin-top: 1;
    }
    #confirm-action-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("n", "cancel", "No"),
        Binding("y", "confirm", "Yes"),
    ]

    def __init__(
        self,
        *,
        title: str,
        message: str,
        confirm_label: str = "Confirm",
        confirm_variant: Literal["default", "primary", "success", "warning", "error"] = "warning",
    ) -> None:
        super().__init__()
        self._modal_title = title
        self._modal_message = message
        self._confirm_label = confirm_label
        self._confirm_variant = confirm_variant

    def compose(self) -> ComposeResult:
        with Container(id="confirm-action-box"):
            yield Label(Text(sanitize_tui_text(self._modal_title)), classes="modal-title")
            yield Static(Text(sanitize_tui_text(self._modal_message)), id="confirm-action-message")
            with Horizontal(id="confirm-action-buttons"):
                yield Button("Cancel", id="action-cancel", variant="default")
                yield Button(
                    self._confirm_label,
                    id="action-confirm",
                    variant=self._confirm_variant,
                )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "action-confirm")

    def action_cancel(self) -> None:
        self.dismiss(False)

    def action_confirm(self) -> None:
        self.dismiss(True)


class ConfirmStopModal(ConfirmActionModal):
    """Confirmation dialog before stopping an active Colab session."""

    def __init__(self, session_summary: str) -> None:
        super().__init__(
            title="Confirm stop",
            message=(
                "Stop the active LocalColab session and release its Colab runtime?\n"
                f"{sanitize_tui_text(session_summary)}"
            ),
            confirm_label="Stop Session",
            confirm_variant="error",
        )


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
            "  Ctrl+C               Cancel active command (never stops Colab on quit)",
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


@dataclass
class _ActiveTask:
    task_id: int
    cmd: str
    mutating: bool
    cancel_event: threading.Event
    worker: Worker[Any] | None = None
    started_at: float = 0.0
    stage: str = ""


def _is_mutating_command(cmd: str, args: list[str]) -> bool:
    if cmd in _MUTATING_COMMANDS:
        return True
    if cmd == "cache" and args:
        return args[0].lower() in {"delete", "upload-drive"}
    return False


def _parse_run_args(
    args: list[str],
) -> tuple[str, str | None, int | None, str | None, BuildTransferMode, bool, bool]:
    """Parse `run <model> [opts]` tokens without relying on Typer stdout."""
    from localcolab.cli import _parse_build_transfer_mode

    if not args or args[0] in {"-h", "--help"}:
        raise InvalidInputError(
            summary="Usage: run <model> [--gpu TIER] [--port PORT] [--hf-token-env ENV] "
            "[--build-transfer MODE] [--skip-model-check] [--yes]",
            suggested_fix="Provide a Hugging Face GGUF repository ID or URL.",
        )

    model_url: str | None = None
    gpu: str | None = None
    port: int | None = None
    hf_token_env: str | None = None
    build_transfer = BuildTransferMode.AUTO
    skip_model_check = False
    yes = False

    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--gpu":
            idx += 1
            if idx >= len(args):
                raise InvalidInputError(
                    summary="Missing value for `--gpu`.",
                    suggested_fix="Pass `--gpu T4|L4|G4|A100|H100`.",
                )
            gpu = args[idx]
        elif tok.startswith("--gpu="):
            gpu = tok.split("=", 1)[1]
        elif tok == "--port":
            idx += 1
            if idx >= len(args):
                raise InvalidInputError(
                    summary="Missing value for `--port`.",
                    suggested_fix="Pass `--port <1-65535>`.",
                )
            port = _parse_port_int(args[idx])
        elif tok.startswith("--port="):
            port = _parse_port_int(tok.split("=", 1)[1])
        elif tok == "--hf-token-env":
            idx += 1
            if idx >= len(args):
                raise InvalidInputError(
                    summary="Missing value for `--hf-token-env`.",
                    suggested_fix="Pass `--hf-token-env ENV_VAR_NAME`.",
                )
            hf_token_env = args[idx]
        elif tok.startswith("--hf-token-env="):
            hf_token_env = tok.split("=", 1)[1]
        elif tok == "--build-transfer":
            idx += 1
            if idx >= len(args):
                raise InvalidInputError(
                    summary="Missing value for `--build-transfer`.",
                    suggested_fix="Choose auto, github-release, or ssh-upload.",
                )
            try:
                build_transfer = _parse_build_transfer_mode(args[idx])
            except Exception as exc:
                raise InvalidInputError(
                    summary=str(exc),
                    suggested_fix="Choose auto, github-release, or ssh-upload.",
                ) from exc
        elif tok.startswith("--build-transfer="):
            try:
                build_transfer = _parse_build_transfer_mode(tok.split("=", 1)[1])
            except Exception as exc:
                raise InvalidInputError(
                    summary=str(exc),
                    suggested_fix="Choose auto, github-release, or ssh-upload.",
                ) from exc
        elif tok == "--skip-model-check":
            skip_model_check = True
        elif tok in {"--yes", "-y"}:
            yes = True
        elif tok.startswith("-"):
            raise InvalidInputError(
                summary=f"Unsupported option `{tok}` for `run`.",
                suggested_fix="Supported: --gpu, --port, --hf-token-env, --build-transfer, "
                "--skip-model-check, --yes.",
            )
        elif model_url is None:
            model_url = tok
        else:
            raise InvalidInputError(
                summary=f"Unexpected extra argument `{tok}` for `run`.",
                suggested_fix="Pass a single model ID or URL.",
            )
        idx += 1

    if model_url is None:
        raise InvalidInputError(
            summary="Missing required `<model>` argument for `run`.",
            suggested_fix="Run `run <hf-repo-or-url> [opts]`.",
        )

    return (model_url, gpu, port, hf_token_env, build_transfer, skip_model_check, yes)


def _parse_port_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise InvalidInputError(
            summary=f"Invalid port `{raw}`.",
            suggested_fix="Specify a port between 1 and 65535.",
        ) from exc
    if not (1 <= value <= 65535):
        raise InvalidInputError(
            summary=f"Invalid local port {value}.",
            cause="Port must be an integer between 1 and 65535.",
            suggested_fix="Specify a port between 1 and 65535.",
        )
    return value


def _parse_logs_args(args: list[str]) -> tuple[int, bool, str]:
    lines = 100
    follow = False
    source = "all"
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in {"--lines", "-n"}:
            idx += 1
            if idx >= len(args):
                raise InvalidInputError(
                    summary="Missing value for `--lines`.",
                    suggested_fix="Pass `--lines <N>` where N >= 1.",
                )
            try:
                lines = int(args[idx])
            except ValueError as exc:
                raise InvalidInputError(
                    summary=f"Invalid `--lines` value `{args[idx]}`.",
                    suggested_fix="Pass a positive integer for `--lines`.",
                ) from exc
            if lines < 1:
                raise InvalidInputError(
                    summary="`--lines` must be >= 1.",
                    suggested_fix="Pass a positive integer for `--lines`.",
                )
        elif tok.startswith("--lines="):
            try:
                lines = int(tok.split("=", 1)[1])
            except ValueError as exc:
                raise InvalidInputError(
                    summary=f"Invalid `--lines` value in `{tok}`.",
                    suggested_fix="Pass a positive integer for `--lines`.",
                ) from exc
            if lines < 1:
                raise InvalidInputError(
                    summary="`--lines` must be >= 1.",
                    suggested_fix="Pass a positive integer for `--lines`.",
                )
        elif tok in {"--follow", "-f"}:
            follow = True
        elif tok == "--source":
            idx += 1
            if idx >= len(args):
                raise InvalidInputError(
                    summary="Missing value for `--source`.",
                    suggested_fix="Choose one of: all, cli, agent, llama-server.",
                )
            source = args[idx]
        elif tok.startswith("--source="):
            source = tok.split("=", 1)[1]
        else:
            raise InvalidInputError(
                summary=f"Unsupported option `{tok}` for `logs`.",
                suggested_fix=(
                    "Usage: logs [--lines N] [--follow] [--source all|cli|agent|llama-server]"
                ),
            )
        idx += 1

    normalized_source = source.strip().lower()
    if normalized_source not in _ALLOWED_LOG_SOURCES:
        raise InvalidInputError(
            summary=f"Unsupported log source '{source}'.",
            suggested_fix="Choose one of: all, cli, agent, llama-server.",
        )
    return lines, follow, normalized_source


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
        no_color: bool | None = None,
    ) -> None:
        super().__init__()
        self._auth_mode = auth_mode
        self._colab_config = colab_config
        self._verbose = verbose
        self._runtime = runtime
        self._runtime_factory = runtime_factory
        self._cli_runner = cli_runner
        self._http_open = http_open
        self.no_color: bool = is_no_color_env() if no_color is None else no_color
        if self.no_color:
            self.ansi_color = False

        self._history: list[str] = []
        self._history_idx: int | None = None

        self._state_lock = threading.Lock()
        self._ui_thread_id: int = threading.get_ident()
        self._next_task_id: int = 0
        self._active_tasks: dict[int, _ActiveTask] = {}
        self.fallback_to_plain: bool = False
        self.exit_notice: str | None = None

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
        self._ui_thread_id = threading.get_ident()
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
        return sanitize_tui_text(text, extra_secrets=self._extra_secrets())

    def _global_argv(self) -> list[str]:
        args: list[str] = ["--auth", self._auth_mode.value]
        if self._colab_config is not None:
            args.extend(["--colab-config", str(self._colab_config)])
        if self._verbose:
            args.append("--verbose")
        return args

    def _get_local_active_record(self) -> SessionRecord | None:
        """Read local session state only; never invoke colab CLI, OAuth, or network."""
        return self._get_runtime().store.get_active()

    def _format_header_text(self, active_record: SessionRecord | None) -> str:
        """Format header text purely from local config/auth summary and local SessionRecord."""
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
            model = self._sanitize_text(active_record.repo_id or active_record.model_input)
            gpu = self._sanitize_text(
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
        """Refresh header and banner from local state only (no CLI, OAuth, or network)."""
        if not self.is_running:
            return
        active_record: SessionRecord | None = None
        state_error: str | None = None
        try:
            active_record = self._get_local_active_record()
        except Exception as exc:
            state_error = self._sanitize_text(f"Warning: Could not inspect session state: {exc}")

        try:
            header = self.query_one("#header-bar", Static)
            banner = self.query_one("#stale-banner", Static)
        except NoMatches:
            return

        header.update(Text(self._format_header_text(active_record)))

        if state_error:
            banner.update(Text(state_error))
            banner.add_class("visible")
            return

        _, warning = _format_banner_session_summary(active_record)
        if warning:
            banner.update(Text(self._sanitize_text(warning)))
            banner.add_class("visible")
        else:
            banner.update("")
            banner.remove_class("visible")

    def _refresh_run_status(self) -> None:
        if not self.is_running:
            return
        try:
            status_widget = self.query_one("#run-status", Static)
        except NoMatches:
            return
        with self._state_lock:
            tasks = list(self._active_tasks.values())
        if not tasks:
            status_widget.update("")
            status_widget.remove_class("visible")
            return
        primary = next((t for t in tasks if t.mutating), tasks[0])
        elapsed = format_elapsed(time.monotonic() - primary.started_at)
        stage_suffix = f" | {primary.stage}" if primary.stage else ""
        extra = f" (+{len(tasks) - 1} background)" if len(tasks) > 1 else ""
        text = self._sanitize_text(
            f"Running `{primary.cmd}` ({elapsed}){stage_suffix}{extra}  [Ctrl+C to cancel]"
        )
        status_widget.update(Text(text))
        status_widget.add_class("visible")

    def _append_log(self, text: str) -> None:
        """Append redacted, inert plain text to `#output-log`."""
        if not self.is_running:
            return
        try:
            log_widget = self.query_one("#output-log", RichLog)
        except NoMatches:
            return
        cleaned = self._sanitize_text(text)
        for line in cleaned.splitlines() or [""]:
            # Wrap in rich.text.Text so brackets like `[bold]` are never interpreted as markup.
            log_widget.write(Text(line))

    def _make_sink(self, task_id: int) -> TuiOutputSink:
        def _emit(line: str) -> None:
            def _deliver() -> None:
                stripped = line.strip()
                with self._state_lock:
                    task = self._active_tasks.get(task_id)
                    if task is not None:
                        if stripped.startswith("[stage] "):
                            task.stage = stripped[len("[stage] ") :].rstrip(".")
                        elif stripped.startswith("[done] ") or stripped.startswith("[FAIL] "):
                            task.stage = ""
                if task is not None:
                    self._refresh_run_status()
                self._append_log(line)

            try:
                if threading.get_ident() == self._ui_thread_id:
                    _deliver()
                else:
                    self.call_from_thread(_deliver)
            except RuntimeError:
                pass

        return TuiOutputSink(_emit)

    def get_output_text(self) -> str:
        """Return plain text currently rendered in `#output-log`."""
        log_widget = self.query_one("#output-log", RichLog)
        return "\n".join(line.text for line in log_widget.lines)

    def _format_error_text(self, exc: Exception) -> str:
        secrets = self._extra_secrets()
        if isinstance(exc, LocalColabError):
            return self._sanitize_text(
                redact_secrets(exc.format_user_message(), extra_secrets=secrets)
            )
        err = LocalColabError(
            category=ErrorCategory.INTERNAL_ERROR,
            summary="Command failed with an unexpected error.",
            cause=redact_secrets(str(exc) or exc.__class__.__name__, extra_secrets=secrets),
            suggested_fix="Check `status` or `logs`, or re-run with `--verbose`.",
            runtime_may_be_active=False,
        )
        return self._sanitize_text(err.format_user_message())

    def _report_command_error(self, exc: Exception) -> None:
        self._append_log(self._format_error_text(exc))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn-plain-shell":
            self._request_exit(fallback_to_plain=True)
        elif event.button.id == "btn-small-quit":
            self._request_exit(fallback_to_plain=False)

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
            self._request_exit(fallback_to_plain=False)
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
        if kind == "confirm_restart":
            self._prompt_confirm_restart()
            return
        if kind == "run_direct":
            self.execute_command_line(spec.prefill_text)

    def _active_session_summary(self) -> str:
        try:
            rec = self._get_runtime().store.get_active()
            if rec is not None:
                model = rec.repo_id or rec.model_input
                return f"{rec.colab_session_name} (id={rec.session_id}, model={model})"
        except Exception:
            pass
        return "No active session recorded."

    def _prompt_confirm_stop(self, *, args: list[str] | None = None) -> None:
        if args:
            self._append_log("Unexpected arguments for `stop`. Usage: stop")
            return
        summary = self._active_session_summary()

        def _on_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self._dispatch_parsed_command("stop", [], raw_line="stop")
            else:
                self._append_log("Stop cancelled.")

        self.push_screen(ConfirmStopModal(summary), callback=_on_confirm)

    def _prompt_confirm_restart(self, *, args: list[str] | None = None) -> None:
        if args:
            self._append_log("Unexpected arguments for `restart`. Usage: restart")
            return
        summary = self._active_session_summary()

        def _on_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self._dispatch_parsed_command("restart", [], raw_line="restart")
            else:
                self._append_log("Restart cancelled.")

        self.push_screen(
            ConfirmActionModal(
                title="Confirm restart",
                message=(
                    "Restart the active or previous LocalColab session?\n"
                    "If a session is currently active, its Colab runtime will be stopped first.\n"
                    f"{summary}"
                ),
                confirm_label="Restart Session",
                confirm_variant="warning",
            ),
            callback=_on_confirm,
        )

    def _prompt_confirm_cache_delete(self, build_id: str, raw_line: str) -> None:
        def _on_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self._dispatch_parsed_command("cache", ["delete", build_id], raw_line=raw_line)
            else:
                self._append_log("Cache delete cancelled.")

        self.push_screen(
            ConfirmActionModal(
                title="Confirm cache delete",
                message=f"Delete cached llama.cpp build `{build_id}` from local disk?",
                confirm_label="Delete Build",
                confirm_variant="error",
            ),
            callback=_on_confirm,
        )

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
            self._request_exit(fallback_to_plain=False)
            return

        if cmd == "help":
            self.action_show_help()
            return

        if cmd == "clear":
            self.query_one("#output-log", RichLog).clear()
            return

        if cmd == "stop":
            self._prompt_confirm_stop(args=args)
            return

        if cmd == "restart":
            self._prompt_confirm_restart(args=args)
            return

        if cmd == "cache" and args and args[0].lower() == "delete":
            if len(args) != 2 or args[1].startswith("-"):
                self._append_log("Usage: cache delete <build_id>")
                return
            self._prompt_confirm_cache_delete(args[1], stripped)
            return

        self._dispatch_parsed_command(cmd, args, raw_line=stripped)

    def _dispatch_parsed_command(self, cmd: str, args: list[str], *, raw_line: str) -> None:
        mutating = _is_mutating_command(cmd, args)
        with self._state_lock:
            active_mutating = next((t for t in self._active_tasks.values() if t.mutating), None)
        if mutating and active_mutating is not None:
            self._append_log(
                f"A mutating command (`{active_mutating.cmd}`) is already running. "
                "Press Ctrl+C to cancel it first."
            )
            return

        known = _MUTATING_COMMANDS | {"status", "logs", "chat", "cache", "doctor"}
        if cmd not in known:
            self._append_log(
                f"Unknown command '{sanitize_control_chars(cmd)}'. "
                "Check the Available commands panel or press F1."
            )
            return

        safe_echo = (
            f"{cmd} [REDACTED]"
            if _line_looks_sensitive(raw_line)
            else self._sanitize_text(raw_line)
        )
        self._append_log(f"> {safe_echo}")

        if cmd == "login":
            self._run_login(args)
            return

        self._launch_command_worker(cmd, args, mutating=mutating)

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

    def _launch_command_worker(self, cmd: str, args: list[str], *, mutating: bool) -> None:
        cancel_event = threading.Event()
        with self._state_lock:
            self._next_task_id += 1
            task_id = self._next_task_id
            task = _ActiveTask(
                task_id=task_id,
                cmd=cmd,
                mutating=mutating,
                cancel_event=cancel_event,
                started_at=time.monotonic(),
            )
            self._active_tasks[task_id] = task

        sink = self._make_sink(task_id)

        def _worker_fn() -> None:
            try:
                if self._cli_runner is not None and cmd in {
                    "status",
                    "run",
                    "logs",
                    "restart",
                    "stop",
                    "cache",
                    "doctor",
                    "update",
                }:
                    argv = [*self._global_argv(), cmd, *args]
                    exit_code = self._cli_runner(argv)
                    if cmd == "run" and cancel_event.is_set():
                        self._cleanup_cancelled_run(sink)
                    elif cmd == "run" and exit_code != 0:
                        self._hint_active_session_after_failed_run(sink)
                    return

                self._execute_explicit_sink_command(cmd, args, sink=sink, cancel_event=cancel_event)
            except KeyboardInterrupt:
                sink.write_line("Interrupted.")
                if cmd == "run":
                    self._cleanup_cancelled_run(sink)
            except Exception as exc:
                if cmd == "run" and cancel_event.is_set():
                    self._cleanup_cancelled_run(sink)
                else:
                    sink.write_line(self._format_error_text(exc))
            finally:
                with self._state_lock:
                    self._active_tasks.pop(task_id, None)
                try:
                    self.call_from_thread(self._refresh_run_status)
                    self.call_from_thread(self.refresh_status)
                except RuntimeError:
                    pass

        worker = self.run_worker(
            _worker_fn,
            name=f"tui-{cmd}-{task_id}",
            group="mutating" if mutating else f"readonly-{task_id}",
            thread=True,
            exit_on_error=False,
        )
        with self._state_lock:
            if task_id in self._active_tasks:
                self._active_tasks[task_id].worker = worker
        self._refresh_run_status()

    def _hint_active_session_after_failed_run(self, sink: TuiOutputSink) -> None:
        try:
            active = self._get_runtime().store.get_active()
        except Exception:
            active = None
        if active is not None:
            sink.write_line(
                f"Hint: Session '{active.session_id}' ({active.colab_session_name}, "
                f"status={active.status.value}) is still active. "
                "Run 'status' to inspect or 'stop' to release it."
            )

    def _cleanup_cancelled_run(self, sink: TuiOutputSink) -> None:
        from localcolab.cli import _render_stop_report

        runtime = self._get_runtime()
        try:
            active = runtime.store.get_active()
        except Exception as exc:
            sink.write_line(
                f"Warning: Run cancelled, and session state inspection failed: {exc}. "
                "Run `status` and `stop` to verify Colab cleanup."
            )
            return
        if active is None:
            sink.write_line("Run cancelled; no active Colab session remains.")
            return
        sink.write_line(
            f"Run cancelled while session '{active.session_id}' ({active.colab_session_name}) "
            "was active; releasing Colab runtime..."
        )
        try:
            stop_result = runtime.lifecycle.stop_session()
            _render_stop_report(stop_result, emit=sink.write_line)
        except Exception as exc:
            sink.write_line(
                f"Warning: Automatic cleanup of cancelled session '{active.session_id}' failed: "
                f"{exc}. Run `status` and `stop` to release the Colab runtime."
            )

    def _prompt_borderline_modal(self, warning: str) -> bool:
        """Ask the user via a modal from a worker thread whether to accept borderline VRAM fit."""
        done = threading.Event()
        decision: dict[str, bool] = {"accepted": False}

        def _show() -> None:
            def _on_done(res: bool | None) -> None:
                decision["accepted"] = bool(res)
                done.set()

            self.push_screen(
                ConfirmActionModal(
                    title="Borderline VRAM fit",
                    message=f"{warning}\n\nContinue with borderline VRAM fit?",
                    confirm_label="Continue",
                    confirm_variant="warning",
                ),
                callback=_on_done,
            )

        try:
            self.call_from_thread(_show)
        except RuntimeError:
            return False
        done.wait()
        return decision["accepted"]

    def _execute_explicit_sink_command(
        self,
        cmd: str,
        args: list[str],
        *,
        sink: TuiOutputSink,
        cancel_event: threading.Event,
    ) -> None:
        from localcolab.cli import (
            _default_wait_for_shutdown,
            _render_cache_entry,
            _render_phase3_summary,
            _render_phase4_summary,
            _render_restart_diff,
            _render_session_summary,
            _render_stop_report,
            _supports_kwarg,
        )
        from localcolab.monitoring import IdleMonitor

        runtime = self._get_runtime()

        if cmd == "logout":
            if args:
                if args in (["--help"], ["-h"]):
                    sink.write_line(
                        "Usage: logout\n"
                        "Sign out local OAuth2 credentials (`colab logout`). "
                        "Refused while a Colab session is active."
                    )
                    return
                raise LocalColabError(
                    category=ErrorCategory.INVALID_INPUT,
                    summary=f"Unexpected argument(s) for `logout`: {' '.join(args)}",
                    suggested_fix=(
                        "Run `logout` with no arguments (after `stop` if a session is active)."
                    ),
                    exit_code=2,
                )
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
            sink.write_line(str(logout_fn()))
            return

        if cmd == "status":
            record, colab_info = runtime.lifecycle.get_status()
            telemetry = (
                runtime.store.load_telemetry() if hasattr(runtime.store, "load_telemetry") else None
            )
            snapshot = build_status_snapshot(
                record,
                colab_info,
                telemetry,
                last_record=runtime.store.get_last(),
            )
            rendered = format_status_snapshot(snapshot, extra_secrets=runtime.registry.values())
            sink.write_line(rendered)
            return

        if cmd == "doctor":
            checks = run_doctor(
                config=runtime.config,
                adapter=runtime.adapter,
                store=runtime.store,
                cache_store=runtime.cache_store,
            )
            report, exit_code = format_doctor_report(
                checks, extra_secrets=runtime.registry.values()
            )
            sink.write_line(report)
            if exit_code != 0:
                sink.write_line(f"Doctor exited with status {exit_code}.")
            return

        if cmd == "update":
            stream = sink.as_text_stream()
            code = run_update(out=stream)
            stream.flush()
            if code == 0:
                sink.write_line(
                    "Update complete. Exit the TUI (`exit` or Ctrl+Q) and relaunch "
                    "`localcolab` to use the new version."
                )
            else:
                sink.write_line(f"Update exited with status {code}.")
            return

        if cmd == "chat":
            reply = execute_chat_command(runtime, args, http_open=self._http_open)
            sink.write_line(reply)
            return

        if cmd == "stop":
            result = runtime.lifecycle.stop_session()
            _render_stop_report(result, emit=sink.write_line)
            return

        if cmd == "logs":
            lines, follow, normalized_source = _parse_logs_args(args)
            source_filter = None if normalized_source == "all" else normalized_source
            log_lines = read_combined_redacted_logs(
                runtime.config.log_file,
                runtime.config.remote_log_file,
                lines=lines,
                source_filter=source_filter,
                extra_secrets=runtime.registry.values(),
            )
            if log_lines:
                for line in log_lines:
                    sink.write_line(line)
            elif not follow:
                sink.write_line("No logs recorded yet.")
            if follow and not cancel_event.is_set():
                follow_redacted_logs(
                    runtime.config.log_file,
                    runtime.config.remote_log_file,
                    emit=sink.write_line,
                    source_filter=source_filter,
                    extra_secrets=runtime.registry.values(),
                    stop_event=cancel_event,
                    max_polls=runtime.follow_max_polls,
                )
            return

        if cmd == "cache":
            self._exec_cache_command(args, sink=sink, render_entry=_render_cache_entry)
            return

        if cmd == "run":
            (
                model_url,
                gpu,
                port,
                hf_token_env,
                build_transfer,
                skip_model_check,
                yes,
            ) = _parse_run_args(args)
            resolved_port = runtime.config.default_port if port is None else port
            if hf_token_env:
                token_val = os.environ.get(hf_token_env)
                if token_val:
                    runtime.registry.register(token_val)

            def _confirm_borderline(warning: str) -> bool:
                if yes or skip_model_check:
                    return True
                if cancel_event.is_set():
                    return False
                return self._prompt_borderline_modal(warning)

            stream = sink.as_text_stream()
            progress = StageProgressReporter(
                stream=stream,
                is_tty=False,
                verbose=self._verbose,
            )
            phase4_session = None
            try:
                if runtime.serve_orchestrator is not None and runtime.gateway_enabled:
                    orchestrator = runtime.serve_orchestrator
                    kwargs: dict[str, Any] = {
                        "gpu": gpu,
                        "port": resolved_port,
                        "hf_token_env": hf_token_env,
                        "auth_mode": runtime.config.auth_mode,
                    }
                    if _supports_kwarg(orchestrator.run_phase4, "transfer_mode"):
                        kwargs["transfer_mode"] = build_transfer
                    if _supports_kwarg(orchestrator.run_phase4, "progress"):
                        kwargs["progress"] = progress
                    if _supports_kwarg(orchestrator.run_phase4, "skip_model_check"):
                        kwargs["skip_model_check"] = skip_model_check
                    if _supports_kwarg(orchestrator.run_phase4, "confirm_borderline"):
                        kwargs["confirm_borderline"] = _confirm_borderline

                    phase4_session = orchestrator.run_phase4(model_url, **kwargs)
                    if cancel_event.is_set():
                        return
                    _render_phase4_summary(phase4_session, emit=sink.write_line)
                    sink.write_line(
                        "Gateway running in TUI worker. Press Ctrl+C to stop and release Colab, "
                        "or run read-only commands."
                    )
                    try:
                        self.call_from_thread(self.refresh_status)
                    except RuntimeError:
                        pass
                    idle_monitor = IdleMonitor(
                        warn_after_seconds=runtime.config.idle_warning_after_seconds,
                        repeat_interval_seconds=runtime.config.idle_warning_repeat_seconds,
                    )
                    if runtime.wait_for_shutdown is not None:
                        runtime.wait_for_shutdown(phase4_session, cancel_event)
                    else:
                        _default_wait_for_shutdown(
                            phase4_session,
                            cancel_event,
                            idle_monitor=idle_monitor,
                            store=runtime.store,
                            logger=runtime.logger,
                            on_warning=lambda ev: sink.write_line(f"Warning: {ev.message}"),
                            on_disconnect=sink.write_line,
                        )
                    return

                if runtime.serve_orchestrator is not None:
                    p3_kwargs: dict[str, Any] = {
                        "gpu": gpu,
                        "port": resolved_port,
                        "hf_token_env": hf_token_env,
                        "auth_mode": runtime.config.auth_mode,
                    }
                    if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "transfer_mode"):
                        p3_kwargs["transfer_mode"] = build_transfer
                    if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "progress"):
                        p3_kwargs["progress"] = progress
                    if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "skip_model_check"):
                        p3_kwargs["skip_model_check"] = skip_model_check
                    if _supports_kwarg(runtime.serve_orchestrator.run_phase3, "confirm_borderline"):
                        p3_kwargs["confirm_borderline"] = _confirm_borderline
                    p3_outcome = runtime.serve_orchestrator.run_phase3(model_url, **p3_kwargs)
                    if cancel_event.is_set():
                        return
                    _render_phase3_summary(p3_outcome, emit=sink.write_line)
                    return

                p1_outcome = runtime.lifecycle.start_session(
                    model_url,
                    gpu=gpu,
                    port=resolved_port,
                    hf_token_env=hf_token_env,
                    auth_mode=runtime.config.auth_mode,
                )
                if cancel_event.is_set():
                    return
                _render_session_summary(
                    p1_outcome,
                    heading="LocalColab session provisioned (Phase 1):",
                    emit=sink.write_line,
                )
            finally:
                progress.close()
                stream.flush()
                if phase4_session is not None:
                    phase4_session.close()
                if cancel_event.is_set():
                    self._cleanup_cancelled_run(sink)
            return

        if cmd == "restart":
            stream = sink.as_text_stream()
            progress = StageProgressReporter(
                stream=stream,
                is_tty=False,
                verbose=self._verbose,
            )
            phase4_session = None
            try:
                if runtime.serve_orchestrator is not None and runtime.gateway_enabled:
                    orchestrator = runtime.serve_orchestrator
                    if _supports_kwarg(orchestrator.restart_phase4, "progress"):
                        phase4_session, diff = orchestrator.restart_phase4(progress=progress)
                    else:
                        phase4_session, diff = orchestrator.restart_phase4()
                    if cancel_event.is_set():
                        return
                    _render_phase4_summary(phase4_session, emit=sink.write_line)
                    if diff is not None:
                        _render_restart_diff(diff, emit=sink.write_line)
                    try:
                        self.call_from_thread(self.refresh_status)
                    except RuntimeError:
                        pass
                    idle_monitor = IdleMonitor(
                        warn_after_seconds=runtime.config.idle_warning_after_seconds,
                        repeat_interval_seconds=runtime.config.idle_warning_repeat_seconds,
                    )
                    if runtime.wait_for_shutdown is not None:
                        runtime.wait_for_shutdown(phase4_session, cancel_event)
                    else:
                        _default_wait_for_shutdown(
                            phase4_session,
                            cancel_event,
                            idle_monitor=idle_monitor,
                            store=runtime.store,
                            logger=runtime.logger,
                            on_warning=lambda ev: sink.write_line(f"Warning: {ev.message}"),
                            on_disconnect=sink.write_line,
                        )
                    return

                outcome = runtime.lifecycle.restart_session()
                if cancel_event.is_set():
                    return
                _render_session_summary(
                    outcome,
                    heading="LocalColab session restarted:",
                    emit=sink.write_line,
                )
                if outcome.gpu_changed:
                    actual = outcome.record.actual_gpu or outcome.colab_info.hardware or ""
                    sink.write_line(
                        f"Notice: Allocated GPU changed on restart "
                        f"(now {sanitize_control_chars(actual)})."
                    )
            finally:
                progress.close()
                stream.flush()
                if phase4_session is not None:
                    phase4_session.close()
                if cancel_event.is_set():
                    self._cleanup_cancelled_run(sink)
            return

    def _exec_cache_command(
        self,
        args: list[str],
        *,
        sink: TuiOutputSink,
        render_entry: Callable[..., None],
    ) -> None:
        runtime = self._get_runtime()
        if not args or args[0] in {"-h", "--help"}:
            sink.write_line(
                "Usage: cache <list [--verbose] | verify [BUILD_ID] | delete <BUILD_ID> | "
                "upload-drive [BUILD_ID] [--skip|--yes]>"
            )
            return

        sub = args[0].lower()
        sub_args = args[1:]

        if sub == "list":
            verbose_flag = any(tok in {"--verbose", "-v"} for tok in sub_args)
            builds = runtime.cache_store.list_builds()
            if not builds:
                sink.write_line("No cached llama.cpp builds found.")
                return
            show_full = verbose_flag or self._verbose or runtime.verbose
            for idx, entry in enumerate(builds):
                if idx > 0:
                    sink.write_line("")
                render_entry(entry, verbose=show_full, emit=sink.write_line)
            return

        if sub == "verify":
            target_id = sub_args[0] if sub_args else None
            results = (
                [runtime.cache_store.verify_build(target_id)]
                if target_id is not None
                else runtime.cache_store.verify_all()
            )
            if not results:
                sink.write_line("No cached llama.cpp builds to verify.")
                return
            for res in results:
                safe_id = sanitize_control_chars(res.build_id)
                if res.valid:
                    sink.write_line(f"PASS  {safe_id}")
                else:
                    sink.write_line(f"FAIL  {safe_id}")
                    for reason in res.reasons or ["Verification failed."]:
                        sink.write_line(f"  - {sanitize_control_chars(reason)}")
            return

        if sub == "delete":
            if len(sub_args) != 1:
                raise InvalidInputError(
                    summary="Usage: cache delete <build_id>",
                    suggested_fix="Run `cache list` to inspect build IDs.",
                )
            build_id = sub_args[0]
            deleted = runtime.cache_store.delete_build(build_id)
            if not deleted:
                raise InvalidStateError(
                    summary=f"Cached build '{build_id}' was not found.",
                    suggested_fix="Run `cache list` to inspect available builds.",
                )
            sink.write_line(f"Deleted cached llama.cpp build `{sanitize_control_chars(build_id)}`.")
            return

        if sub == "upload-drive":
            if "--skip" in sub_args:
                sink.write_line(
                    "Skipped Google Drive upload. Google Drive is strictly optional; "
                    "LocalColab continues normally with the local build cache."
                )
                return
            if "--yes" not in sub_args and "-y" not in sub_args:
                raise InvalidInputError(
                    summary="Pass `--yes` to confirm Drive access or `--skip` to skip.",
                    suggested_fix="Run `cache upload-drive --skip` or `cache upload-drive --yes`.",
                )
            builds = runtime.cache_store.list_builds()
            if not builds:
                raise InvalidStateError(
                    summary="No cached llama.cpp builds found to upload.",
                    suggested_fix="Run `cache list` or pass `--skip`.",
                )
            target_id = next(
                (tok for tok in sub_args if not tok.startswith("-")),
                max(builds, key=lambda entry: entry.created_at).build_id,
            )
            verification = runtime.cache_store.verify_build(target_id)
            if not verification.valid:
                raise CacheCorruptError(
                    summary=(
                        f"Cached build '{target_id}' failed verification and cannot be uploaded."
                    ),
                    cause="; ".join(verification.reasons or ["Verification failed."]),
                )
            active = runtime.store.get_active()
            raise DriveUploadError(
                summary=(
                    "Cannot upload cached build to Google Drive without an active Colab session."
                    if active is None
                    else (
                        f"Standalone Google Drive upload for build '{target_id}' "
                        "requires an active Agent tunnel."
                    )
                ),
                suggested_fix="Pass `--skip` (Google Drive is strictly optional).",
                runtime_may_be_active=active is not None,
            )

        raise InvalidInputError(
            summary=f"Unknown `cache` subcommand `{sub}`.",
            suggested_fix="Choose one of: list, verify, delete, upload-drive.",
        )

    def action_interrupt_command(self) -> None:
        """Cooperatively cancel active worker(s) without quitting the TUI."""
        with self._state_lock:
            tasks = list(self._active_tasks.values())
        if not tasks:
            inp = self.query_one("#command-input", Input)
            if inp.value:
                inp.value = ""
            else:
                self._append_log(
                    "No command running. Use `exit`, `quit`, or Ctrl+Q to leave the TUI."
                )
            return

        for task in tasks:
            task.cancel_event.set()
            if task.worker is not None:
                task.worker.cancel()
        names = ", ".join(task.cmd for task in tasks)
        self._append_log(f"Cancelling {names}...")

    def _build_in_flight_exit_warning(
        self,
        cmd: str,
        active_record: SessionRecord | None,
    ) -> str:
        lines = [f"Warning: Mutating command `{cmd}` is currently in progress."]
        if cmd == "update":
            lines.append(
                "Leaving now may terminate the installer mid-flight and leave a half-updated "
                "LocalColab installation."
            )
        else:
            lines.append(
                "Leaving now may abandon an in-flight Colab operation and leave a provisioned "
                "Colab runtime consuming compute units."
            )
        if active_record is not None:
            lines.append(
                f"Active session: {active_record.session_id} "
                f"({active_record.colab_session_name}, status={active_record.status.value})."
            )
        else:
            lines.append("No completed session record was saved yet, or provisioning is in flight.")
        lines.append(
            "Remedy: Wait for the command to finish (or press Ctrl+C to cancel safely), "
            "or run `localcolab status` and `localcolab stop` to release any Colab runtime."
        )
        return "\n".join(lines)

    def _request_exit(self, *, fallback_to_plain: bool = False) -> None:
        with self._state_lock:
            active_mutating = next((t for t in self._active_tasks.values() if t.mutating), None)
        if active_mutating is None:
            self.fallback_to_plain = fallback_to_plain
            self.exit(0)
            return

        if isinstance(self.screen, ConfirmActionModal):
            return

        try:
            active_record = self._get_local_active_record()
        except Exception:
            active_record = None
        warning_text = self._build_in_flight_exit_warning(active_mutating.cmd, active_record)

        def _on_confirm(confirmed: bool | None) -> None:
            if confirmed:
                self.exit_notice = warning_text
                self._append_log(warning_text)
                self.fallback_to_plain = fallback_to_plain
                self.exit(0)
            else:
                self._append_log(
                    f"Exit cancelled; `{active_mutating.cmd}` is still running. "
                    "Press Ctrl+C to cancel it safely."
                )

        self.push_screen(
            ConfirmActionModal(
                title=f"Mutating command `{active_mutating.cmd}` in progress",
                message=f"{warning_text}\n\nLeave the TUI anyway?",
                confirm_label="Leave Anyway",
                confirm_variant="error",
            ),
            callback=_on_confirm,
        )

    def action_quit_tui(self) -> None:
        """Exit the TUI explicitly (guarded while a mutating command is in flight)."""
        self._request_exit(fallback_to_plain=False)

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
    env: Mapping[str, str] | None = None,
) -> int:
    """Launch the full Textual TUI, falling back cleanly for `TERM=dumb` or small terminals."""
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    in_stream = stdin if stdin is not None else sys.stdin

    if is_dumb_terminal(env):
        out_stream.write(
            "TERM=dumb does not support the full-screen TUI. "
            "Falling back to the plain shell (`localcolab shell --plain`).\n"
        )
        out_stream.flush()
        use_plain = True if confirm_plain is None else confirm_plain()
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
        no_color=is_no_color_env(env),
    )
    result = tui_app.run()
    if tui_app.exit_notice:
        err_stream.write(sanitize_tui_text(tui_app.exit_notice) + "\n")
        err_stream.flush()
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
    "ConfirmActionModal",
    "ConfirmStopModal",
    "HelpModal",
    "LocalColabTuiApp",
    "TuiCommandSpec",
    "TuiOutputSink",
    "is_dumb_terminal",
    "is_no_color_env",
    "launch_tui",
    "sanitize_tui_text",
]
