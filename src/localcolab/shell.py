"""Simple interactive REPL shell for LocalColab (no TUI, no disk history)."""

from __future__ import annotations

import contextlib
import json
import shlex
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import click
import typer

from localcolab import __version__
from localcolab.errors import ErrorCategory, InvalidStateError, LocalColabError
from localcolab.logging import redact_secrets, sanitize_control_chars, sanitize_terminal_text
from localcolab.models import AuthMode, SessionRecord, SessionStatus
from localcolab.ssh_forward import is_pid_alive

if TYPE_CHECKING:
    from localcolab.cli import CliRuntime

_SUPPORTED_COMMANDS_HELP = """Available commands:
  help                  Show this command summary
  login                 Start official Google Colab OAuth2 sign-in (`colab usage`)
  logout                Sign out local OAuth2 credentials (`colab logout`)
  status                Inspect current LocalColab and Colab session status
  run <model> [opts]    Provision a Colab GPU runtime and start the local gateway
  logs [opts]           Show logs (use `logs --follow`; Ctrl+C returns to shell)
  chat [message]        Send a quick test chat request to the active local gateway
  restart               Restart the active or previous session
  stop                  Stop the active session and release the Colab runtime
  cache <subcommand>    Inspect, verify, or delete cached llama.cpp builds
  doctor                Check local installation, colab CLI, SSH keys, and state
  update                Update LocalColab when installed via uv tool or pipx
  clear                 Clear the terminal screen
  exit | quit           Exit this shell (does not stop an active Colab session)"""

_RUNTIME_ACTIVE_STATUSES = frozenset(
    {
        SessionStatus.PROVISIONING,
        SessionStatus.PROVISIONED,
        SessionStatus.CLEANUP_UNKNOWN,
    }
)


def _session_may_hold_stale_runtime(record: SessionRecord) -> bool:
    """Return True if a stored active session is incomplete or lacks a live local owner."""
    if record.status in _RUNTIME_ACTIVE_STATUSES:
        return True
    if (
        record.status == SessionStatus.READY
        and record.local_process_pid is not None
        and not is_pid_alive(record.local_process_pid)
    ):
        return True
    return False


def _format_banner_session_summary(record: SessionRecord | None) -> tuple[str, str | None]:
    """Return `(one_line_summary, optional_warning)` for the shell startup banner."""
    if record is None:
        return ("Session: no active session", None)

    model = sanitize_control_chars(record.repo_id or record.model_input)
    gpu = sanitize_control_chars(record.actual_gpu or record.requested_gpu or "auto")
    summary = (
        f"Session: {sanitize_control_chars(record.colab_session_name)} "
        f"(id={sanitize_control_chars(record.session_id)}, status={record.status.value}, "
        f"model={model}, gpu={gpu})"
    )
    warning: str | None = None
    if _session_may_hold_stale_runtime(record):
        warning = (
            f"Warning: Session '{sanitize_control_chars(record.session_id)}' "
            f"({sanitize_control_chars(record.colab_session_name)}, status={record.status.value}) "
            "may still hold an active Colab runtime and consume compute units. "
            "Run 'status' to inspect, then 'stop' to release the runtime."
        )
    return (summary, warning)


def _line_looks_sensitive(line: str) -> bool:
    lower = line.lower()
    return (
        "lc_sk_" in lower
        or "hf_" in lower
        or "--api-key" in lower
        or "bearer " in lower
        or "authorization" in lower
        or "ya29." in lower
        or "gho_" in lower
        or "ghp_" in lower
        or "code=" in lower
    )


def resolve_auth_summary(
    runtime: CliRuntime | None,
    default_auth_mode: AuthMode,
    *,
    extra_secrets: tuple[str, ...] = (),
) -> tuple[str, str | None]:
    """Return `(safe_mode, optional_safe_account)` without exposing secrets."""
    mode = default_auth_mode.value
    account: str | None = None
    if runtime is not None:
        try:
            getter = getattr(runtime.adapter, "get_auth_summary", None)
            if callable(getter):
                raw_mode, raw_account = getter()
                if isinstance(raw_mode, str) and raw_mode.strip():
                    mode = raw_mode.strip()
                if isinstance(raw_account, str) and raw_account.strip():
                    account = raw_account.strip()
        except Exception:
            pass
    safe_mode = sanitize_control_chars(mode)
    if account:
        safe_acct = sanitize_control_chars(redact_secrets(account, extra_secrets=extra_secrets))
        return (safe_mode, safe_acct)
    return (safe_mode, None)


def execute_chat_command(
    runtime: CliRuntime,
    args: list[str],
    *,
    http_open: Callable[..., Any] | None = None,
) -> str:
    """Execute a `chat` command against the active local loopback gateway."""
    import os

    opener = http_open or urllib.request.urlopen
    api_key: str | None = None
    message_parts: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--api-key":
            if idx + 1 >= len(args):
                raise LocalColabError(
                    category=ErrorCategory.INVALID_INPUT,
                    summary="Missing value for `--api-key`.",
                    suggested_fix="Pass `chat --api-key <KEY> [message]`.",
                    exit_code=2,
                )
            api_key = args[idx + 1]
            runtime.registry.register(api_key)
            idx += 2
            continue
        if tok.startswith("--api-key="):
            api_key = tok.split("=", 1)[1]
            runtime.registry.register(api_key)
            idx += 1
            continue
        message_parts.append(tok)
        idx += 1

    record = runtime.store.get_active()
    if record is None:
        raise InvalidStateError(
            summary="No active LocalColab session is running.",
            suggested_fix="Start a session first with `run <model>`, then retry `chat`.",
        )
    if record.status != SessionStatus.READY:
        raise InvalidStateError(
            summary=(
                f"Active session '{record.colab_session_name}' is not ready "
                f"(status={record.status.value})."
            ),
            suggested_fix="Run `status` to inspect or `stop` to release the runtime.",
        )

    if not api_key:
        env_key = os.environ.get("LOCALCOLAB_API_KEY", "").strip()
        if env_key:
            api_key = env_key
            runtime.registry.register(api_key)
    if not api_key:
        raise InvalidStateError(
            summary="No session API key provided for `chat`.",
            suggested_fix=(
                "Pass `chat --api-key <API_KEY> [message]` or export `LOCALCOLAB_API_KEY`."
            ),
        )

    prompt_text = " ".join(message_parts).strip() or "Hello! Reply with one short sentence."
    model_id = record.repo_id or record.model_input
    url = f"http://127.0.0.1:{record.local_port}/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": 128,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with opener(req, timeout=30.0) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        raise LocalColabError(
            category=ErrorCategory.API_TEST_FAILURE,
            summary=f"Gateway chat request failed with HTTP {exc.code}.",
            cause=redact_secrets(body, extra_secrets=runtime.registry.values()) or str(exc),
            suggested_fix=("Verify the session API key and run `status` to check gateway health."),
            runtime_may_be_active=True,
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LocalColabError(
            category=ErrorCategory.API_TEST_FAILURE,
            summary=f"Could not reach local gateway at {url}.",
            cause=redact_secrets(str(exc), extra_secrets=runtime.registry.values()),
            suggested_fix="Run `status` to verify the gateway is running on this port.",
            runtime_may_be_active=True,
        ) from exc

    data = json.loads(raw.decode("utf-8"))
    choices = data.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = str(msg.get("content", ""))
    return content.strip() or "(empty response)"


def _default_cli_invoker(
    argv: list[str],
    *,
    runtime: CliRuntime | None,
    auth_mode: AuthMode,
    colab_config: Path | None,
    verbose: bool,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    from localcolab.cli import _CliOptions, app

    opts = _CliOptions(
        auth_mode=auth_mode,
        colab_config=colab_config,
        verbose=verbose,
        runtime=runtime,
    )
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            app(argv, prog_name="localcolab", standalone_mode=False, obj=opts)
            return 0
        except typer.Exit as exc:
            return int(exc.exit_code)
        except click.exceptions.Exit as exc:
            return int(exc.exit_code)
        except SystemExit as exc:
            code = exc.code
            return int(code) if isinstance(code, int) else (0 if code is None else 1)


class InteractiveShell:
    """Thin interactive REPL dispatching to existing LocalColab CLI logic."""

    PROMPT = "localcolab> "

    def __init__(
        self,
        *,
        auth_mode: AuthMode = AuthMode.OAUTH2,
        colab_config: Path | None = None,
        verbose: bool = False,
        runtime: CliRuntime | None = None,
        runtime_factory: Callable[[], CliRuntime] | None = None,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        is_tty: bool | None = None,
        cli_runner: Callable[[list[str]], int] | None = None,
        http_open: Callable[..., Any] | None = None,
    ) -> None:
        self._auth_mode = auth_mode
        self._colab_config = colab_config
        self._verbose = verbose
        self._runtime = runtime
        self._runtime_factory = runtime_factory
        self._stdin: TextIO = stdin if stdin is not None else sys.stdin
        self._stdout: TextIO = stdout if stdout is not None else sys.stdout
        self._stderr: TextIO = stderr if stderr is not None else sys.stderr
        if is_tty is None:
            in_tty = bool(getattr(self._stdin, "isatty", lambda: False)())
            out_tty = bool(getattr(self._stdout, "isatty", lambda: False)())
            self._is_tty = in_tty and out_tty
        else:
            self._is_tty = is_tty
        self._cli_runner = cli_runner
        self._http_open = http_open or urllib.request.urlopen
        self._readline: Any = None
        if self._is_tty and self._stdin is sys.stdin and self._stdout is sys.stdout:
            self._setup_in_memory_readline()

    def _setup_in_memory_readline(self) -> None:
        try:
            import readline  # noqa: PLC0415
        except ImportError:
            self._readline = None
            return
        # Strictly in-memory history: never read or write any history file on disk.
        try:
            readline.clear_history()
            if hasattr(readline, "set_auto_history"):
                readline.set_auto_history(False)
        except Exception:
            pass
        self._readline = readline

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

    def _write_out(self, text: str) -> None:
        cleaned = sanitize_terminal_text(redact_secrets(text, extra_secrets=self._extra_secrets()))
        self._stdout.write(cleaned)
        if not cleaned.endswith("\n"):
            self._stdout.write("\n")
        self._stdout.flush()

    def _write_err(self, text: str) -> None:
        cleaned = sanitize_terminal_text(redact_secrets(text, extra_secrets=self._extra_secrets()))
        self._stderr.write(cleaned)
        if not cleaned.endswith("\n"):
            self._stderr.write("\n")
        self._stderr.flush()

    def _global_argv(self) -> list[str]:
        args: list[str] = ["--auth", self._auth_mode.value]
        if self._colab_config is not None:
            args.extend(["--colab-config", str(self._colab_config)])
        if self._verbose:
            args.append("--verbose")
        return args

    def _format_auth_banner_line(self) -> str:
        runtime: CliRuntime | None = None
        try:
            runtime = self._get_runtime()
        except Exception:
            runtime = None
        mode, account = resolve_auth_summary(
            runtime,
            self._auth_mode,
            extra_secrets=self._extra_secrets(),
        )
        if account:
            return f"Auth: {mode} ({account})"
        return f"Auth: {mode}"

    def render_banner(self) -> None:
        """Print startup version, auth summary, active session summary/warning, and shell hint."""
        self._write_out(f"LocalColab {__version__}")
        self._write_out(self._format_auth_banner_line())
        active_record: SessionRecord | None = None
        try:
            active_record = self._get_runtime().store.get_active()
        except Exception as exc:
            self._write_err(f"Warning: Could not inspect session state: {exc}")
        summary, warning = _format_banner_session_summary(active_record)
        self._write_out(summary)
        if warning:
            self._write_err(warning)
        self._write_out("Type 'help' for commands, 'exit' to quit.")

    def _read_line(self) -> str | None:
        if self._readline is not None:
            try:
                line = input(self.PROMPT)
            except EOFError:
                self._stdout.write("\n")
                self._stdout.flush()
                return None
            if line.strip() and not _line_looks_sensitive(line):
                try:
                    self._readline.add_history(line)
                except Exception:
                    pass
            return line

        self._stdout.write(self.PROMPT)
        self._stdout.flush()
        raw = self._stdin.readline()
        if raw == "":
            self._stdout.write("\n")
            self._stdout.flush()
            return None
        return raw.rstrip("\r\n")

    def _run_cli_subcommand(self, tokens: list[str]) -> int:
        argv = [*self._global_argv(), *tokens]
        if self._cli_runner is not None:
            return self._cli_runner(argv)
        return _default_cli_invoker(
            argv,
            runtime=self._runtime,
            auth_mode=self._auth_mode,
            colab_config=self._colab_config,
            verbose=self._verbose,
            stdout=self._stdout,
            stderr=self._stderr,
        )

    def _handle_login(self, args: list[str]) -> int:
        if args:
            if args in (["--help"], ["-h"]):
                self._write_out(
                    "Usage: login\n"
                    "Start official Google Colab OAuth2 login (`colab usage`) or "
                    "print ADC guidance."
                )
                return 0
            raise LocalColabError(
                category=ErrorCategory.INVALID_INPUT,
                summary=f"Unexpected argument(s) for `login`: {' '.join(args)}",
                suggested_fix="Run `login` with no extra arguments (set `--auth` at startup).",
                exit_code=2,
            )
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
        message = str(login_fn())
        self._write_out(message)
        return 0

    def _handle_logout(self, args: list[str]) -> int:
        if args:
            if args in (["--help"], ["-h"]):
                self._write_out(
                    "Usage: logout\n"
                    "Sign out local OAuth2 credentials (`colab logout`). "
                    "Refused while a Colab session is active."
                )
                return 0
            raise LocalColabError(
                category=ErrorCategory.INVALID_INPUT,
                summary=f"Unexpected argument(s) for `logout`: {' '.join(args)}",
                suggested_fix=(
                    "Run `logout` with no arguments (after `stop` if a session is active)."
                ),
                exit_code=2,
            )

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
        self._write_out(message)
        return 0

    def _handle_chat(self, args: list[str]) -> int:
        runtime = self._get_runtime()
        reply = execute_chat_command(runtime, args, http_open=self._http_open)
        self._write_out(reply)
        return 0

    def _warn_if_run_left_active_session(self) -> None:
        try:
            active = self._get_runtime().store.get_active()
        except Exception:
            return
        if active is not None and active.status in _RUNTIME_ACTIVE_STATUSES:
            self._write_err(
                f"Warning: Interrupted `run` left session '{active.session_id}' "
                f"({active.colab_session_name}, status={active.status.value}); "
                "a Colab runtime may still be active and consuming compute units.\n"
                "Run 'status' to inspect or 'stop' to release the runtime."
            )

    def _report_command_error(self, exc: Exception) -> None:
        secrets = self._extra_secrets()
        if isinstance(exc, LocalColabError):
            msg = redact_secrets(exc.format_user_message(), extra_secrets=secrets)
            self._write_err(msg)
            return
        if isinstance(exc, click.ClickException):
            self._write_err(f"Error: {redact_secrets(exc.format_message(), extra_secrets=secrets)}")
            return
        err = LocalColabError(
            category=ErrorCategory.INTERNAL_ERROR,
            summary="Command failed with an unexpected error.",
            cause=redact_secrets(str(exc) or exc.__class__.__name__, extra_secrets=secrets),
            suggested_fix="Check `status` or `logs`, or re-run with `--verbose`.",
            runtime_may_be_active=False,
        )
        self._write_err(err.format_user_message())

    def execute_line(self, line: str) -> bool:
        """Parse and execute one shell command line. Return False to exit the shell."""
        stripped = line.strip()
        if not stripped:
            return True

        try:
            tokens = shlex.split(stripped)
        except ValueError as exc:
            self._write_err(f"Syntax error: {exc}")
            return True

        if not tokens:
            return True

        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd in {"exit", "quit"}:
            return False

        if cmd == "help":
            self._write_out(_SUPPORTED_COMMANDS_HELP)
            return True

        if cmd == "clear":
            if self._is_tty:
                self._stdout.write("\x1b[2J\x1b[H")
                self._stdout.flush()
            else:
                self._write_out("")
            return True

        try:
            if cmd == "login":
                self._handle_login(args)
                return True

            if cmd == "logout":
                self._handle_logout(args)
                return True

            if cmd == "chat":
                self._handle_chat(args)
                return True

            if cmd in {"status", "run", "logs", "restart", "stop", "cache", "doctor", "update"}:
                exit_code = self._run_cli_subcommand([cmd, *args])
                if cmd == "run" and exit_code != 0:
                    try:
                        active = self._get_runtime().store.get_active()
                    except Exception:
                        active = None
                    if active is not None:
                        self._write_err(
                            "Hint: Run 'status' to inspect the active session or 'stop' to "
                            "release it."
                        )
                return True

            self._write_err(
                f"Unknown command '{sanitize_control_chars(tokens[0])}'. "
                "Type 'help' for available commands."
            )
            return True
        except KeyboardInterrupt:
            self._write_err("\nInterrupted.")
            if cmd == "run":
                self._warn_if_run_left_active_session()
            return True
        except Exception as exc:
            self._report_command_error(exc)
            return True

    def run(self) -> int:
        """Run the interactive shell loop until exit/quit/EOF."""
        self.render_banner()
        while True:
            try:
                line = self._read_line()
            except KeyboardInterrupt:
                self._stdout.write("\n")
                self._stdout.flush()
                continue
            if line is None:
                break
            if not self.execute_line(line):
                break
        return 0
