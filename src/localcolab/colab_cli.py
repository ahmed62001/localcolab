"""Adapter encapsulating all official `google-colab-cli` interactions.

This module is the SOLE place in LocalColab that knows `google-colab-cli`
commands, flags, output formats, and error strings. All subprocess calls use
`shell=False` and pass global options before subcommands.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from packaging.version import InvalidVersion, Version

from localcolab import MIN_COLAB_CLI_VERSION
from localcolab.errors import (
    ColabAuthError,
    ColabCliIncompatibleError,
    ColabCliMissingError,
    ColabGpuUnavailableError,
    ColabProvisioningError,
    ColabQuotaError,
    ColabSessionNotFoundError,
    ErrorCategory,
    InvalidInputError,
    LocalColabError,
)
from localcolab.logging import REDACTED, SecretRegistry, redact_secrets
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    CommandResult,
    CommandRunner,
    ExecResult,
    StopResult,
)

SUPPORTED_GPUS: tuple[str, ...] = ("T4", "L4", "G4", "A100", "H100")

_VERSION_RE = re.compile(r"Version:\s*([0-9]+(?:\.[0-9]+)*(?:[a-zA-Z0-9.+-]*)?)")
_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+"
    r"(?P<endpoint>\S+)\s*\|\s*"
    r"Hardware:\s*(?P<hardware>[^|]+?)\s*\|\s*"
    r"Shape:\s*(?P<shape>[^|]+?)\s*\|\s*"
    r"Variant:\s*(?P<variant>[^|]+?)"
    r"(?:\s*\|\s*Status:\s*(?P<status>.+?))?\s*$"
)
_HTTP_5XX_RE = re.compile(r"http\s+(?:502|503|504)\b", re.IGNORECASE)
_OAUTH_PROMPT_MARKERS: tuple[str, ...] = (
    "enter the authorization code",
    "to authorize colab-cli",
    "visit this url in any browser",
    "after approving, google will display an authorization code",
)
_AUTH_ERROR_MARKERS: tuple[str, ...] = (
    "refresherror",
    "defaultcredentialserror",
    "oauth",
    "401",
    "403",
    "keyring",
    "credentials",
    "unauthenticated",
    "reauthenticate",
)
_NETWORK_ERROR_MARKERS: tuple[str, ...] = (
    "connectionerror",
    "nameresolutionerror",
    "dns",
    "sslerror",
    "temporary failure in name resolution",
    "failed to establish a new connection",
)


_ENV_FLAG_TEXT_RE = re.compile(r"(--env(?:=|\s+))([^\s=]+)(=)(\S+)")


def _redact_command_args(args: Sequence[str]) -> list[str]:
    """Redact `--env` values in a CLI argument vector before formatting."""
    redacted: list[str] = []
    redact_next = False
    for arg in args:
        if redact_next:
            if "=" in arg:
                key, _, _val = arg.partition("=")
                redacted.append(f"{key}={REDACTED}")
            else:
                redacted.append(REDACTED)
            redact_next = False
            continue
        if arg == "--env":
            redacted.append(arg)
            redact_next = True
            continue
        if arg.startswith("--env="):
            payload = arg[len("--env=") :]
            if "=" in payload:
                key, _, _val = payload.partition("=")
                redacted.append(f"--env={key}={REDACTED}")
            else:
                redacted.append(f"--env={REDACTED}")
            continue
        redacted.append(arg)
    return redacted


def _redact_env_flags_in_command_text(text: str) -> str:
    """Defense-in-depth redaction for `--env KEY=VAL` fragments inside command strings."""
    return _ENV_FLAG_TEXT_RE.sub(rf"\1\2\3{REDACTED}", text)


class CommandTimeoutError(TimeoutError):
    """TimeoutError preserving captured stdout/stderr from a timed-out subprocess."""

    def __init__(
        self,
        message: str,
        *,
        stdout: str = "",
        stderr: str = "",
        extra_secrets: Iterable[str] = (),
    ) -> None:
        redacted_message = _redact_env_flags_in_command_text(
            redact_secrets(message, extra_secrets=extra_secrets)
        )
        super().__init__(redacted_message)
        self.stdout = redact_secrets(stdout, extra_secrets=extra_secrets)
        self.stderr = redact_secrets(stderr, extra_secrets=extra_secrets)


def _decode_timeout_stream(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


def _contains_oauth_prompt(text: str) -> bool:
    lower = text.lower()
    if any(marker in lower for marker in _OAUTH_PROMPT_MARKERS):
        return True
    if ("eoferror" in lower or "eof when reading a line" in lower) and (
        "authorize" in lower or "colab-cli" in lower or "oauth" in lower
    ):
        return True
    return False


class SubprocessRunner:
    """Default `CommandRunner` executing commands with `shell=False`."""

    def __init__(self, *, registry: SecretRegistry | None = None) -> None:
        self._registry = registry

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = list(args)
        run_env: dict[str, str] | None = None
        if env is not None:
            run_env = dict(os.environ)
            run_env.update(env)

        run_kwargs: dict[str, object] = {
            "shell": False,
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "env": run_env,
        }
        if input_text is not None:
            run_kwargs["input"] = input_text
        else:
            run_kwargs["stdin"] = subprocess.DEVNULL

        try:
            completed = subprocess.run(cmd, **run_kwargs)  # type: ignore[call-overload]
        except FileNotFoundError as exc:
            raise ColabCliMissingError(
                summary=f"Executable '{cmd[0]}' was not found."
                if cmd
                else "Official google-colab-cli (`colab`) was not found.",
                cause=str(exc),
            ) from exc
        except subprocess.TimeoutExpired as exc:
            secrets = self._registry.values() if self._registry is not None else ()
            redacted_cmd = " ".join(_redact_command_args(cmd))
            raise CommandTimeoutError(
                redact_secrets(
                    f"Command timed out after {timeout}s: {redacted_cmd}",
                    extra_secrets=secrets,
                ),
                stdout=redact_secrets(_decode_timeout_stream(exc.stdout), extra_secrets=secrets),
                stderr=redact_secrets(_decode_timeout_stream(exc.stderr), extra_secrets=secrets),
                extra_secrets=secrets,
            ) from exc

        return CommandResult(
            args=tuple(cmd),
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    def run_interactive(
        self,
        args: Sequence[str],
        *,
        timeout: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> int:
        """Execute an interactive command with inherited stdio and `shell=False`."""
        cmd = list(args)
        run_env: dict[str, str] | None = None
        if env is not None:
            run_env = dict(os.environ)
            run_env.update(env)

        try:
            completed = subprocess.run(
                cmd,
                shell=False,
                timeout=timeout,
                env=run_env,
                check=False,
            )
        except FileNotFoundError as exc:
            raise ColabCliMissingError(
                summary=f"Executable '{cmd[0]}' was not found."
                if cmd
                else "Official google-colab-cli (`colab`) was not found.",
                cause=str(exc),
            ) from exc
        except subprocess.TimeoutExpired as exc:
            secrets = self._registry.values() if self._registry is not None else ()
            redacted_cmd = " ".join(_redact_command_args(cmd))
            raise CommandTimeoutError(
                redact_secrets(
                    f"Command timed out after {timeout}s: {redacted_cmd}",
                    extra_secrets=secrets,
                ),
                extra_secrets=secrets,
            ) from exc
        return int(completed.returncode)


def _format_timeout_arg(timeout: float) -> str:
    if float(timeout).is_integer():
        return str(int(timeout))
    return str(timeout)


def _is_rsa_key_file(path: Path) -> bool:
    if path.name.lower() in {"id_rsa", "id_rsa.pub"}:
        return True

    candidate_paths: list[Path] = [path]
    if not path.name.endswith(".pub"):
        candidate_paths.append(path.with_name(f"{path.name}.pub"))

    for candidate in candidate_paths:
        try:
            if candidate.is_file():
                prefix = candidate.read_text(encoding="utf-8", errors="ignore").lstrip()[:16]
                if prefix.startswith("ssh-rsa"):
                    return True
        except OSError:
            continue
    return False


def _validate_ssh_identity(identity: Path) -> None:
    if _is_rsa_key_file(identity):
        raise InvalidInputError(
            summary=f"RSA SSH key '{identity}' is not accepted by Google Colab.",
            cause="Google Colab SSH servers reject ssh-rsa keys.",
            suggested_fix=(
                "Use an ed25519 or ecdsa SSH key instead "
                "(for example, generate one with `ssh-keygen -t ed25519`)."
            ),
        )


def _validate_session_name(session_name: str) -> str:
    """Validate a Colab session name, rejecting empty values, leading dashes, and control chars."""
    if any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in session_name):
        raise InvalidInputError(
            summary="Colab session name contains invalid control characters.",
            suggested_fix="Provide a printable session name without control characters.",
        )
    cleaned = session_name.strip()
    if not cleaned:
        raise InvalidInputError(
            summary="Colab session name must not be empty.",
            suggested_fix="Provide a non-empty session name.",
        )
    if cleaned.startswith("-"):
        raise InvalidInputError(
            summary=f"Invalid Colab session name '{cleaned}': must not start with '-'.",
            suggested_fix="Choose a session name that does not start with a leading hyphen.",
        )
    return cleaned


class ColabCliAdapter:
    """Official `google-colab-cli` adapter implementing `ColabAdapterProtocol`."""

    def __init__(
        self,
        *,
        binary_path: Path | None = None,
        auth_mode: AuthMode = AuthMode.OAUTH2,
        colab_config_path: Path | None = None,
        min_version: str = MIN_COLAB_CLI_VERSION,
        runner: CommandRunner | None = None,
        registry: SecretRegistry | None = None,
    ) -> None:
        self._binary_path = binary_path
        self._auth_mode = auth_mode
        self._colab_config_path = colab_config_path
        self._min_version = min_version
        self._registry = registry
        self._runner: CommandRunner = (
            runner if runner is not None else SubprocessRunner(registry=registry)
        )

    def _redact(self, text: str) -> str:
        secrets = self._registry.values() if self._registry is not None else ()
        return _redact_env_flags_in_command_text(redact_secrets(text, extra_secrets=secrets))

    @staticmethod
    def _is_executable_file(path: Path) -> bool:
        return path.is_file() and os.access(path, os.X_OK)

    @staticmethod
    def _fallback_binary_candidates() -> list[Path]:
        candidates: list[Path] = []
        seen_dirs: set[Path] = set()

        def _add_dir(directory: Path) -> None:
            if directory not in seen_dirs:
                seen_dirs.add(directory)
                candidates.append(directory / "colab")

        if sys.executable:
            _add_dir(Path(sys.executable).parent)

        argv0 = sys.argv[0] if sys.argv else ""
        if argv0 and argv0 not in {"-c", "-m"}:
            argv0_path = Path(argv0)
            if os.sep in argv0 or (os.altsep is not None and os.altsep in argv0):
                _add_dir(argv0_path.parent)
                _add_dir(argv0_path.resolve().parent)

        return candidates

    def _resolve_binary(self) -> str:
        if self._binary_path is not None:
            if not self._binary_path.exists() or self._binary_path.is_dir():
                raise ColabCliMissingError(
                    summary=f"Configured `colab` binary does not exist: {self._binary_path}",
                    cause=f"Path not found: {self._binary_path}",
                )
            return str(self._binary_path)

        resolved = shutil.which("colab")
        if resolved is not None:
            return resolved

        for candidate in self._fallback_binary_candidates():
            if self._is_executable_file(candidate):
                return str(candidate)

        raise ColabCliMissingError()

    def _global_options(self) -> list[str]:
        opts: list[str] = ["--auth", self._auth_mode.value]
        if self._colab_config_path is not None:
            opts.extend(["--config", str(self._colab_config_path)])
        opts.append("--no-public-api")
        return opts

    def _build_command(self, *subcommand_args: str) -> list[str]:
        binary = self._resolve_binary()
        return [binary, *self._global_options(), *subcommand_args]

    def _parse_session_lines(self, output: str) -> list[ColabSessionInfo]:
        sessions: list[ColabSessionInfo] = []
        for line in output.splitlines():
            match = _SESSION_LINE_RE.match(line.strip())
            if match is None:
                continue
            status_val = match.group("status")
            sessions.append(
                ColabSessionInfo(
                    name=match.group("name").strip(),
                    endpoint=match.group("endpoint").strip(),
                    hardware=match.group("hardware").strip(),
                    shape=match.group("shape").strip(),
                    variant=match.group("variant").strip(),
                    status=status_val.strip() if status_val is not None else None,
                )
            )
        return sessions

    def _oauth_prompt_auth_error(self, cause: str | None) -> ColabAuthError:
        auth_cmd = (
            f"colab --auth {self._auth_mode.value} sessions"
            if self._auth_mode != AuthMode.OAUTH2
            else "colab sessions"
        )
        return ColabAuthError(
            summary=(
                "Google Colab authentication is required before provisioning "
                "(google-colab-cli prompted for an interactive OAuth authorization code)."
            ),
            cause=cause,
            suggested_fix=(
                f"Run `{auth_cmd}` directly in an interactive terminal to open the Google "
                "authorization URL and paste the authorization code (or unlock your Linux "
                "SecretService keyring), then retry `localcolab`.\n"
                f"{self.get_auth_guidance()}"
            ),
            runtime_may_be_active=False,
        )

    def _classify_error(
        self,
        result: CommandResult,
        *,
        operation: str,
        session_name: str | None = None,
        gpu: str | None = None,
    ) -> LocalColabError:
        combined = "\n".join(
            part for part in (result.stdout.strip(), result.stderr.strip()) if part
        )
        lower = combined.lower()

        if _contains_oauth_prompt(combined):
            return self._oauth_prompt_auth_error(combined or None)

        if (
            "allocation refused (precondition failed)" in lower
            or "toomanyassignmentserror" in lower
        ):
            return ColabQuotaError(
                cause=combined or None,
                runtime_may_be_active=False,
            )

        if (
            "backend rejected accelerator" in lower
            or "http 400" in lower
            or "unsupported value" in lower
        ):
            gpu_label = f" '{gpu}'" if gpu else ""
            return ColabGpuUnavailableError(
                summary=f"Requested GPU{gpu_label} is unsupported or unavailable for this account.",
                cause=combined or None,
                runtime_may_be_active=False,
            )

        if any(marker in lower for marker in _AUTH_ERROR_MARKERS):
            return ColabAuthError(
                cause=combined or None,
                suggested_fix=self.get_auth_guidance(),
                runtime_may_be_active=False,
            )

        if _HTTP_5XX_RE.search(combined) or "backend returned http 50" in lower:
            return ColabProvisioningError(
                summary="Google Colab backend returned a 5xx server error.",
                category=ErrorCategory.PROVISIONING_FAILURE,
                cause=combined or None,
                suggested_fix=(
                    "If this is your first time using Google Colab, open "
                    "https://colab.research.google.com/ in a browser to accept the Colab "
                    "Terms of Service; otherwise wait and retry as Colab may be experiencing "
                    "temporary capacity issues."
                ),
                runtime_may_be_active=False,
            )

        if "timed out" in lower or "timeoutexpired" in lower or "readtimeout" in lower:
            may_be_active = operation == "provision"
            timeout_category = (
                ErrorCategory.PROVISIONING_FAILURE
                if operation in {"provision", "sessions"}
                else ErrorCategory.RUNTIME_DISCONNECT
            )
            fix = (
                f"The Colab backend may still have completed assignment for '{session_name}'. "
                f"Run `colab sessions` to verify and `colab stop -s {session_name}` if active."
                if may_be_active and session_name
                else "Check your network connection and retry the command."
            )
            return ColabProvisioningError(
                summary=f"`colab {operation}` timed out waiting for the Colab backend.",
                category=timeout_category,
                cause=combined or None,
                suggested_fix=fix,
                runtime_may_be_active=may_be_active,
            )

        if any(marker in lower for marker in _NETWORK_ERROR_MARKERS):
            return ColabProvisioningError(
                summary=f"Network error while running `colab {operation}`.",
                category=ErrorCategory.NETWORK_ERROR,
                cause=combined or None,
                suggested_fix="Verify network connectivity, DNS, and TLS settings, then retry.",
                runtime_may_be_active=False,
            )

        if "not found" in lower and "session" in lower:
            label = f" '{session_name}'" if session_name else ""
            return ColabSessionNotFoundError(
                summary=f"Colab session{label} was not found on the backend.",
                cause=combined or None,
            )

        return ColabProvisioningError(
            summary=f"`colab {operation}` failed with exit code {result.returncode}.",
            category=ErrorCategory.INTERNAL_ERROR,
            cause=combined or None,
            suggested_fix=(
                "Inspect the error details above and run `colab sessions` to verify state."
            ),
            runtime_may_be_active=False,
        )

    def check_version(self) -> str:
        binary = self._resolve_binary()
        try:
            result = self._runner.run([binary, "version"], timeout=15.0)
        except TimeoutError as exc:
            raise ColabCliIncompatibleError(
                summary="Timed out checking `google-colab-cli` version.",
                cause=str(exc),
            ) from exc

        combined = "\n".join(
            part for part in (result.stdout.strip(), result.stderr.strip()) if part
        )
        if result.returncode != 0:
            raise ColabCliIncompatibleError(
                summary="`colab version` failed to execute.",
                cause=combined or f"Exit code {result.returncode}",
            )

        match = _VERSION_RE.search(combined)
        if match is None:
            raise ColabCliIncompatibleError(
                summary="Could not parse `google-colab-cli` version from `colab version` output.",
                cause=combined or "Empty output",
            )

        found_version_str = match.group(1)
        try:
            found_version = Version(found_version_str)
            required_version = Version(self._min_version)
        except InvalidVersion as exc:
            raise ColabCliIncompatibleError(
                summary=f"Unparseable `google-colab-cli` version '{found_version_str}'.",
                cause=str(exc),
            ) from exc

        if found_version < required_version:
            raise ColabCliIncompatibleError(
                summary=(
                    f"Installed google-colab-cli version {found_version_str} is older than "
                    f"the minimum supported version {self._min_version}."
                ),
                cause=f"Found {found_version_str} < required {self._min_version}",
            )

        return found_version_str

    def detect_and_verify(self) -> str:
        return self.check_version()

    def check_auth(self, *, timeout: float = 15.0) -> None:
        """Verify non-interactively that `google-colab-cli` has valid credentials."""
        cmd = self._build_command("sessions")
        try:
            result = self._runner.run(cmd, timeout=timeout)
        except TimeoutError as exc:
            if isinstance(exc, CommandTimeoutError):
                captured = "\n".join(
                    part for part in (exc.stdout.strip(), exc.stderr.strip()) if part
                )
                if _contains_oauth_prompt(captured):
                    raise self._oauth_prompt_auth_error(captured or str(exc)) from exc
            raise ColabProvisioningError(
                summary="Timed out checking Google Colab authentication via `colab sessions`.",
                category=ErrorCategory.PROVISIONING_FAILURE,
                cause=str(exc),
                suggested_fix=(
                    "Run `colab sessions` directly in an interactive terminal to verify "
                    "authentication and network connectivity, then retry."
                ),
                runtime_may_be_active=False,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(result, operation="sessions")

    def get_auth_guidance(self) -> str:
        return (
            "Authenticate using the official `google-colab-cli` flows:\n"
            "1. OAuth2 (default, `--auth oauth2`): Triggered automatically by `colab` on the "
            "first authenticated API call and cached in your OS keyring (on Linux, ensure your "
            "SecretService keyring is unlocked). Sign out locally with `colab logout`.\n"
            "2. Application Default Credentials (`--auth adc`): Run:\n"
            "   gcloud auth application-default login "
            "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
            "https://www.googleapis.com/auth/userinfo.email,"
            "https://www.googleapis.com/auth/colaboratory\n"
            "Note: `colab auth` authenticates the remote VM for GCP services, not your local "
            "Colab CLI sign-in."
        )

    def get_auth_summary(self) -> tuple[str, str | None]:
        """Return `(auth_mode, optional_account_identifier)` without reading secrets."""
        return (self._auth_mode.value, None)

    def login(self, *, interactive: bool = True, timeout: float = 300.0) -> str:
        """Start official Google authentication (`oauth2` or `adc`) without exposing tokens."""
        if self._auth_mode == AuthMode.ADC:
            gcloud_bin = shutil.which("gcloud")
            if not gcloud_bin:
                raise ColabAuthError(
                    summary="`gcloud` was not found on PATH for `--auth adc` login.",
                    suggested_fix=self.get_auth_guidance(),
                    runtime_may_be_active=False,
                )
            cmd = [
                gcloud_bin,
                "auth",
                "application-default",
                "login",
                "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
                "https://www.googleapis.com/auth/userinfo.email,"
                "https://www.googleapis.com/auth/colaboratory",
            ]
            if interactive and isinstance(self._runner, SubprocessRunner):
                try:
                    rc = self._runner.run_interactive(cmd, timeout=timeout)
                except TimeoutError as exc:
                    raise ColabAuthError(
                        summary="Timed out waiting for `gcloud auth application-default login`.",
                        cause=self._redact(str(exc)),
                        suggested_fix=self.get_auth_guidance(),
                        runtime_may_be_active=False,
                    ) from exc
                if rc != 0:
                    raise ColabAuthError(
                        summary=f"`gcloud auth application-default login` exited with code {rc}.",
                        suggested_fix=self.get_auth_guidance(),
                        runtime_may_be_active=False,
                    )
            else:
                try:
                    result = self._runner.run(cmd, timeout=timeout)
                except TimeoutError as exc:
                    raise ColabAuthError(
                        summary="Timed out waiting for `gcloud auth application-default login`.",
                        cause=self._redact(str(exc)),
                        suggested_fix=self.get_auth_guidance(),
                        runtime_may_be_active=False,
                    ) from exc
                if result.returncode != 0:
                    combined = "\n".join(
                        part for part in (result.stdout.strip(), result.stderr.strip()) if part
                    )
                    raise ColabAuthError(
                        summary=(
                            "`gcloud auth application-default login` failed with exit code "
                            f"{result.returncode}."
                        ),
                        cause=self._redact(combined) or None,
                        suggested_fix=self.get_auth_guidance(),
                        runtime_may_be_active=False,
                    )
            return "Authenticated via Google Application Default Credentials (--auth adc)."

        cmd = self._build_command("sessions")
        if interactive and isinstance(self._runner, SubprocessRunner):
            try:
                rc = self._runner.run_interactive(cmd, timeout=timeout)
            except TimeoutError as exc:
                raise ColabAuthError(
                    summary="Timed out waiting for official `colab` OAuth2 login.",
                    cause=self._redact(str(exc)),
                    suggested_fix=self.get_auth_guidance(),
                    runtime_may_be_active=False,
                ) from exc
            if rc != 0:
                raise ColabAuthError(
                    summary=f"Google Colab OAuth2 login failed with exit code {rc}.",
                    suggested_fix=self.get_auth_guidance(),
                    runtime_may_be_active=False,
                )
        else:
            try:
                result = self._runner.run(cmd, timeout=timeout)
            except TimeoutError as exc:
                raise ColabAuthError(
                    summary="Timed out waiting for official `colab` OAuth2 login.",
                    cause=self._redact(str(exc)),
                    suggested_fix=self.get_auth_guidance(),
                    runtime_may_be_active=False,
                ) from exc
            if result.returncode != 0:
                raise self._classify_error(result, operation="sessions")

        return (
            "Authenticated with Google Colab (--auth oauth2). Credentials stay in your OS keyring "
            "(run `logout` first if you need to switch Google accounts)."
        )

    def logout(self, *, timeout: float = 30.0) -> str:
        """Sign out the current Google account via the official CLI mechanism."""
        if self._auth_mode == AuthMode.ADC:
            gcloud_bin = shutil.which("gcloud")
            if not gcloud_bin:
                raise ColabAuthError(
                    summary="`gcloud` was not found on PATH for `--auth adc` sign-out.",
                    suggested_fix="Run `gcloud auth application-default revoke` manually.",
                    runtime_may_be_active=False,
                )
            cmd = [gcloud_bin, "auth", "application-default", "revoke", "--quiet"]
            try:
                result = self._runner.run(cmd, timeout=timeout)
            except TimeoutError as exc:
                raise ColabAuthError(
                    summary="Timed out revoking Google Application Default Credentials.",
                    cause=self._redact(str(exc)),
                    suggested_fix="Run `gcloud auth application-default revoke` manually.",
                    runtime_may_be_active=False,
                ) from exc
            if result.returncode != 0:
                combined = "\n".join(
                    part for part in (result.stdout.strip(), result.stderr.strip()) if part
                )
                raise ColabAuthError(
                    summary=(
                        "`gcloud auth application-default revoke` failed with exit code "
                        f"{result.returncode}."
                    ),
                    cause=self._redact(combined) or None,
                    suggested_fix="Run `gcloud auth application-default revoke` manually.",
                    runtime_may_be_active=False,
                )
            return "Signed out of Google Application Default Credentials (--auth adc)."

        cmd = self._build_command("logout")
        try:
            result = self._runner.run(cmd, timeout=timeout)
        except TimeoutError as exc:
            raise ColabAuthError(
                summary="Timed out running `colab logout`.",
                cause=self._redact(str(exc)),
                suggested_fix="Run `colab logout` directly in a terminal.",
                runtime_may_be_active=False,
            ) from exc
        if result.returncode != 0:
            raise self._classify_error(result, operation="logout")
        return "Signed out of Google Colab (cleared local OAuth2 credentials via `colab logout`)."

    def normalize_gpu(self, gpu: str) -> str:
        normalized = gpu.strip().upper()
        if normalized not in SUPPORTED_GPUS:
            raise ColabGpuUnavailableError(
                summary=f"Unsupported GPU '{gpu}'.",
                cause=f"Supported GPUs are: {', '.join(SUPPORTED_GPUS)}.",
                runtime_may_be_active=False,
            )
        return normalized

    def provision(
        self,
        session_name: str,
        gpu: str | None = None,
        *,
        high_mem: bool = False,
        timeout: float = 180.0,
    ) -> ColabSessionInfo:
        cleaned_name = _validate_session_name(session_name)

        subcommand: list[str] = ["new", "-s", cleaned_name]
        normalized_gpu: str | None = None
        if gpu is not None:
            normalized_gpu = self.normalize_gpu(gpu)
            subcommand.extend(["--gpu", normalized_gpu])
        if high_mem:
            subcommand.append("--high-mem")

        cmd = self._build_command(*subcommand)
        try:
            result = self._runner.run(cmd, timeout=timeout)
        except TimeoutError as exc:
            if isinstance(exc, CommandTimeoutError):
                captured = "\n".join(
                    part for part in (exc.stdout.strip(), exc.stderr.strip()) if part
                )
                if _contains_oauth_prompt(captured):
                    raise self._oauth_prompt_auth_error(captured or str(exc)) from exc
            raise ColabProvisioningError(
                summary=f"Provisioning Colab session '{cleaned_name}' timed out after {timeout}s.",
                category=ErrorCategory.PROVISIONING_FAILURE,
                cause=str(exc),
                suggested_fix=(
                    f"The Colab backend may still have completed assignment. "
                    f"Run `colab sessions` to verify and `colab stop -s {cleaned_name}` if active."
                ),
                runtime_may_be_active=True,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(
                result,
                operation="provision",
                session_name=cleaned_name,
                gpu=normalized_gpu,
            )

        try:
            info = self.get_status(cleaned_name)
            if info is None:
                for candidate in self.list_sessions():
                    if candidate.name == cleaned_name:
                        info = candidate
                        break
        except LocalColabError as exc:
            exc.runtime_may_be_active = True
            raise

        if info is None:
            raise ColabProvisioningError(
                summary=(
                    f"Session '{cleaned_name}' was provisioned, "
                    "but its metadata could not be retrieved."
                ),
                suggested_fix=(
                    f"Run `colab sessions` to inspect '{cleaned_name}' or "
                    f"`colab stop -s {cleaned_name}` to release it."
                ),
                runtime_may_be_active=True,
            )

        return info

    def list_sessions(self) -> list[ColabSessionInfo]:
        cmd = self._build_command("sessions")
        try:
            result = self._runner.run(cmd, timeout=30.0)
        except TimeoutError as exc:
            if isinstance(exc, CommandTimeoutError):
                captured = "\n".join(
                    part for part in (exc.stdout.strip(), exc.stderr.strip()) if part
                )
                if _contains_oauth_prompt(captured):
                    raise self._oauth_prompt_auth_error(captured or str(exc)) from exc
            raise ColabProvisioningError(
                summary="Timed out listing Colab sessions.",
                category=ErrorCategory.PROVISIONING_FAILURE,
                cause=str(exc),
                suggested_fix="Check your network connection and retry `colab sessions`.",
                runtime_may_be_active=False,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(result, operation="sessions")

        return self._parse_session_lines(result.stdout)

    def get_status(self, session_name: str) -> ColabSessionInfo | None:
        cleaned_name = _validate_session_name(session_name)
        cmd = self._build_command("status", "-s", cleaned_name)
        try:
            result = self._runner.run(cmd, timeout=30.0)
        except TimeoutError as exc:
            if isinstance(exc, CommandTimeoutError):
                captured = "\n".join(
                    part for part in (exc.stdout.strip(), exc.stderr.strip()) if part
                )
                if _contains_oauth_prompt(captured):
                    raise self._oauth_prompt_auth_error(captured or str(exc)) from exc
            raise ColabProvisioningError(
                summary=f"Timed out checking status for Colab session '{cleaned_name}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=str(exc),
                suggested_fix=f"Retry `colab status -s {cleaned_name}`.",
                runtime_may_be_active=False,
            ) from exc

        combined = "\n".join(
            part for part in (result.stdout.strip(), result.stderr.strip()) if part
        )
        if result.returncode != 0:
            lower = combined.lower()
            if "not found" in lower and "session" in lower:
                return None
            raise self._classify_error(result, operation="status", session_name=cleaned_name)

        parsed = self._parse_session_lines(result.stdout)
        for item in parsed:
            if item.name == cleaned_name:
                return item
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
        cleaned_name = _validate_session_name(session_name)
        if (code is None) == (file_path is None):
            raise InvalidInputError(
                summary="Provide exactly one of `code` or `file_path` to `exec_code`.",
                suggested_fix=(
                    "Pass either `code` (stdin) or `file_path` (`-f`), not both or neither."
                ),
            )

        subcommand: list[str] = [
            "exec",
            "-s",
            cleaned_name,
            "--timeout",
            _format_timeout_arg(timeout),
        ]
        if env:
            for key, value in env.items():
                subcommand.extend(["--env", f"{key}={value}"])
        if file_path is not None:
            subcommand.extend(["-f", str(file_path)])

        cmd = self._build_command(*subcommand)
        runner_timeout = timeout + 15.0 if timeout > 0 else None
        try:
            result = self._runner.run(cmd, input_text=code, timeout=runner_timeout)
        except TimeoutError as exc:
            raise ColabProvisioningError(
                summary=f"Timed out executing code on Colab session '{cleaned_name}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=self._redact(str(exc)),
                suggested_fix=(
                    "Increase the timeout or check session health with `localcolab status`."
                ),
                runtime_may_be_active=True,
            ) from exc

        return ExecResult(
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def exec_ssh_command(
        self,
        session_name: str,
        command: Sequence[str],
        *,
        identity: Path | None = None,
        force: bool = False,
        timeout: float = 60.0,
    ) -> ExecResult:
        cleaned_name = _validate_session_name(session_name)
        if not command:
            raise InvalidInputError(
                summary="SSH command must not be empty.",
                suggested_fix="Provide at least one command argument to execute over SSH.",
            )
        if identity is not None:
            _validate_ssh_identity(identity)

        subcommand: list[str] = ["ssh", "-s", cleaned_name]
        if identity is not None:
            subcommand.extend(["-i", str(identity)])
        if force:
            subcommand.append("--force")
        subcommand.append("--")
        subcommand.extend(command)

        cmd = self._build_command(*subcommand)
        try:
            result = self._runner.run(cmd, timeout=timeout)
        except TimeoutError as exc:
            raise ColabProvisioningError(
                summary=f"Timed out executing SSH command on Colab session '{cleaned_name}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=str(exc),
                suggested_fix="Check session health with `localcolab status` and retry.",
                runtime_may_be_active=True,
            ) from exc

        return ExecResult(
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def upload_file(
        self,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout: float = 300.0,
    ) -> None:
        cleaned_name = _validate_session_name(session_name)
        cmd = self._build_command("upload", "-s", cleaned_name, "--", str(local_path), remote_path)
        try:
            result = self._runner.run(cmd, timeout=timeout)
        except TimeoutError as exc:
            raise ColabProvisioningError(
                summary=f"Timed out uploading '{local_path}' to '{remote_path}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=str(exc),
                suggested_fix="Check network stability and retry the upload.",
                runtime_may_be_active=True,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(result, operation="upload", session_name=cleaned_name)

    def download_file(
        self,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        timeout: float = 300.0,
    ) -> None:
        cleaned_name = _validate_session_name(session_name)
        cmd = self._build_command(
            "download", "-s", cleaned_name, "--", remote_path, str(local_path)
        )
        try:
            result = self._runner.run(cmd, timeout=timeout)
        except TimeoutError as exc:
            raise ColabProvisioningError(
                summary=f"Timed out downloading '{remote_path}' to '{local_path}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=str(exc),
                suggested_fix="Check network stability and retry the download.",
                runtime_may_be_active=True,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(result, operation="download", session_name=cleaned_name)

    def list_files(self, session_name: str, remote_path: str = "content") -> list[str]:
        cleaned_name = _validate_session_name(session_name)
        cmd = self._build_command("ls", "-s", cleaned_name, "--", remote_path)
        try:
            result = self._runner.run(cmd, timeout=30.0)
        except TimeoutError as exc:
            raise ColabProvisioningError(
                summary=f"Timed out listing files at '{remote_path}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=str(exc),
                suggested_fix="Check session health with `localcolab status` and retry.",
                runtime_may_be_active=True,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(result, operation="ls", session_name=cleaned_name)

        return [line.strip() for line in result.stdout.splitlines() if line.strip()]

    def remove_file(self, session_name: str, remote_path: str) -> None:
        cleaned_name = _validate_session_name(session_name)
        cmd = self._build_command("rm", "-s", cleaned_name, "--", remote_path)
        try:
            result = self._runner.run(cmd, timeout=30.0)
        except TimeoutError as exc:
            raise ColabProvisioningError(
                summary=f"Timed out removing remote path '{remote_path}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=str(exc),
                suggested_fix="Check session health with `localcolab status` and retry.",
                runtime_may_be_active=True,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(result, operation="rm", session_name=cleaned_name)

    def build_ssh_proxy_command(
        self,
        session_name: str,
        *,
        identity: Path | None = None,
        force: bool = False,
    ) -> list[str]:
        cleaned_name = _validate_session_name(session_name)
        if identity is not None:
            _validate_ssh_identity(identity)

        subcommand: list[str] = ["ssh", "--proxy-mode", "-s", cleaned_name]
        if identity is not None:
            subcommand.extend(["-i", str(identity)])
        if force:
            subcommand.append("--force")
        return self._build_command(*subcommand)

    def stop_session(
        self,
        session_name: str,
        *,
        endpoint: str | None = None,
    ) -> StopResult:
        cleaned_name = _validate_session_name(session_name)
        # LocalColab MUST NEVER pass `--all` to `colab stop`.
        cmd = self._build_command("stop", "-s", cleaned_name)
        try:
            result = self._runner.run(cmd, timeout=60.0)
        except TimeoutError as exc:
            return StopResult(
                session_name=cleaned_name,
                confirmed=False,
                message=f"Timed out running `colab stop -s {cleaned_name}`: {exc}",
                still_active_on_backend=True,
            )

        stop_output = "\n".join(
            part for part in (result.stdout.strip(), result.stderr.strip()) if part
        )

        # Confirm removal via `colab status` and `colab sessions`.
        try:
            status_info = self.get_status(cleaned_name)
        except LocalColabError as exc:
            return StopResult(
                session_name=cleaned_name,
                confirmed=False,
                message=(
                    f"Could not verify session '{cleaned_name}' status after stop: {exc.summary}"
                ),
                still_active_on_backend=True,
            )

        if status_info is not None:
            return StopResult(
                session_name=cleaned_name,
                confirmed=False,
                message=(
                    f"Session '{cleaned_name}' is still reported active by `colab status` "
                    f"after `colab stop`."
                ),
                still_active_on_backend=True,
            )

        try:
            active_sessions = self.list_sessions()
        except LocalColabError as exc:
            return StopResult(
                session_name=cleaned_name,
                confirmed=False,
                message=(
                    f"Could not verify session '{cleaned_name}' removal via `colab sessions`: "
                    f"{exc.summary}"
                ),
                still_active_on_backend=True,
            )

        still_listed = any(
            s.name == cleaned_name or (endpoint is not None and s.endpoint == endpoint)
            for s in active_sessions
        )
        if still_listed:
            return StopResult(
                session_name=cleaned_name,
                confirmed=False,
                message=(
                    f"Session '{cleaned_name}' is still listed by `colab sessions` "
                    f"after `colab stop`."
                ),
                still_active_on_backend=True,
            )

        if result.returncode != 0 and "not found" not in stop_output.lower():
            return StopResult(
                session_name=cleaned_name,
                confirmed=True,
                message=(
                    f"`colab stop` exited with {result.returncode} ({stop_output}), "
                    f"but backend verification confirmed session '{cleaned_name}' "
                    "is no longer active."
                ),
                still_active_on_backend=False,
            )

        return StopResult(
            session_name=cleaned_name,
            confirmed=True,
            message=f"Session '{cleaned_name}' stopped and confirmed removed from Colab backend.",
            still_active_on_backend=False,
        )

    def mount_drive(
        self,
        session_name: str,
        mount_path: str = "/content/drive",
        *,
        timeout: float = 600.0,
    ) -> None:
        cleaned_name = _validate_session_name(session_name)
        cmd = self._build_command("drivemount", "-s", cleaned_name, "--", mount_path)
        try:
            result = self._runner.run(cmd, timeout=timeout)
        except TimeoutError as exc:
            raise ColabProvisioningError(
                summary=f"Timed out mounting Google Drive at '{mount_path}' on '{cleaned_name}'.",
                category=ErrorCategory.RUNTIME_DISCONNECT,
                cause=str(exc),
                suggested_fix=(
                    "Complete the Google Drive authorization prompt or skip Drive upload; "
                    "Google Drive is optional."
                ),
                runtime_may_be_active=True,
            ) from exc

        if result.returncode != 0:
            raise self._classify_error(result, operation="drivemount", session_name=cleaned_name)
