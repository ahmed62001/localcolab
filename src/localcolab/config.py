"""Configuration and secure XDG path resolution for LocalColab."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from localcolab import MIN_COLAB_CLI_VERSION
from localcolab.errors import InvalidInputError
from localcolab.models import AuthMode

APP_DIR_NAME = "localcolab"


def ensure_secure_dir(path: Path) -> Path:
    """Create a directory if needed and enforce owner-only `0o700` permissions."""
    for candidate in (path, *path.parents):
        if candidate.is_symlink():
            raise InvalidInputError(
                summary=f"Refusing symlinked secure directory: {candidate}.",
                suggested_fix="Remove the symlink and retry.",
            )
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise InvalidInputError(
            summary=f"Secure directory path is invalid or a symlink: {path}.",
            suggested_fix="Remove the conflicting path and retry.",
        )
    os.chmod(path, 0o700)
    return path


def _resolve_dir(
    env: Mapping[str, str],
    *,
    override: Path | str | None,
    specific_env: str,
    xdg_env: str,
    fallback_parts: tuple[str, ...],
) -> Path:
    if override is not None:
        return Path(override).expanduser()

    specific_val = env.get(specific_env, "").strip()
    if specific_val:
        return Path(specific_val).expanduser()

    xdg_val = env.get(xdg_env, "").strip()
    if xdg_val:
        return Path(xdg_val).expanduser() / APP_DIR_NAME

    return Path.home().joinpath(*fallback_parts, APP_DIR_NAME)


def _default_config_dir() -> Path:
    return _resolve_dir(
        os.environ,
        override=None,
        specific_env="LOCALCOLAB_CONFIG_DIR",
        xdg_env="XDG_CONFIG_HOME",
        fallback_parts=(".config",),
    )


def _default_state_dir() -> Path:
    return _resolve_dir(
        os.environ,
        override=None,
        specific_env="LOCALCOLAB_STATE_DIR",
        xdg_env="XDG_STATE_HOME",
        fallback_parts=(".local", "state"),
    )


def _default_cache_dir() -> Path:
    return _resolve_dir(
        os.environ,
        override=None,
        specific_env="LOCALCOLAB_CACHE_DIR",
        xdg_env="XDG_CACHE_HOME",
        fallback_parts=(".cache",),
    )


def _parse_auth_mode(raw: AuthMode | str) -> AuthMode:
    if isinstance(raw, AuthMode):
        return raw
    normalized = raw.strip().lower()
    try:
        return AuthMode(normalized)
    except ValueError as exc:
        allowed = ", ".join(mode.value for mode in AuthMode)
        raise InvalidInputError(
            f"Unsupported auth mode: {raw!r}.",
            cause=str(exc),
            suggested_fix=f"Use one of the supported auth modes: {allowed}.",
        ) from exc


def _parse_port(raw: int | str) -> int:
    try:
        port = int(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(
            f"Invalid default port: {raw!r}.",
            cause=str(exc),
            suggested_fix="Provide an integer TCP port between 1 and 65535.",
        ) from exc
    if not (1 <= port <= 65535):
        raise InvalidInputError(
            f"Default port out of range: {port}.",
            suggested_fix="Provide an integer TCP port between 1 and 65535.",
        )
    return port


def _parse_positive_seconds(
    raw: float | int | str,
    *,
    setting_name: str,
    env_name: str,
) -> float:
    if isinstance(raw, bool):
        raise InvalidInputError(
            f"Invalid {setting_name}: {raw!r}.",
            suggested_fix=f"Set {env_name} to a positive number of seconds (> 0).",
        )
    try:
        seconds = float(raw)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(
            f"Invalid {setting_name}: {raw!r}.",
            cause=str(exc),
            suggested_fix=f"Set {env_name} to a positive number of seconds (> 0).",
        ) from exc
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise InvalidInputError(
            f"{setting_name} must be > 0 (got {raw!r}).",
            suggested_fix=f"Set {env_name} to a positive number of seconds (> 0).",
        )
    return seconds


class LocalColabConfig(BaseModel):
    """Runtime configuration for LocalColab paths, auth mode, and CLI settings."""

    model_config = ConfigDict(extra="forbid")

    config_dir: Path = Field(default_factory=_default_config_dir)
    state_dir: Path = Field(default_factory=_default_state_dir)
    cache_dir: Path = Field(default_factory=_default_cache_dir)
    log_dir: Path = Field(default_factory=lambda: _default_state_dir() / "logs")
    auth_mode: AuthMode = AuthMode.OAUTH2
    colab_cli_path: Path | None = None
    colab_config_path: Path | None = None
    default_port: int = 8080
    min_colab_cli_version: str = MIN_COLAB_CLI_VERSION
    idle_warning_after_seconds: float = 900.0
    idle_warning_repeat_seconds: float = 900.0

    @field_validator("idle_warning_after_seconds", mode="before")
    @classmethod
    def _validate_idle_warning_after_seconds(cls, value: Any) -> float:
        return _parse_positive_seconds(
            value,
            setting_name="idle_warning_after_seconds",
            env_name="LOCALCOLAB_IDLE_WARNING_SECONDS",
        )

    @field_validator("idle_warning_repeat_seconds", mode="before")
    @classmethod
    def _validate_idle_warning_repeat_seconds(cls, value: Any) -> float:
        return _parse_positive_seconds(
            value,
            setting_name="idle_warning_repeat_seconds",
            env_name="LOCALCOLAB_IDLE_REPEAT_SECONDS",
        )

    @model_validator(mode="before")
    @classmethod
    def _default_log_dir_from_state_dir(cls, data: Any) -> Any:
        if isinstance(data, dict) and "log_dir" not in data:
            if "state_dir" in data and data["state_dir"] is not None:
                data = dict(data)
                data["log_dir"] = Path(data["state_dir"]) / "logs"
            else:
                env_log_dir = os.environ.get("LOCALCOLAB_LOG_DIR", "").strip()
                if env_log_dir:
                    data = dict(data)
                    data["log_dir"] = Path(env_log_dir).expanduser()
        return data

    @classmethod
    def from_env(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        auth_mode: AuthMode | str | None = None,
        colab_cli_path: Path | str | None = None,
        colab_config_path: Path | str | None = None,
        state_dir: Path | str | None = None,
        config_dir: Path | str | None = None,
        cache_dir: Path | str | None = None,
        log_dir: Path | str | None = None,
        default_port: int | None = None,
        idle_warning_after_seconds: float | None = None,
        idle_warning_repeat_seconds: float | None = None,
    ) -> LocalColabConfig:
        """Build configuration from environment variables with optional explicit overrides."""
        source = os.environ if env is None else env

        resolved_config_dir = _resolve_dir(
            source,
            override=config_dir,
            specific_env="LOCALCOLAB_CONFIG_DIR",
            xdg_env="XDG_CONFIG_HOME",
            fallback_parts=(".config",),
        )
        resolved_state_dir = _resolve_dir(
            source,
            override=state_dir,
            specific_env="LOCALCOLAB_STATE_DIR",
            xdg_env="XDG_STATE_HOME",
            fallback_parts=(".local", "state"),
        )
        resolved_cache_dir = _resolve_dir(
            source,
            override=cache_dir,
            specific_env="LOCALCOLAB_CACHE_DIR",
            xdg_env="XDG_CACHE_HOME",
            fallback_parts=(".cache",),
        )

        if log_dir is not None:
            resolved_log_dir = Path(log_dir).expanduser()
        else:
            env_log_dir = source.get("LOCALCOLAB_LOG_DIR", "").strip()
            resolved_log_dir = (
                Path(env_log_dir).expanduser() if env_log_dir else resolved_state_dir / "logs"
            )

        if auth_mode is not None:
            resolved_auth_mode = _parse_auth_mode(auth_mode)
        else:
            env_auth_mode = source.get("LOCALCOLAB_AUTH_MODE", "").strip()
            resolved_auth_mode = (
                _parse_auth_mode(env_auth_mode) if env_auth_mode else AuthMode.OAUTH2
            )

        if colab_cli_path is not None:
            resolved_cli_path: Path | None = Path(colab_cli_path).expanduser()
        else:
            env_cli_path = source.get("LOCALCOLAB_COLAB_CLI_PATH", "").strip()
            resolved_cli_path = Path(env_cli_path).expanduser() if env_cli_path else None

        if colab_config_path is not None:
            resolved_colab_config_path: Path | None = Path(colab_config_path).expanduser()
        else:
            env_colab_config = source.get("LOCALCOLAB_COLAB_CONFIG_PATH", "").strip()
            resolved_colab_config_path = (
                Path(env_colab_config).expanduser() if env_colab_config else None
            )

        if default_port is not None:
            resolved_port = _parse_port(default_port)
        else:
            env_port = source.get("LOCALCOLAB_DEFAULT_PORT", "").strip()
            resolved_port = _parse_port(env_port) if env_port else 8080

        if idle_warning_after_seconds is not None:
            resolved_idle_after = _parse_positive_seconds(
                idle_warning_after_seconds,
                setting_name="idle_warning_after_seconds",
                env_name="LOCALCOLAB_IDLE_WARNING_SECONDS",
            )
        else:
            env_idle_after = source.get("LOCALCOLAB_IDLE_WARNING_SECONDS", "").strip()
            resolved_idle_after = (
                _parse_positive_seconds(
                    env_idle_after,
                    setting_name="idle_warning_after_seconds",
                    env_name="LOCALCOLAB_IDLE_WARNING_SECONDS",
                )
                if env_idle_after
                else 900.0
            )

        if idle_warning_repeat_seconds is not None:
            resolved_idle_repeat = _parse_positive_seconds(
                idle_warning_repeat_seconds,
                setting_name="idle_warning_repeat_seconds",
                env_name="LOCALCOLAB_IDLE_REPEAT_SECONDS",
            )
        else:
            env_idle_repeat = source.get("LOCALCOLAB_IDLE_REPEAT_SECONDS", "").strip()
            resolved_idle_repeat = (
                _parse_positive_seconds(
                    env_idle_repeat,
                    setting_name="idle_warning_repeat_seconds",
                    env_name="LOCALCOLAB_IDLE_REPEAT_SECONDS",
                )
                if env_idle_repeat
                else 900.0
            )

        return cls(
            config_dir=resolved_config_dir,
            state_dir=resolved_state_dir,
            cache_dir=resolved_cache_dir,
            log_dir=resolved_log_dir,
            auth_mode=resolved_auth_mode,
            colab_cli_path=resolved_cli_path,
            colab_config_path=resolved_colab_config_path,
            default_port=resolved_port,
            idle_warning_after_seconds=resolved_idle_after,
            idle_warning_repeat_seconds=resolved_idle_repeat,
        )

    @property
    def log_file(self) -> Path:
        """Return the primary LocalColab rotating log file path."""
        return self.log_dir / "localcolab.log"

    @property
    def telemetry_file(self) -> Path:
        """Return the persisted runtime telemetry snapshot file path."""
        return self.state_dir / "telemetry.json"

    @property
    def remote_log_file(self) -> Path:
        """Return the persisted remote Agent/`llama-server` log file path."""
        return self.log_dir / "remote.log"
