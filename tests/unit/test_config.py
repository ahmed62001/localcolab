"""Unit tests for `localcolab.config`."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from localcolab import MIN_COLAB_CLI_VERSION
from localcolab.config import LocalColabConfig, ensure_secure_dir
from localcolab.errors import InvalidInputError
from localcolab.models import AuthMode


def test_ensure_secure_dir_creates_and_tightens_permissions(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "state"
    created = ensure_secure_dir(target)
    assert created == target
    assert target.is_dir()
    assert stat.S_IMODE(target.stat().st_mode) == 0o700

    os.chmod(target, 0o755)
    assert stat.S_IMODE(target.stat().st_mode) == 0o755

    ensure_secure_dir(target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_from_env_uses_home_defaults_when_env_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    cfg = LocalColabConfig.from_env(env={})

    assert cfg.config_dir == tmp_path / ".config" / "localcolab"
    assert cfg.state_dir == tmp_path / ".local" / "state" / "localcolab"
    assert cfg.cache_dir == tmp_path / ".cache" / "localcolab"
    assert cfg.log_dir == cfg.state_dir / "logs"
    assert cfg.log_file == cfg.state_dir / "logs" / "localcolab.log"
    assert cfg.telemetry_file == cfg.state_dir / "telemetry.json"
    assert cfg.remote_log_file == cfg.log_dir / "remote.log"
    assert cfg.auth_mode is AuthMode.OAUTH2
    assert cfg.colab_cli_path is None
    assert cfg.colab_config_path is None
    assert cfg.default_port == 8080
    assert cfg.min_colab_cli_version == MIN_COLAB_CLI_VERSION
    assert cfg.idle_warning_after_seconds == 900.0
    assert cfg.idle_warning_repeat_seconds == 900.0


def test_from_env_respects_xdg_directories(tmp_path: Path) -> None:
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "xdg_cfg"),
        "XDG_STATE_HOME": str(tmp_path / "xdg_state"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg_cache"),
    }
    cfg = LocalColabConfig.from_env(env=env)

    assert cfg.config_dir == tmp_path / "xdg_cfg" / "localcolab"
    assert cfg.state_dir == tmp_path / "xdg_state" / "localcolab"
    assert cfg.cache_dir == tmp_path / "xdg_cache" / "localcolab"
    assert cfg.log_dir == tmp_path / "xdg_state" / "localcolab" / "logs"


def test_from_env_localcolab_env_overrides_xdg(tmp_path: Path) -> None:
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "xdg_cfg"),
        "XDG_STATE_HOME": str(tmp_path / "xdg_state"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg_cache"),
        "LOCALCOLAB_CONFIG_DIR": str(tmp_path / "lc_cfg"),
        "LOCALCOLAB_STATE_DIR": str(tmp_path / "lc_state"),
        "LOCALCOLAB_CACHE_DIR": str(tmp_path / "lc_cache"),
        "LOCALCOLAB_LOG_DIR": str(tmp_path / "lc_logs"),
        "LOCALCOLAB_AUTH_MODE": "adc",
        "LOCALCOLAB_COLAB_CLI_PATH": str(tmp_path / "bin" / "colab"),
        "LOCALCOLAB_COLAB_CONFIG_PATH": str(tmp_path / "colab_config"),
        "LOCALCOLAB_DEFAULT_PORT": "9090",
    }
    cfg = LocalColabConfig.from_env(env=env)

    assert cfg.config_dir == tmp_path / "lc_cfg"
    assert cfg.state_dir == tmp_path / "lc_state"
    assert cfg.cache_dir == tmp_path / "lc_cache"
    assert cfg.log_dir == tmp_path / "lc_logs"
    assert cfg.log_file == tmp_path / "lc_logs" / "localcolab.log"
    assert cfg.auth_mode is AuthMode.ADC
    assert cfg.colab_cli_path == tmp_path / "bin" / "colab"
    assert cfg.colab_config_path == tmp_path / "colab_config"
    assert cfg.default_port == 9090


def test_from_env_explicit_overrides_take_precedence(tmp_path: Path) -> None:
    env = {
        "LOCALCOLAB_STATE_DIR": str(tmp_path / "env_state"),
        "LOCALCOLAB_AUTH_MODE": "adc",
    }
    cfg = LocalColabConfig.from_env(
        env=env,
        auth_mode=AuthMode.OAUTH2,
        state_dir=tmp_path / "explicit_state",
        config_dir=tmp_path / "explicit_cfg",
        cache_dir=tmp_path / "explicit_cache",
        log_dir=tmp_path / "explicit_logs",
        colab_cli_path=tmp_path / "explicit_colab",
        colab_config_path=tmp_path / "explicit_colab_cfg",
        default_port=18080,
    )

    assert cfg.auth_mode is AuthMode.OAUTH2
    assert cfg.state_dir == tmp_path / "explicit_state"
    assert cfg.config_dir == tmp_path / "explicit_cfg"
    assert cfg.cache_dir == tmp_path / "explicit_cache"
    assert cfg.log_dir == tmp_path / "explicit_logs"
    assert cfg.colab_cli_path == tmp_path / "explicit_colab"
    assert cfg.colab_config_path == tmp_path / "explicit_colab_cfg"
    assert cfg.default_port == 18080


def test_from_env_rejects_invalid_auth_mode_and_port() -> None:
    with pytest.raises(InvalidInputError, match="Unsupported auth mode"):
        LocalColabConfig.from_env(env={"LOCALCOLAB_AUTH_MODE": "kerberos"})

    with pytest.raises(InvalidInputError, match="out of range"):
        LocalColabConfig.from_env(env={}, default_port=70000)

    with pytest.raises(InvalidInputError, match="Invalid default port"):
        LocalColabConfig.from_env(env={"LOCALCOLAB_DEFAULT_PORT": "not-a-port"})


def test_idle_warning_config_env_overrides_and_validation(tmp_path: Path) -> None:
    cfg = LocalColabConfig.from_env(
        env={
            "LOCALCOLAB_STATE_DIR": str(tmp_path / "state"),
            "LOCALCOLAB_LOG_DIR": str(tmp_path / "logs"),
            "LOCALCOLAB_IDLE_WARNING_SECONDS": "120.5",
            "LOCALCOLAB_IDLE_REPEAT_SECONDS": "60",
        }
    )
    assert cfg.idle_warning_after_seconds == 120.5
    assert cfg.idle_warning_repeat_seconds == 60.0
    assert cfg.telemetry_file == tmp_path / "state" / "telemetry.json"
    assert cfg.remote_log_file == tmp_path / "logs" / "remote.log"

    cfg_override = LocalColabConfig.from_env(
        env={"LOCALCOLAB_IDLE_WARNING_SECONDS": "120"},
        idle_warning_after_seconds=300.0,
        idle_warning_repeat_seconds=45.0,
    )
    assert cfg_override.idle_warning_after_seconds == 300.0
    assert cfg_override.idle_warning_repeat_seconds == 45.0

    for bad_val in ("0", "-10", "not-a-number", "nan", "inf"):
        with pytest.raises(InvalidInputError):
            LocalColabConfig.from_env(env={"LOCALCOLAB_IDLE_WARNING_SECONDS": bad_val})
        with pytest.raises(InvalidInputError):
            LocalColabConfig.from_env(env={"LOCALCOLAB_IDLE_REPEAT_SECONDS": bad_val})

    with pytest.raises(InvalidInputError):
        LocalColabConfig(idle_warning_after_seconds=0)
    with pytest.raises(InvalidInputError):
        LocalColabConfig(idle_warning_repeat_seconds=-1.0)
