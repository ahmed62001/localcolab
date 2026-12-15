"""Unit tests for install method detection and `localcolab update`."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab.cli import app
from localcolab.errors import LocalColabError
from localcolab.updater import REPO_GIT_URL, InstallMethod, detect_install_method, run_update

runner = CliRunner()


def test_detect_install_method_branches(tmp_path: Path) -> None:
    # 1. uv tool by path and by uv-receipt.toml marker
    assert (
        detect_install_method(
            executable="/home/kali/.local/share/uv/tools/localcolab/bin/python",
            prefix="/home/kali/.local/share/uv/tools/localcolab",
            base_prefix="/usr",
        )
        == InstallMethod.UV_TOOL
    )
    uv_prefix = tmp_path / "custom-uv-env"
    uv_prefix.mkdir()
    (uv_prefix / "uv-receipt.toml").write_text("name = 'localcolab'\n", encoding="utf-8")
    assert (
        detect_install_method(
            executable=uv_prefix / "bin" / "python",
            prefix=uv_prefix,
            base_prefix="/usr",
        )
        == InstallMethod.UV_TOOL
    )

    # 2. pipx by path and by pipx_metadata.json marker
    assert (
        detect_install_method(
            executable="/home/kali/.local/pipx/venvs/localcolab/bin/python",
            prefix="/home/kali/.local/pipx/venvs/localcolab",
            base_prefix="/usr",
        )
        == InstallMethod.PIPX
    )
    pipx_prefix = tmp_path / "custom-pipx-env"
    pipx_prefix.mkdir()
    (pipx_prefix / "pipx_metadata.json").write_text("{}", encoding="utf-8")
    assert (
        detect_install_method(
            executable=pipx_prefix / "bin" / "python",
            prefix=pipx_prefix,
            base_prefix="/usr",
        )
        == InstallMethod.PIPX
    )

    # 3. generic pip virtualenv
    assert (
        detect_install_method(
            executable="/home/kali/proj/.venv/bin/python",
            prefix="/home/kali/proj/.venv",
            base_prefix="/usr",
        )
        == InstallMethod.PIP_VENV
    )

    # 4. system python (PEP 668 EXTERNALLY-MANAGED)
    stdlib_dir = tmp_path / "stdlib"
    stdlib_dir.mkdir()
    (stdlib_dir / "EXTERNALLY-MANAGED").write_text("", encoding="utf-8")
    assert (
        detect_install_method(
            executable="/opt/py/bin/python3",
            prefix="/opt/py",
            base_prefix="/opt/py",
            stdlib_dir=stdlib_dir,
        )
        == InstallMethod.PIP_SYSTEM
    )

    # 5. unknown
    clean_stdlib = tmp_path / "clean-stdlib"
    clean_stdlib.mkdir()
    assert (
        detect_install_method(
            executable="/opt/custom/python3",
            prefix="/opt/custom",
            base_prefix="/opt/custom",
            stdlib_dir=clean_stdlib,
        )
        == InstallMethod.UNKNOWN
    )


def test_run_update_uv_tool_runs_forced_reinstall_and_prints_new_version() -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    class _ProcRes:
        def __init__(self, rc: int = 0, stdout: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = ""

    def _fake_run(cmd: list[str], **kwargs: Any) -> _ProcRes:
        calls.append((cmd, kwargs))
        if cmd[1:] == ["--version"]:
            return _ProcRes(0, "localcolab 1.2.0\n")
        return _ProcRes(0, "")

    out = io.StringIO()
    rc = run_update(
        method=InstallMethod.UV_TOOL,
        subprocess_run=_fake_run,
        which_fn=lambda name: f"/usr/local/bin/{name}",
        out=out,
    )
    assert rc == 0
    assert len(calls) == 2
    install_cmd, install_kwargs = calls[0]
    assert install_cmd == [
        "/usr/local/bin/uv",
        "tool",
        "install",
        "--force",
        "--python",
        ">=3.12",
        REPO_GIT_URL,
    ]
    assert install_kwargs["shell"] is False
    # Streaming output: capture_output must not be set on install command.
    assert "capture_output" not in install_kwargs
    assert "Updated version: localcolab 1.2.0" in out.getvalue()


def test_run_update_pipx_runs_forced_reinstall_and_handles_failure() -> None:
    calls: list[list[str]] = []

    class _ProcRes:
        def __init__(self, rc: int = 0, stdout: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = ""

    def _ok_run(cmd: list[str], **kwargs: Any) -> _ProcRes:
        assert kwargs["shell"] is False
        calls.append(cmd)
        if cmd[1:] == ["--version"]:
            return _ProcRes(0, "localcolab 1.2.0\n")
        return _ProcRes(0, "")

    out = io.StringIO()
    assert (
        run_update(
            method=InstallMethod.PIPX,
            subprocess_run=_ok_run,
            which_fn=lambda name: f"/usr/bin/{name}",
            out=out,
        )
        == 0
    )
    assert calls[0] == ["/usr/bin/pipx", "install", "--force", REPO_GIT_URL]
    assert "localcolab 1.2.0" in out.getvalue()

    def _fail_run(cmd: list[str], **kwargs: Any) -> _ProcRes:
        _ = (cmd, kwargs)
        return _ProcRes(2)

    with pytest.raises(LocalColabError, match="exit code 2"):
        run_update(
            method=InstallMethod.PIPX,
            subprocess_run=_fail_run,
            which_fn=lambda name: f"/usr/bin/{name}",
            out=io.StringIO(),
        )


@pytest.mark.parametrize(
    "method",
    [InstallMethod.PIP_VENV, InstallMethod.PIP_SYSTEM, InstallMethod.UNKNOWN],
)
def test_run_update_manual_methods_make_no_changes_and_warn_pep668(method: InstallMethod) -> None:
    calls: list[Any] = []
    out = io.StringIO()

    rc = run_update(
        method=method,
        executable="/tmp/venv/bin/python",
        subprocess_run=lambda *a, **kw: calls.append((a, kw)),
        which_fn=lambda _: None,
        out=out,
    )
    assert rc == 0
    assert calls == []
    text = out.getvalue()
    assert REPO_GIT_URL in text
    assert "--break-system-packages" not in text
    if method == InstallMethod.PIP_VENV:
        assert "/tmp/venv/bin/python -m pip install --upgrade --force-reinstall" in text
    else:
        assert "PEP 668" in text
        assert "uv tool install" in text
        assert "pipx install" in text


def test_update_cli_command_invokes_run_update(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "localcolab.updater.detect_install_method",
        lambda **kw: InstallMethod.PIP_SYSTEM,
    )
    res = runner.invoke(app, ["update"])
    assert res.exit_code == 0
    assert "PEP 668" in res.stdout
    assert "--break-system-packages" not in res.stdout
