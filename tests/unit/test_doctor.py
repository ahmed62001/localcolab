"""Unit tests for `localcolab doctor` environment diagnostics."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from localcolab import __version__
from localcolab.cache import BuildCacheStore
from localcolab.cli import CliRuntime, app
from localcolab.config import LocalColabConfig
from localcolab.doctor import CheckStatus, format_doctor_report, run_doctor
from localcolab.errors import ColabCliIncompatibleError, ColabCliMissingError
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry
from localcolab.models import SessionRecord, SessionStatus
from localcolab.state import SessionStore

runner = CliRunner()


class _FakeAdapter:
    def __init__(self, *, version: str = "0.8.1", error: Exception | None = None) -> None:
        self._version = version
        self._error = error
        self.provision_calls = 0

    def _resolve_binary(self) -> str:
        return "/opt/uv/tools/localcolab/bin/colab"

    def check_version(self) -> str:
        if self._error is not None:
            raise self._error
        return self._version

    def detect_and_verify(self) -> str:
        return self.check_version()

    def provision(self, *args: object, **kwargs: object) -> None:
        _ = (args, kwargs)
        self.provision_calls += 1
        raise AssertionError("doctor must never provision")


def _make_doctor_env(
    tmp_path: Path,
    *,
    adapter: _FakeAdapter | None = None,
) -> tuple[LocalColabConfig, _FakeAdapter, SessionStore, BuildCacheStore, Path, SecretRegistry]:
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    os.chmod(state_dir, 0o700)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(mode=0o700)
    ssh_dir = tmp_path / "ssh"
    ssh_dir.mkdir(mode=0o700)
    (ssh_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5 user@host\n")

    cfg = LocalColabConfig.from_env(
        state_dir=state_dir,
        cache_dir=cache_dir,
        log_dir=tmp_path / "logs",
    )
    reg = SecretRegistry()
    store = SessionStore(cfg.state_dir, secret_registry=reg)
    cache_store = BuildCacheStore(cfg.cache_dir)
    adp = adapter or _FakeAdapter()
    return cfg, adp, store, cache_store, ssh_dir, reg


def test_doctor_all_pass_returns_exit_zero_and_provisions_nothing(tmp_path: Path) -> None:
    cfg, adp, store, cache_store, ssh_dir, reg = _make_doctor_env(tmp_path)
    checks = run_doctor(
        config=cfg,
        adapter=adp,  # type: ignore[arg-type]
        store=store,
        cache_store=cache_store,
        ssh_dir=ssh_dir,
        which_fn=lambda name: "/usr/bin/ssh" if name == "ssh" else None,
    )
    report, code = format_doctor_report(checks, extra_secrets=reg.values())
    assert code == 0
    assert adp.provision_calls == 0
    assert __version__ in report
    assert "0.8.1" in report
    assert "id_ed25519.pub" in report
    assert "0 cached build(s)" in report
    assert "Warnings:" not in report


def test_doctor_fails_when_colab_missing_or_old(tmp_path: Path) -> None:
    cfg, adp_missing, store, cache_store, ssh_dir, _ = _make_doctor_env(
        tmp_path,
        adapter=_FakeAdapter(error=ColabCliMissingError()),
    )
    checks_missing = run_doctor(
        config=cfg,
        adapter=adp_missing,  # type: ignore[arg-type]
        store=store,
        cache_store=cache_store,
        ssh_dir=ssh_dir,
        which_fn=lambda _: "/usr/bin/ssh",
    )
    report_missing, code_missing = format_doctor_report(checks_missing)
    assert code_missing == 1
    assert "[FAIL] colab_cli" in report_missing

    adp_old = _FakeAdapter(
        error=ColabCliIncompatibleError(summary="Installed version 0.7.0 < 0.8.1.")
    )
    checks_old = run_doctor(
        config=cfg,
        adapter=adp_old,  # type: ignore[arg-type]
        store=store,
        cache_store=cache_store,
        ssh_dir=ssh_dir,
        which_fn=lambda _: "/usr/bin/ssh",
    )
    report_old, code_old = format_doctor_report(checks_old)
    assert code_old == 1
    assert "0.7.0" in report_old


def test_doctor_fails_on_missing_ssh_or_rsa_only_key(tmp_path: Path) -> None:
    cfg, adp, store, cache_store, ssh_dir, _ = _make_doctor_env(tmp_path)
    checks_no_ssh = run_doctor(
        config=cfg,
        adapter=adp,  # type: ignore[arg-type]
        store=store,
        cache_store=cache_store,
        ssh_dir=ssh_dir,
        which_fn=lambda _: None,
    )
    report_no_ssh, code_no_ssh = format_doctor_report(checks_no_ssh)
    assert code_no_ssh == 1
    assert "[FAIL] ssh_binary" in report_no_ssh

    # Replace ed25519 key with RSA-only key.
    (ssh_dir / "id_ed25519.pub").unlink()
    (ssh_dir / "id_rsa.pub").write_text("ssh-rsa AAAAB3NzaC1yc2EA user@host\n")
    checks_rsa = run_doctor(
        config=cfg,
        adapter=adp,  # type: ignore[arg-type]
        store=store,
        cache_store=cache_store,
        ssh_dir=ssh_dir,
        which_fn=lambda _: "/usr/bin/ssh",
    )
    report_rsa, code_rsa = format_doctor_report(checks_rsa)
    assert code_rsa == 1
    assert "[FAIL] ssh_keys" in report_rsa
    assert "reject" in report_rsa.lower()
    assert "ssh-keygen -t ed25519" in report_rsa


def test_doctor_fails_on_insecure_state_dir_and_warns_on_stale_session(tmp_path: Path) -> None:
    cfg, adp, store, cache_store, ssh_dir, reg = _make_doctor_env(tmp_path)
    secret_val = "hf_super_secret_doctor_123"
    reg.register(secret_val)
    now = datetime.now(UTC)
    store.begin_provisioning(
        SessionRecord(
            session_id="sess-doc-stale",
            colab_session_name="localcolab-stale",
            model_input="org/model",
            last_error=f"leaked {secret_val}",
            status=SessionStatus.PROVISIONED,
            created_at=now,
            updated_at=now,
        )
    )

    # Critical checks pass -> exit 0, warning listed separately with status/stop remedy.
    checks_warn = run_doctor(
        config=cfg,
        adapter=adp,  # type: ignore[arg-type]
        store=store,
        cache_store=cache_store,
        ssh_dir=ssh_dir,
        which_fn=lambda _: "/usr/bin/ssh",
    )
    report_warn, code_warn = format_doctor_report(checks_warn, extra_secrets=reg.values())
    assert code_warn == 0
    assert "Warnings:" in report_warn
    assert "[WARN] session_state" in report_warn
    assert "localcolab status" in report_warn
    assert "localcolab stop" in report_warn
    assert secret_val not in report_warn

    # Now widen state_dir permissions to 0o755 -> critical FAIL (exit 1).
    os.chmod(cfg.state_dir, 0o755)
    checks_perm = run_doctor(
        config=cfg,
        adapter=adp,  # type: ignore[arg-type]
        store=store,
        cache_store=cache_store,
        ssh_dir=ssh_dir,
        which_fn=lambda _: "/usr/bin/ssh",
    )
    state_check = next(c for c in checks_perm if c.name == "state_dir")
    assert state_check.status == CheckStatus.FAIL
    _, code_perm = format_doctor_report(checks_perm)
    assert code_perm == 1


def test_doctor_cli_command_invokes_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, adp, store, cache_store, ssh_dir, reg = _make_doctor_env(tmp_path)
    rt = CliRuntime(
        config=cfg,
        registry=reg,
        logger=logging.getLogger("test-doctor-cli"),
        store=store,
        adapter=adp,  # type: ignore[arg-type]
        lifecycle=SessionLifecycle(store=store, adapter=adp),  # type: ignore[arg-type]
        cache_store=cache_store,
    )
    monkeypatch.setattr("localcolab.cli.build_runtime", lambda **kw: rt)
    monkeypatch.setattr("localcolab.doctor.Path.home", lambda: ssh_dir.parent)
    # _make_doctor_env puts keys at tmp_path/ssh, while Path.home() / ".ssh" expects .ssh
    (tmp_path / ".ssh").mkdir(exist_ok=True)
    (tmp_path / ".ssh" / "id_ed25519.pub").write_text("ssh-ed25519 AAAA user@host\n")
    monkeypatch.setattr("localcolab.doctor.shutil.which", lambda name: "/usr/bin/ssh")

    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0
    assert "LocalColab doctor:" in res.stdout
    assert "Result: PASS" in res.stdout
