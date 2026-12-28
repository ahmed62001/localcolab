from __future__ import annotations

import asyncio
import importlib.metadata
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.colab.cli as cli_module
import app.tunnel.ssh as ssh_module
from app.colab.auth import AuthManager
from app.colab.cli import CLIVersionError, ColabCLI, CommandResult, SUPPORTED_CLI_RANGE, parse_cli_version
from app.core.events import EventBus
from app.core.state import StateStore
from app.main import app
from app.services.session_manager import SessionError, SessionManager, _is_auth_error_output


class _VersionedCLI:
    def __init__(self, version: str | None, *, available: bool = True, results: list[CommandResult] | None = None):
        self.binary = "colab-mock"
        self.config_path = Path("/tmp/mock-sessions.json")
        self._version = version
        self._available = available
        self._results = list(results or [])
        self.calls: list[tuple] = []

    def available(self) -> bool:
        return self._available

    def _argv(self, *args: str) -> list[str]:
        return [self.binary, "--config", str(self.config_path), *args]

    def _env(self) -> dict[str, str]:
        return {}

    def version_status(self, *, allow_v1_migration: bool = False, refresh: bool = False) -> dict:
        cli = ColabCLI(binary=self.binary, config_path=self.config_path)
        cli.available = lambda: self._available  # type: ignore[method-assign]
        cli.detect_version = lambda *, refresh=False: self._version  # type: ignore[method-assign]
        return cli.version_status(allow_v1_migration=allow_v1_migration, refresh=refresh)

    def ensure_supported_version(self, *, allow_v1_migration: bool = False, refresh: bool = False) -> dict:
        st = self.version_status(allow_v1_migration=allow_v1_migration, refresh=refresh)
        if st["error"]:
            raise CLIVersionError(st["error"])
        return st

    async def run(self, *args, **kwargs) -> CommandResult:
        self.calls.append(args)
        if self._results:
            return self._results.pop(0)
        return CommandResult(0, "ok")


class _DummyTunnel:
    process = None
    is_running = False

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    async def start(self, session_name: str, *, force: bool = False, allow_v1_migration: bool = False) -> None:
        self.calls.append((session_name, {"force": force, "allow_v1_migration": allow_v1_migration}))

    async def stop(self) -> None:
        return None


def _setup_app(tmp_path: Path, monkeypatch, cli: _VersionedCLI, *, authenticated: bool = False, cli_auth_major=None, migration_enabled: bool = False):
    monkeypatch.setenv("HOME", str(tmp_path))
    store = StateStore(tmp_path / "state.json")
    store.update(
        "auth",
        {
            "authenticated": authenticated,
            "status": "authenticated" if authenticated else "signed_out",
            "cli_auth_major": cli_auth_major,
            "error": None,
        },
    )
    store.update("settings", {"cli_v1_migration_enabled": migration_enabled})
    events = EventBus()
    auth = AuthManager(cli, store, events)
    tunnel = _DummyTunnel()
    manager = SessionManager(cli, auth, tunnel, store, events)
    app.state.store = store
    app.state.events = events
    app.state.cli = cli
    app.state.auth = auth
    app.state.tunnel = tunnel
    app.state.manager = manager
    app.state.admin_token = ""
    app.state.require_ui_auth = False
    app.state.admin_sessions = {}
    return store, events, auth, tunnel, manager


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Version: 0.8.1", (0, 8, 1)),
        ("0.8.1", (0, 8, 1)),
        ("1.0.0", (1, 0, 0)),
        ("1.0.0rc1", (1, 0, 0)),
        ("0.7.9", (0, 7, 9)),
        ("2.0.0", (2, 0, 0)),
        ("not-a-version", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_cli_version(raw, expected):
    assert parse_cli_version(raw) == expected


@pytest.mark.parametrize(
    ("output", "allow_v1", "expected_supported", "expected_v1", "expected_error"),
    [
        ("Version: 0.8.1\n", False, True, False, False),
        ("Version: 0.7.9\n", False, False, False, True),
        ("Version: 1.0.0\n", False, False, True, True),
        ("Version: 1.0.0rc1\n", False, False, True, True),
        ("Version: 1.0.0\n", True, False, True, False),
        ("unknown output\n", False, False, False, True),
    ],
)
def test_colab_cli_version_status_and_guard(tmp_path, monkeypatch, output, allow_v1, expected_supported, expected_v1, expected_error):
    monkeypatch.setattr(cli_module.shutil, "which", lambda _bin: "/usr/local/bin/colab-mock")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(cli_module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda _pkg: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError("google-colab-cli")),
    )

    cli = ColabCLI(binary="colab-mock", config_path=tmp_path / "sessions.json")
    st = cli.version_status(allow_v1_migration=allow_v1)

    assert calls == [["colab-mock", "version"]]
    assert st["supported_range"] == SUPPORTED_CLI_RANGE
    assert st["supported"] is expected_supported
    assert st["is_v1_or_newer"] is expected_v1
    if expected_error:
        assert st["error"]
        assert SUPPORTED_CLI_RANGE in st["error"]
        with pytest.raises(CLIVersionError, match=re.escape(SUPPORTED_CLI_RANGE)):
            cli.ensure_supported_version(allow_v1_migration=allow_v1)
    else:
        assert st["error"] is None
        assert cli.ensure_supported_version(allow_v1_migration=allow_v1)["supported_range"] == SUPPORTED_CLI_RANGE


def test_auth_manager_v1_does_not_carry_over_08x_auth_and_never_spawns_subprocess(tmp_path, monkeypatch):
    cli = _VersionedCLI("1.0.0")
    store, events, auth, _, _ = _setup_app(
        tmp_path,
        monkeypatch,
        cli,
        authenticated=True,
        cli_auth_major=0,
        migration_enabled=False,
    )

    spawned = False

    async def fail_exec(*args, **kwargs):
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must never be spawned for 1.0.0 auth")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_exec)

    st = asyncio.run(auth.status())
    assert st["authenticated"] is False
    assert st["status"] == "migration_required"
    assert st["cli_v1_detected"] is True
    assert st["cli_v1_migration_required"] is True
    assert st["cli_v1_reauth_required"] is True
    assert SUPPORTED_CLI_RANGE in st["cli_version_error"]
    assert any("init-gcp-project" in step for step in st["cli_migration_steps"])
    assert any("colab auth" in step for step in st["cli_migration_steps"])

    with pytest.raises(CLIVersionError, match=re.escape(SUPPORTED_CLI_RANGE)):
        asyncio.run(auth.start())
    assert spawned is False

    # Even after enabling 1.0.0 mode, LocalColab must NOT silently invoke colab sessions/auth or capture codes.
    store.update("settings", {"cli_v1_migration_enabled": True})
    with pytest.raises(RuntimeError, match="colab auth"):
        asyncio.run(auth.start())
    assert spawned is False


def test_cli_v1_migration_endpoint_opt_in_disable_and_081_rejection(tmp_path, monkeypatch):
    cli_v1 = _VersionedCLI("1.0.0")
    store, _, auth, _, _ = _setup_app(
        tmp_path,
        monkeypatch,
        cli_v1,
        authenticated=True,
        cli_auth_major=0,
        migration_enabled=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    state_before = client.get("/api/state").json()
    assert state_before["cli_version"] == "1.0.0"
    assert state_before["cli_supported_range"] == SUPPORTED_CLI_RANGE
    assert state_before["auth"]["authenticated"] is False
    assert state_before["auth"]["cli_v1_migration_required"] is True

    # Explicit user confirmation enables 1.0.0 mode.
    enable_resp = client.post(
        "/api/auth/cli-v1-migration",
        headers={"X-LocalColab-Request": "1"},
        json={"enabled": True, "confirm_authenticated": True},
    )
    assert enable_resp.status_code == 200
    body = enable_resp.json()
    assert body["authenticated"] is True
    assert body["cli_v1_migration_enabled"] is True
    assert body["cli_v1_reauth_required"] is False
    assert store.get("auth", "cli_auth_major") == 1

    # Signout clears cli_auth_major and logs manual 1.0.0 account-switch reminder.
    asyncio.run(auth.signout())
    assert store.get("auth", "cli_auth_major") is None
    assert any("colab logout" in str(ev.get("message", "")) for ev in app.state.events.history)

    # Re-confirm then disable.
    client.post(
        "/api/auth/cli-v1-migration",
        headers={"X-LocalColab-Request": "1"},
        json={"enabled": True, "confirm_authenticated": True},
    )
    disable_resp = client.post(
        "/api/auth/cli-v1-migration",
        headers={"X-LocalColab-Request": "1"},
        json={"enabled": False},
    )
    assert disable_resp.status_code == 200
    assert disable_resp.json()["cli_v1_migration_enabled"] is False
    assert disable_resp.json()["authenticated"] is False

    # Reject enabling 1.0.0 migration mode when 0.8.1 is installed.
    cli_081 = _VersionedCLI("0.8.1")
    _setup_app(tmp_path, monkeypatch, cli_081, authenticated=False)
    reject_resp = client.post(
        "/api/auth/cli-v1-migration",
        headers={"X-LocalColab-Request": "1"},
        json={"enabled": True, "confirm_authenticated": True},
    )
    assert reject_resp.status_code == 400
    assert "not detected" in reject_resp.json()["detail"]


def test_session_manager_and_tunnel_enforce_v1_guard_and_short_circuit_quota_error(tmp_path, monkeypatch):
    # 1) Blocked before migration enabled.
    cli_blocked = _VersionedCLI("1.0.0")
    _, _, _, tunnel, manager = _setup_app(
        tmp_path, monkeypatch, cli_blocked, authenticated=True, cli_auth_major=0, migration_enabled=False
    )
    with pytest.raises(SessionError, match=re.escape(SUPPORTED_CLI_RANGE)):
        asyncio.run(manager.start("owner/model", "model.gguf"))
    assert cli_blocked.calls == []

    # 2) Blocked after migration enabled if user has not re-confirmed 1.0.0 auth.
    cli_unconfirmed = _VersionedCLI("1.0.0")
    _, _, _, _, manager = _setup_app(
        tmp_path, monkeypatch, cli_unconfirmed, authenticated=True, cli_auth_major=0, migration_enabled=True
    )
    with pytest.raises(SessionError, match="init-gcp-project"):
        asyncio.run(manager.start("owner/model", "model.gguf"))
    assert cli_unconfirmed.calls == []

    # 3) Allowed once explicitly confirmed; _start_tunnel_attempt forwards allow_v1_migration=True.
    cli_ok = _VersionedCLI("1.0.0", results=[CommandResult(0, "created")])
    _, _, _, tunnel_ok, manager_ok = _setup_app(
        tmp_path, monkeypatch, cli_ok, authenticated=True, cli_auth_major=1, migration_enabled=True
    )
    name, gpu = asyncio.run(manager_ok._create_gpu_session())
    assert name.startswith("localcolab-") and gpu == "A100"
    asyncio.run(manager_ok._start_tunnel_attempt(name))
    assert tunnel_ok.calls == [(name, {"force": False, "allow_v1_migration": True})]

    # 4) Quota-project / init-gcp-project failure short-circuits on the first attempt (no second GPU tier / retry).
    cli_quota = _VersionedCLI(
        "1.0.0",
        results=[CommandResult(1, "Error: GCP quota project not set; run colab init-gcp-project")],
    )
    _, _, _, _, manager_quota = _setup_app(
        tmp_path, monkeypatch, cli_quota, authenticated=True, cli_auth_major=1, migration_enabled=True
    )
    assert _is_auth_error_output("GCP quota project not set; run colab init-gcp-project") is True
    with pytest.raises(SessionError, match="quota project"):
        asyncio.run(manager_quota._create_gpu_session())
    assert len(cli_quota.calls) == 1

    # 5) SSHTunnel enforces guard before spawning ssh and captures quota errors in stderr.
    monkeypatch.setattr(ssh_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    events = EventBus()
    real_tunnel = ssh_module.SSHTunnel(cli_blocked, events)
    with pytest.raises(ssh_module.TunnelError, match=re.escape(SUPPORTED_CLI_RANGE)):
        asyncio.run(real_tunnel.start("localcolab-test", allow_v1_migration=False))

    class _FakeStderr:
        def __init__(self, lines):
            self._lines = list(lines)

        async def readline(self):
            return self._lines.pop(0) if self._lines else b""

    proc = SimpleNamespace(stderr=_FakeStderr([b"Missing GCP quota project (run colab init-gcp-project)\n"]))
    asyncio.run(real_tunnel._read_stderr(proc))
    assert real_tunnel.last_error is not None
    assert "quota project" in real_tunnel.last_error.lower()


def test_frontend_cli_v1_migration_contract():
    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "frontend" / "index.html").read_text("utf-8")
    js = (repo_root / "frontend" / "app.js").read_text("utf-8")

    for element_id in (
        "auth-cli-version-notice",
        "auth-v1-confirm",
        "auth-v1-disable",
        "settings-cli-version-notice",
        "settings-v1-confirm",
        "settings-v1-disable",
    ):
        assert f'id="{element_id}"' in html

    assert re.search(r"\sstyle\s*=", html) is None
    assert "/api/auth/cli-v1-migration" in js
    assert "renderCliVersionNotice" in js
    for forbidden in (
        "Open Google authorization page",
        "openGoogle",
        "auth-url-row",
        'id="auth-url"',
    ):
        assert forbidden not in html
        assert forbidden not in js
