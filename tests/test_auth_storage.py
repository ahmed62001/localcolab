from __future__ import annotations

import asyncio
import importlib
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.events import EventBus
from app.core.state import StateStore


def _load_keyring_module(monkeypatch, home_dir: Path):
    fake_package = types.ModuleType("keyring")
    fake_backend = types.ModuleType("keyring.backend")

    class KeyringBackend:
        pass

    fake_backend.KeyringBackend = KeyringBackend
    fake_package.backend = fake_backend
    monkeypatch.setitem(sys.modules, "keyring", fake_package)
    monkeypatch.setitem(sys.modules, "keyring.backend", fake_backend)
    monkeypatch.setenv("HOME", str(home_dir))
    sys.modules.pop("app.colab.keyring_backend", None)
    return importlib.import_module("app.colab.keyring_backend")


def test_check_token_storage_writable_permission_denied(tmp_path, monkeypatch):
    kb = _load_keyring_module(monkeypatch, tmp_path)
    try:
        def deny_mkstemp(*args, **kwargs):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(tempfile, "mkstemp", deny_mkstemp)
        writable, err = kb.check_token_storage_writable(tmp_path)
        expected_dir = tmp_path / ".config" / "localcolab"
        assert writable is False
        assert err == f"token storage is not writable: {expected_dir}"
    finally:
        sys.modules.pop("app.colab.keyring_backend", None)


def test_persistent_file_keyring_raises_on_permission_error(tmp_path, monkeypatch):
    kb = _load_keyring_module(monkeypatch, tmp_path)
    try:
        kr = kb.PersistentFileKeyring()

        def deny_mkstemp(*args, **kwargs):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(tempfile, "mkstemp", deny_mkstemp)
        with pytest.raises(kb.TokenStorageError, match="token storage is not writable:"):
            kr.set_password("google-colab-cli", "oauth_token", "secret")

        def deny_mkdir(self, *args, **kwargs):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(Path, "mkdir", deny_mkdir)
        with pytest.raises(kb.TokenStorageError, match="token storage is not writable:"):
            kb.PersistentFileKeyring()
    finally:
        sys.modules.pop("app.colab.keyring_backend", None)


def test_auth_manager_status_reports_unwritable_storage(tmp_path, monkeypatch):
    kb = _load_keyring_module(monkeypatch, tmp_path)
    try:
        sys.modules.pop("app.colab.auth", None)
        auth_mod = importlib.import_module("app.colab.auth")

        expected_err = f"token storage is not writable: {tmp_path / '.config' / 'localcolab'}"
        monkeypatch.setattr(auth_mod, "check_token_storage_writable", lambda: (False, expected_err))

        class FakeCLI:
            def available(self):
                return True

        store = StateStore(tmp_path / "state.json")
        manager = auth_mod.AuthManager(FakeCLI(), store, EventBus())
        status = asyncio.run(manager.status())
        assert status["storage_writable"] is False
        assert status["storage_error"] == expected_err
        assert status["error"] is None
    finally:
        sys.modules.pop("app.colab.auth", None)
        sys.modules.pop("app.colab.keyring_backend", None)


def test_auth_manager_start_refuses_unwritable_storage_without_subprocess(tmp_path, monkeypatch):
    kb = _load_keyring_module(monkeypatch, tmp_path)
    try:
        sys.modules.pop("app.colab.auth", None)
        auth_mod = importlib.import_module("app.colab.auth")

        expected_err = f"token storage is not writable: {tmp_path / '.config' / 'localcolab'}"
        monkeypatch.setattr(auth_mod, "check_token_storage_writable", lambda: (False, expected_err))

        spawned = False

        async def fail_exec(*args, **kwargs):
            nonlocal spawned
            spawned = True
            raise AssertionError("subprocess should not be spawned")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_exec)

        class FakeCLI:
            def available(self):
                return True

            def _argv(self, *args):
                return ["colab", *args]

            def _env(self):
                return {}

        store = StateStore(tmp_path / "state.json")
        events = EventBus()
        manager = auth_mod.AuthManager(FakeCLI(), store, events)
        with pytest.raises(RuntimeError, match="token storage is not writable:"):
            asyncio.run(manager.start())

        assert spawned is False
        assert store.get("auth", "authenticated") is False
        assert store.get("auth", "status") == "error"
        assert store.get("auth", "error") == expected_err
    finally:
        sys.modules.pop("app.colab.auth", None)
        sys.modules.pop("app.colab.keyring_backend", None)


def test_session_manager_start_refuses_unwritable_storage(tmp_path, monkeypatch):
    kb = _load_keyring_module(monkeypatch, tmp_path)
    try:
        sys.modules.pop("app.services.session_manager", None)
        sm = importlib.import_module("app.services.session_manager")

        expected_err = f"token storage is not writable: {tmp_path / '.config' / 'localcolab'}"
        monkeypatch.setattr(sm, "check_token_storage_writable", lambda: (False, expected_err))

        class FakeCLI:
            def __init__(self):
                self.calls = []

            async def run(self, *args, **kwargs):
                self.calls.append(args)
                raise AssertionError("CLI should not be called")

        cli = FakeCLI()
        store = StateStore(tmp_path / "state.json")
        store.update("auth", {"authenticated": True, "status": "authenticated"})
        manager = sm.SessionManager(cli, object(), object(), store, EventBus())

        with pytest.raises(sm.SessionError, match="token storage is not writable:"):
            asyncio.run(manager.start("owner/model", "model.gguf"))
        assert cli.calls == []
    finally:
        sys.modules.pop("app.services.session_manager", None)
        sys.modules.pop("app.colab.keyring_backend", None)


def test_repair_volume_ownership_preserves_existing_files(tmp_path, monkeypatch):
    import app.entrypoint as ep

    data_dir = tmp_path / "data"
    auth_dir = tmp_path / "home" / ".config" / "localcolab"
    data_dir.mkdir(parents=True, mode=0o755)
    auth_dir.mkdir(parents=True, mode=0o755)

    state_file = data_dir / "state.json"
    keyring_file = auth_dir / "keyring.json"
    state_file.write_text('{"auth": {"authenticated": true}}', encoding="utf-8")
    keyring_file.write_text('{"google-colab-cli": {"oauth_token": "tok"}}', encoding="utf-8")

    # Symlink outside volume must never be followed or chowned
    outside = tmp_path / "outside.txt"
    outside.write_text("do-not-touch", encoding="utf-8")
    link = data_dir / "link.txt"
    link.symlink_to(outside)

    chown_calls: list[tuple[Path, int, int, bool]] = []
    target_uid = 99999
    target_gid = 99998

    monkeypatch.setattr(ep.pwd, "getpwnam", lambda user: SimpleNamespace(pw_uid=target_uid, pw_gid=target_gid, pw_dir=str(tmp_path / "home")))
    monkeypatch.setattr(ep.grp, "getgrnam", lambda group: SimpleNamespace(gr_gid=target_gid))

    def fake_chown(path, uid, gid, follow_symlinks=True):
        chown_calls.append((Path(path), uid, gid, follow_symlinks))

    monkeypatch.setattr(os, "chown", fake_chown)

    modified = ep.repair_volume_ownership([data_dir, auth_dir])
    chowned_paths = {p for p, _, _, _ in chown_calls}

    assert data_dir in chowned_paths
    assert auth_dir in chowned_paths
    assert state_file in chowned_paths
    assert keyring_file in chowned_paths
    assert link not in chowned_paths
    assert outside not in chowned_paths
    assert all(uid == target_uid and gid == target_gid and follow is False for _, uid, gid, follow in chown_calls)
    assert data_dir in modified
    assert state_file.read_text("utf-8") == '{"auth": {"authenticated": true}}'
    assert keyring_file.read_text("utf-8") == '{"google-colab-cli": {"oauth_token": "tok"}}'
    assert data_dir.stat().st_mode & 0o777 == 0o700
    assert auth_dir.stat().st_mode & 0o777 == 0o700


def test_token_persistence_round_trip_across_instances(tmp_path, monkeypatch):
    kb = _load_keyring_module(monkeypatch, tmp_path)
    try:
        first = kb.PersistentFileKeyring()
        first.set_password("google-colab-cli", "oauth_token", "persisted-token-value")
        assert first.path == tmp_path / ".config" / "localcolab" / "keyring.json"
        assert first.path.stat().st_mode & 0o777 == 0o600
        assert first.path.parent.stat().st_mode & 0o777 == 0o700

        second = kb.PersistentFileKeyring()
        assert second.get_password("google-colab-cli", "oauth_token") == "persisted-token-value"
        writable, err = kb.check_token_storage_writable(tmp_path)
        assert writable is True
        assert err is None
    finally:
        sys.modules.pop("app.colab.keyring_backend", None)
