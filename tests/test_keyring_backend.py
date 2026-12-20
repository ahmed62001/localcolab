import importlib
import sys
import types


def test_persistent_file_keyring_round_trip_and_permissions(tmp_path, monkeypatch):
    fake_package = types.ModuleType("keyring")
    fake_backend = types.ModuleType("keyring.backend")
    class KeyringBackend:
        pass
    fake_backend.KeyringBackend = KeyringBackend
    fake_package.backend = fake_backend
    monkeypatch.setitem(sys.modules, "keyring", fake_package)
    monkeypatch.setitem(sys.modules, "keyring.backend", fake_backend)
    monkeypatch.setenv("HOME", str(tmp_path))

    sys.modules.pop("app.colab.keyring_backend", None)
    module = importlib.import_module("app.colab.keyring_backend")
    try:
        keyring = module.PersistentFileKeyring()
        keyring.set_password("google-colab-cli", "oauth_token", "mock-token")
        assert keyring.get_password("google-colab-cli", "oauth_token") == "mock-token"
        assert keyring.path.exists()
        assert keyring.path.stat().st_mode & 0o777 == 0o600
        assert keyring.path.parent.stat().st_mode & 0o777 == 0o700
        keyring.delete_password("google-colab-cli", "oauth_token")
        assert keyring.get_password("google-colab-cli", "oauth_token") is None
    finally:
        sys.modules.pop("app.colab.keyring_backend", None)
