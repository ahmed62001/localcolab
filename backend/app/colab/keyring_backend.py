"""Owner-only persistent keyring for a headless Docker installation.

Google's CLI uses the Python keyring API. A desktop SecretService is not
available in the container, so this backend stores the OAuth token in the
persistent auth volume with strict file permissions and atomic replacement.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

try:
    from keyring.backend import KeyringBackend
except ImportError:  # pragma: no cover - allows importing storage probe without keyring installed
    class KeyringBackend:  # type: ignore[no-redef]
        pass

_PROCESS_LOCK = threading.RLock()


class TokenStorageError(RuntimeError):
    """Raised when the persistent keyring storage cannot be read or written."""


def check_token_storage_writable(home_dir: Path | None = None) -> tuple[bool, str | None]:
    target_dir = (home_dir or Path(os.environ.get("HOME", "/home/localcolab"))) / ".config" / "localcolab"
    temp_name: str | None = None
    try:
        target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, temp_name = tempfile.mkstemp(prefix=".probe-", dir=target_dir)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(b"ok")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
                temp_name = None
        keyring_file = target_dir / "keyring.json"
        if keyring_file.exists():
            with keyring_file.open("rb") as handle:
                handle.read(1)
        return True, None
    except OSError:
        if temp_name:
            try:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
            except OSError:
                pass
        return False, f"token storage is not writable: {target_dir}"


class PersistentFileKeyring(KeyringBackend):
    priority = 1

    def __init__(self) -> None:
        home = Path(os.environ.get("HOME", "/home/localcolab"))
        self.path = home / ".config" / "localcolab" / "keyring.json"
        self.lock_path = self.path.with_suffix(".lock")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.path.parent.chmod(0o700)
            if self.path.exists():
                self.path.chmod(0o600)
        except OSError as exc:
            raise TokenStorageError(f"token storage is not writable: {self.path.parent}") from exc

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with _PROCESS_LOCK:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            except OSError as exc:
                raise TokenStorageError(f"token storage is not writable: {self.path.parent}") from exc
            if fcntl is None:
                yield
                return
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            except OSError as exc:
                raise TokenStorageError(f"token storage is not writable: {self.path.parent}") from exc
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            except OSError as exc:
                raise TokenStorageError(f"token storage is not writable: {self.path.parent}") from exc
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                finally:
                    os.close(fd)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text("utf-8"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
        except OSError as exc:
            raise TokenStorageError(f"token storage is not writable: {self.path.parent}") from exc

    def get_password(self, service: str, username: str) -> str | None:
        with self._locked():
            value = self._read().get(service, {}).get(username)
            return value if isinstance(value, str) else None

    def set_password(self, service: str, username: str, password: str) -> None:
        with self._locked():
            data = self._read()
            data.setdefault(service, {})[username] = password
            self._write_mapping(data)

    def delete_password(self, service: str, username: str) -> None:
        with self._locked():
            data = self._read()
            if service in data and username in data[service]:
                del data[service][username]
                if not data[service]:
                    del data[service]
                try:
                    if data:
                        self._write_mapping(data)
                    elif self.path.exists():
                        self.path.unlink()
                except TokenStorageError:
                    raise
                except OSError as exc:
                    raise TokenStorageError(f"token storage is not writable: {self.path.parent}") from exc

    def _write_mapping(self, data: dict[str, Any]) -> None:
        temp_name: str | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd, temp_name = tempfile.mkstemp(prefix=".keyring-", dir=self.path.parent)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_name, 0o600)
            os.replace(temp_name, self.path)
            temp_name = None
            self.path.chmod(0o600)
        except OSError as exc:
            raise TokenStorageError(f"token storage is not writable: {self.path.parent}") from exc
        finally:
            if temp_name and os.path.exists(temp_name):
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
