"""Container entrypoint: repair mounted volume ownership and drop to localcolab."""
from __future__ import annotations

import grp
import os
import pwd
import stat
import sys
from collections.abc import Sequence
from pathlib import Path


def default_volume_dirs() -> list[Path]:
    data_dir = Path(os.environ.get("LOCALCOLAB_DATA_DIR", "/data"))
    cache_dir = Path(os.environ.get("LOCALCOLAB_CACHE_DIR", "/cache"))
    home_dir = Path(os.environ.get("HOME", "/home/localcolab"))
    colab_config = Path(
        os.environ.get(
            "COLAB_CONFIG_PATH",
            str(home_dir / ".config" / "colab-cli" / "sessions.json"),
        )
    )
    candidates = (
        data_dir,
        data_dir / "jobs",
        data_dir / "ssh",
        cache_dir,
        home_dir / ".config",
        home_dir / ".config" / "colab-cli",
        colab_config.parent,
        home_dir / ".config" / "localcolab",
    )
    seen: set[Path] = set()
    dirs: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            dirs.append(path)
    return dirs


def repair_volume_ownership(
    dirs: Sequence[Path],
    user: str = "localcolab",
    group: str = "localcolab",
) -> list[Path]:
    """Ensure volume directories and their contents are owned by user:group.

    Never deletes existing files or follows symlinks. Returns modified paths.
    """
    uid = pwd.getpwnam(user).pw_uid
    gid = grp.getgrnam(group).gr_gid
    modified: list[Path] = []
    modified_set: set[Path] = set()

    def _record(path: Path) -> None:
        if path not in modified_set:
            modified_set.add(path)
            modified.append(path)

    def _ensure_owner(path: Path) -> None:
        try:
            st = os.lstat(path)
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode):
            return
        if st.st_uid != uid or st.st_gid != gid:
            os.chown(path, uid, gid, follow_symlinks=False)
            _record(path)

    for root in dirs:
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True, mode=0o700)
        _ensure_owner(root_path)
        try:
            root_st = os.lstat(root_path)
        except OSError:
            continue
        if not stat.S_ISLNK(root_st.st_mode) and stat.S_IMODE(root_st.st_mode) != 0o700:
            os.chmod(root_path, 0o700)
            _record(root_path)

        for current_root, dirnames, filenames in os.walk(root_path, followlinks=False):
            current = Path(current_root)
            for name in dirnames:
                _ensure_owner(current / name)
            for name in filenames:
                _ensure_owner(current / name)

    return modified


def drop_privileges_and_exec(argv: list[str], user: str = "localcolab") -> None:
    if not argv:
        raise ValueError("No command provided to entrypoint.")
    if os.geteuid() == 0:
        pw = pwd.getpwnam(user)
        gid = pw.pw_gid
        uid = pw.pw_uid
        repair_volume_ownership(default_volume_dirs(), user=user, group=user)
        os.initgroups(user, gid)
        os.setgid(gid)
        os.setuid(uid)
        os.environ["HOME"] = pw.pw_dir or "/home/localcolab"
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    drop_privileges_and_exec(sys.argv[1:])
