"""Local installation and environment diagnostics for `localcolab doctor`."""

from __future__ import annotations

import shutil
import stat
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import localcolab
from localcolab import MIN_COLAB_CLI_VERSION, __version__
from localcolab.config import LocalColabConfig
from localcolab.errors import LocalColabError
from localcolab.logging import redact_secrets, sanitize_control_chars
from localcolab.models import (
    ColabAdapterProtocol,
    SessionRecord,
    SessionStatus,
    SessionStoreProtocol,
)
from localcolab.protocol import BuildCacheStoreProtocol
from localcolab.ssh_forward import is_pid_alive


class CheckStatus(StrEnum):
    """Diagnostic status for an individual doctor check."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class DoctorCheck:
    """Result of one non-mutating environment diagnostic check."""

    name: str
    status: CheckStatus
    detail: str
    suggested_fix: str | None = None
    critical: bool = True


_ALLOWED_SSH_KEY_PREFIXES = ("ssh-ed25519", "ecdsa-sha2-")
_RSA_SSH_KEY_PREFIXES = ("ssh-rsa",)
_STALE_STATUSES = frozenset(
    {
        SessionStatus.PROVISIONING,
        SessionStatus.PROVISIONED,
        SessionStatus.CLEANUP_UNKNOWN,
    }
)


def _inspect_ssh_keys(ssh_dir: Path) -> DoctorCheck:
    if not ssh_dir.exists():
        return DoctorCheck(
            name="ssh_keys",
            status=CheckStatus.FAIL,
            detail=f"SSH directory '{ssh_dir}' does not exist.",
            suggested_fix="Generate an ed25519 SSH key with `ssh-keygen -t ed25519`.",
        )

    has_modern = False
    has_rsa = False
    modern_names: list[str] = []

    try:
        entries = sorted(ssh_dir.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        return DoctorCheck(
            name="ssh_keys",
            status=CheckStatus.FAIL,
            detail=f"Unable to inspect SSH directory '{ssh_dir}': {exc}",
            suggested_fix=(
                f"Ensure '{ssh_dir}' is readable by the current user (`chmod 700 ~/.ssh`)."
            ),
        )

    for entry in entries:
        if not entry.is_file():
            continue
        name_lower = entry.name.lower()
        if name_lower.endswith(".pub"):
            try:
                header = entry.read_text(encoding="utf-8", errors="ignore").lstrip()[:32]
            except OSError:
                continue
            if header.startswith(_ALLOWED_SSH_KEY_PREFIXES):
                has_modern = True
                modern_names.append(entry.name)
            elif header.startswith(_RSA_SSH_KEY_PREFIXES):
                has_rsa = True
        elif name_lower in {"id_ed25519", "id_ecdsa", "id_ed25519_sk", "id_ecdsa_sk"}:
            has_modern = True
            modern_names.append(entry.name)
        elif name_lower == "id_rsa":
            has_rsa = True

    if has_modern:
        shown = ", ".join(dict.fromkeys(modern_names))
        return DoctorCheck(
            name="ssh_keys",
            status=CheckStatus.PASS,
            detail=f"Found ed25519/ecdsa key(s) in {ssh_dir}: {shown}.",
        )

    if has_rsa:
        return DoctorCheck(
            name="ssh_keys",
            status=CheckStatus.FAIL,
            detail=(
                f"Only RSA SSH key(s) found in {ssh_dir}; Google Colab SSH servers reject "
                "ssh-rsa keys."
            ),
            suggested_fix="Generate an ed25519 key with `ssh-keygen -t ed25519`.",
        )

    return DoctorCheck(
        name="ssh_keys",
        status=CheckStatus.FAIL,
        detail=f"No ed25519 or ecdsa SSH keys found in {ssh_dir}.",
        suggested_fix="Generate an ed25519 key with `ssh-keygen -t ed25519`.",
    )


def _check_state_permissions(state_dir: Path) -> DoctorCheck:
    if state_dir.is_symlink():
        return DoctorCheck(
            name="state_dir",
            status=CheckStatus.FAIL,
            detail=f"State directory '{state_dir}' is a symlink (refused for security).",
            suggested_fix="Remove the symlink and let LocalColab recreate it with mode 0700.",
        )
    if not state_dir.exists():
        return DoctorCheck(
            name="state_dir",
            status=CheckStatus.PASS,
            detail=f"State directory '{state_dir}' not created yet (will be created as 0700).",
        )
    if not state_dir.is_dir():
        return DoctorCheck(
            name="state_dir",
            status=CheckStatus.FAIL,
            detail=f"State path '{state_dir}' is not a directory.",
            suggested_fix=f"Remove '{state_dir}' so LocalColab can create a secure directory.",
        )
    mode = stat.S_IMODE(state_dir.stat().st_mode)
    if mode & 0o077:
        return DoctorCheck(
            name="state_dir",
            status=CheckStatus.FAIL,
            detail=(
                f"State directory '{state_dir}' has overly permissive mode {oct(mode)} "
                "(expected 0o700)."
            ),
            suggested_fix=f"Restrict permissions with `chmod 700 {state_dir}`.",
        )
    return DoctorCheck(
        name="state_dir",
        status=CheckStatus.PASS,
        detail=f"State directory '{state_dir}' permissions OK ({oct(mode)}).",
    )


def _check_session_state(store: SessionStoreProtocol) -> DoctorCheck:
    try:
        active: SessionRecord | None = store.get_active()
    except Exception as exc:
        return DoctorCheck(
            name="session_state",
            status=CheckStatus.WARN,
            detail=f"Stored session state could not be read: {exc}",
            suggested_fix="Check `localcolab status` and `colab sessions`.",
            critical=False,
        )

    if active is None:
        return DoctorCheck(
            name="session_state",
            status=CheckStatus.PASS,
            detail="No active or stale local session recorded.",
            critical=False,
        )

    is_stale_pid = (
        active.status == SessionStatus.READY
        and active.local_process_pid is not None
        and not is_pid_alive(active.local_process_pid)
    )
    if active.status in _STALE_STATUSES or is_stale_pid:
        return DoctorCheck(
            name="session_state",
            status=CheckStatus.WARN,
            detail=(
                f"Stale/incomplete session '{active.session_id}' "
                f"({active.colab_session_name}, status={active.status.value}) may still hold "
                "a Colab runtime."
            ),
            suggested_fix=(
                "Run `localcolab status` to inspect, then `localcolab stop` to release it."
            ),
            critical=False,
        )

    return DoctorCheck(
        name="session_state",
        status=CheckStatus.PASS,
        detail=(
            f"Active session '{active.session_id}' ({active.colab_session_name}, "
            f"status={active.status.value})."
        ),
        critical=False,
    )


def _resolve_colab_binary(adapter: ColabAdapterProtocol) -> str | None:
    resolver = getattr(adapter, "_resolve_binary", None)
    if callable(resolver):
        return str(resolver())
    return None


def run_doctor(
    *,
    config: LocalColabConfig,
    adapter: ColabAdapterProtocol,
    store: SessionStoreProtocol,
    cache_store: BuildCacheStoreProtocol,
    ssh_dir: Path | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> list[DoctorCheck]:
    """Run non-mutating environment checks (provisions nothing, prints no secrets)."""
    checks: list[DoctorCheck] = []

    install_loc = Path(localcolab.__file__).resolve().parent
    py_ok = sys.version_info >= (3, 12)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    checks.append(
        DoctorCheck(
            name="localcolab",
            status=CheckStatus.PASS if py_ok else CheckStatus.FAIL,
            detail=f"localcolab {__version__} at {install_loc} (Python {py_ver})",
            suggested_fix=None if py_ok else "Install LocalColab with Python >= 3.12.",
        )
    )

    try:
        colab_bin = _resolve_colab_binary(adapter)
        colab_ver = adapter.check_version()
        loc_text = f" ({colab_bin})" if colab_bin else ""
        checks.append(
            DoctorCheck(
                name="colab_cli",
                status=CheckStatus.PASS,
                detail=f"colab {colab_ver}{loc_text} (>= {MIN_COLAB_CLI_VERSION}).",
            )
        )
    except LocalColabError as exc:
        checks.append(
            DoctorCheck(
                name="colab_cli",
                status=CheckStatus.FAIL,
                detail=exc.summary,
                suggested_fix=exc.suggested_fix,
            )
        )

    ssh_bin = which_fn("ssh")
    if ssh_bin:
        checks.append(
            DoctorCheck(
                name="ssh_binary",
                status=CheckStatus.PASS,
                detail=f"OpenSSH client found at {ssh_bin}.",
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="ssh_binary",
                status=CheckStatus.FAIL,
                detail="OpenSSH `ssh` executable was not found on PATH.",
                suggested_fix="Install OpenSSH client (e.g. `sudo apt install openssh-client`).",
            )
        )

    checks.append(_inspect_ssh_keys(ssh_dir or (Path.home() / ".ssh")))
    checks.append(_check_state_permissions(config.state_dir))
    checks.append(_check_session_state(store))

    if config.cache_dir.is_symlink():
        checks.append(
            DoctorCheck(
                name="cache_dir",
                status=CheckStatus.FAIL,
                detail=f"Cache directory '{config.cache_dir}' is a symlink.",
                suggested_fix=(
                    "Remove the symlink so LocalColab can manage a secure cache directory."
                ),
            )
        )
    else:
        try:
            builds = cache_store.list_builds()
            total_mib = sum(b.archive_size_bytes for b in builds) / (1024 * 1024)
            checks.append(
                DoctorCheck(
                    name="cache_dir",
                    status=CheckStatus.PASS,
                    detail=(
                        f"Cache directory '{config.cache_dir}': {len(builds)} cached build(s) "
                        f"({total_mib:.1f} MiB)."
                    ),
                    critical=False,
                )
            )
        except Exception as exc:
            checks.append(
                DoctorCheck(
                    name="cache_dir",
                    status=CheckStatus.WARN,
                    detail=f"Cache directory '{config.cache_dir}' inspection warning: {exc}",
                    suggested_fix="Run `localcolab cache verify` to inspect cached builds.",
                    critical=False,
                )
            )

    return checks


def format_doctor_report(
    checks: Sequence[DoctorCheck],
    *,
    extra_secrets: Sequence[str] = (),
) -> tuple[str, int]:
    """Format doctor checks and warnings; return `(report_text, exit_code)`."""
    critical_or_ok = [c for c in checks if c.status != CheckStatus.WARN]
    warnings = [c for c in checks if c.status == CheckStatus.WARN]
    any_failed = any(c.status == CheckStatus.FAIL for c in checks)

    lines: list[str] = ["LocalColab doctor:"]
    for item in critical_or_ok:
        detail = sanitize_control_chars(redact_secrets(item.detail, extra_secrets=extra_secrets))
        lines.append(f"  [{item.status.value}] {item.name}: {detail}")
        if item.status == CheckStatus.FAIL and item.suggested_fix:
            fix = sanitize_control_chars(
                redact_secrets(item.suggested_fix, extra_secrets=extra_secrets)
            )
            lines.append(f"         Fix: {fix}")

    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for item in warnings:
            detail = sanitize_control_chars(
                redact_secrets(item.detail, extra_secrets=extra_secrets)
            )
            lines.append(f"  [WARN] {item.name}: {detail}")
            if item.suggested_fix:
                fix = sanitize_control_chars(
                    redact_secrets(item.suggested_fix, extra_secrets=extra_secrets)
                )
                lines.append(f"         Fix: {fix}")

    lines.append("")
    if any_failed:
        lines.append("Result: FAIL (one or more critical checks failed).")
        return ("\n".join(lines), 1)
    if warnings:
        lines.append("Result: PASS (with warnings).")
    else:
        lines.append("Result: PASS (all checks passed).")
    return ("\n".join(lines), 0)
