"""Batch 8 security regression tests for LC-M13 (deps/installer) and LC-M14 (docs)."""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

from localcolab.protocol import PINNED_BUILD_RELEASES

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_uv_lock_versions(lock_path: Path) -> dict[str, str]:
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    versions: dict[str, str] = {}
    for pkg in data.get("package", []):
        name = pkg.get("name")
        version = pkg.get("version")
        if isinstance(name, str) and isinstance(version, str):
            versions[name.lower()] = version
    return versions


def test_pyproject_has_upper_bounds_and_install_sh_uses_locked(tmp_path: Path) -> None:
    """LC-M13: pyproject.toml pins upper bounds and install.sh pins uv installs to uv.lock."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock_versions = _load_uv_lock_versions(REPO_ROOT / "uv.lock")

    build_reqs = pyproject["build-system"]["requires"]
    runtime_reqs = pyproject["project"]["dependencies"]
    dev_reqs = pyproject["dependency-groups"]["dev"]

    all_specs = [*build_reqs, *runtime_reqs, *dev_reqs]
    assert len(build_reqs) >= 1
    assert len(runtime_reqs) >= 7
    assert len(dev_reqs) >= 3

    for raw_spec in all_specs:
        req = Requirement(raw_spec)
        operators = {spec.operator for spec in req.specifier}
        assert ">=" in operators, f"Missing lower bound in {raw_spec!r}"
        assert "<" in operators or "<=" in operators, f"Missing upper bound in {raw_spec!r}"
        locked_ver = lock_versions.get(req.name.lower())
        if locked_ver is not None:
            assert req.specifier.contains(Version(locked_ver), prereleases=True), (
                f"{raw_spec!r} excludes uv.lock version {locked_ver}"
            )

    install_sh = REPO_ROOT / "install.sh"
    syntax = subprocess.run(["bash", "-n", str(install_sh)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    dry_local = subprocess.run(
        [str(install_sh), "--method", "uv", "--dry-run", "--from", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_local.returncode == 0, dry_local.stderr
    assert "uv export --frozen" in dry_local.stdout
    assert "--constraints" in dry_local.stdout

    dry_remote = subprocess.run(
        [str(install_sh), "--method", "uv", "--dry-run", "--from", "localcolab"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_remote.returncode == 0, dry_remote.stderr
    assert "uv export --frozen" not in dry_remote.stdout
    assert "--constraints" not in dry_remote.stdout

    # Exercise install.sh against a fake `uv` shim to verify real invocation passes constraints.
    shim_bin = tmp_path / "bin"
    shim_bin.mkdir()
    invocations_log = tmp_path / "uv_invocations.txt"
    constraints_copy = tmp_path / "captured_constraints.txt"

    fake_uv = shim_bin / "uv"
    fake_uv.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> {str(invocations_log)!r}
if [[ "$1" == "export" ]]; then
  out=""
  for ((i=1; i<=$#; i++)); do
    arg="${{!i}}"
    if [[ "$arg" == "-o" ]]; then
      next=$((i+1))
      out="${{!next}}"
    fi
  done
  printf 'cryptography==51.0.1\\n' > "$out"
  exit 0
fi
if [[ "$1" == "tool" && "$2" == "install" ]]; then
  for ((i=1; i<=$#; i++)); do
    arg="${{!i}}"
    if [[ "$arg" == "--constraints" ]]; then
      next=$((i+1))
      cp "${{!next}}" {str(constraints_copy)!r}
    fi
  done
  exit 0
fi
if [[ "$1" == "tool" && "$2" == "dir" ]]; then
  printf '%s\\n' {str(shim_bin)!r}
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    fake_localcolab = shim_bin / "localcolab"
    fake_localcolab.write_text("#!/usr/bin/env sh\necho 'localcolab 0.1.0'\n", encoding="utf-8")
    fake_localcolab.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{shim_bin}:{env.get('PATH', '')}"
    env["UV_TOOL_BIN_DIR"] = str(shim_bin)

    run_res = subprocess.run(
        [str(install_sh), "--method", "uv", "--from", str(REPO_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, run_res.stderr + "\n" + run_res.stdout
    calls = invocations_log.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("export --frozen ") for line in calls), calls
    assert any(line.startswith("tool install ") and "--constraints " in line for line in calls), (
        calls
    )
    assert "cryptography==51.0.1" in constraints_copy.read_text(encoding="utf-8")


def test_docs_match_all_pinned_releases_and_state_l4_limitation() -> None:
    """LC-M14: docs/security.md documents every pinned release and README states L4 limitation."""
    security_md = (REPO_ROOT / "docs" / "security.md").read_text(encoding="utf-8")
    readme_md = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    for release in PINNED_BUILD_RELEASES:
        assert release.build_id in security_md
        assert release.url in security_md
        assert release.archive_sha256 in security_md
        assert str(release.archive_size_bytes) in security_md
        assert release.binary_sha256 in security_md
        assert release.profile.gpu_name in security_md
        assert release.profile.gpu_compute_capability in security_md
        assert release.profile.cuda_arch in security_md
        assert release.profile.cuda_version in security_md
        assert release.profile.driver_version in security_md
        assert release.profile.glibc_version in security_md

    security_lower = security_md.lower()
    assert "not yet live-tested" in security_lower or "not been live-tested" in security_lower

    known_limitations_section = readme_md.split("## Known Limitations", maxsplit=1)[1].split(
        "\n## ", maxsplit=1
    )[0]
    limitations_lower = known_limitations_section.lower()
    assert "l4" in limitations_lower
    assert "sm89" in limitations_lower
    assert "not yet been live-tested" in limitations_lower or "not live-tested" in limitations_lower
