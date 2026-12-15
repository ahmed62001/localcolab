"""Contract tests enforcing Phase 5 architectural, security, release, and doc boundaries."""

from __future__ import annotations

import ast
import os
import re
import stat
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from localcolab.agent_bundle import build_agent_bundle
from localcolab.cli import _parse_build_transfer_mode, app
from localcolab.models import AuthMode, SessionRecord, SessionStatus, StopResult
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_BUILD_RELEASES,
    PINNED_LLAMA_CPP_COMMIT,
    AgentMetricsPayload,
    BuildProfile,
    BuildTransferMode,
    IdleWarningEvent,
    MetricQuality,
    MetricValue,
    PinnedBuildRelease,
    ReleaseDownloadResult,
    RemoteLogEntry,
    RestartDiff,
    RuntimeTelemetrySnapshot,
    StatusSnapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src" / "localcolab"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_FORBIDDEN_TOOLS_RE = re.compile(r"\b(?:pkill|ngrok|cloudflared)\b", re.IGNORECASE)
_CURL_PIPE_SH_RE = re.compile(r"(?:curl|wget)[^\n|]*\|[^\n]*(?:sh|bash)\b", re.IGNORECASE)

_HF_SECRET_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_LC_KEY_SECRET_RE = re.compile(r"\blc_sk_[A-Za-z0-9_-]{8,}\b")
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_ALLOWED_SYNTHETIC_PROBE_KEYS = frozenset(
    {
        "lc_sk_invalid_readiness_probe_0000",
        "lc_sk_invalid_readiness_probe_9999",
    }
)
_ALLOWED_AGENT_LOCALCOLAB_IMPORTS = frozenset(
    {
        "localcolab",
        "localcolab.errors",
        "localcolab.models",
        "localcolab.protocol",
    }
)


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        parts: list[str] = [node.func.attr]
        cur = node.func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def test_monitoring_module_exists_and_isolated_from_subprocess_and_colab_cli() -> None:
    """`src/localcolab/monitoring.py` exists and never imports `subprocess`/`colab_cli` or execs."""
    monitoring_path = SRC_DIR / "monitoring.py"
    assert monitoring_path.is_file()

    tree = ast.parse(monitoring_path.read_text(encoding="utf-8"), filename=str(monitoring_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top != "subprocess", "monitoring.py must not import subprocess"
                assert alias.name not in {"colab_cli", "localcolab.colab_cli"}, (
                    f"monitoring.py must not import {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod.split(".")[0] != "subprocess", "monitoring.py must not import subprocess"
            assert mod not in {"colab_cli", "localcolab.colab_cli"}, (
                f"monitoring.py must not import from {mod}"
            )
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            assert not name.startswith(("subprocess.", "os.system", "os.popen")), (
                f"monitoring.py must not invoke process execution helper {name}"
            )
            assert not re.match(r"^os\.(?:exec|spawn)", name), (
                f"monitoring.py must not invoke process execution helper {name}"
            )


def test_agent_metrics_module_zipapp_safe_and_included_in_bundle(tmp_path: Path) -> None:
    """`agent/metrics.py` exists, is zipapp-safe, and imports cleanly inside the `.pyz` bundle."""
    metrics_path = SRC_DIR / "agent" / "metrics.py"
    assert metrics_path.is_file()

    tree = ast.parse(metrics_path.read_text(encoding="utf-8"), filename=str(metrics_path))
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    for mod in imported_modules:
        if mod == "localcolab" or mod.startswith("localcolab."):
            is_safe = mod in _ALLOWED_AGENT_LOCALCOLAB_IMPORTS or mod.startswith(
                "localcolab.agent."
            )
            assert is_safe, f"agent/metrics.py imports non-zipapp-safe module {mod!r}"

    bundle_path, manifest = build_agent_bundle(tmp_path / "bundle_out")
    assert "localcolab/agent/metrics.py" in manifest.files
    with zipfile.ZipFile(bundle_path, "r") as zf:
        assert "localcolab/agent/metrics.py" in set(zf.namelist())

    isolated_cwd = tmp_path / "isolated_cwd"
    isolated_cwd.mkdir(parents=True, exist_ok=True)
    clean_env = {"PATH": os.environ.get("PATH", "")}
    repo_src = str((REPO_ROOT / "src").resolve())
    repo_root_str = str(REPO_ROOT.resolve())
    probe_code = (
        "import sys; "
        "bundle, repo_src, repo_root = sys.argv[1], sys.argv[2], sys.argv[3]; "
        "sys.path = [bundle] + ["
        "p for p in sys.path if p and not p.startswith(repo_src) and p != repo_root"
        "]; "
        "import localcolab.agent.metrics as am; "
        "assert am.__file__ and am.__file__.startswith(bundle), am.__file__; "
        "print('AGENT_METRICS_BUNDLE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(bundle_path.resolve()), repo_src, repo_root_str],
        cwd=isolated_cwd,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "AGENT_METRICS_BUNDLE_OK" in proc.stdout


def test_phase5_models_enforce_extra_forbid_and_reject_secret_fields() -> None:
    """All Phase 5 Pydantic models set `extra='forbid'` and reject secret fields."""
    now = datetime.now(UTC)
    model_samples: list[tuple[type, dict[str, object]]] = [
        (
            PinnedBuildRelease,
            {
                "build_id": "llama-v1.1.1-sm75-cuda13.0-1579b025",
                "url": "https://github.com/org/repo/releases/download/v1.1.1/build.tar.gz",
                "archive_filename": "build.tar.gz",
                "archive_sha256": "a" * 64,
                "archive_size_bytes": 1234,
                "binary_sha256": "b" * 64,
                "profile": BuildProfile(
                    gpu_name="Tesla T4",
                    gpu_compute_capability="7.5",
                    cuda_arch="75",
                    cuda_version="13.0",
                    driver_version="580.82.07",
                ).model_dump(),
            },
        ),
        (
            ReleaseDownloadResult,
            {
                "build_id": "llama-v1.1.1-sm75-cuda13.0-1579b025",
                "url": "https://github.com/org/repo/releases/download/v1.1.1/build.tar.gz",
                "archive_sha256": "a" * 64,
                "archive_size_bytes": 1234,
            },
        ),
        (
            MetricValue,
            {
                "value": 42,
                "unit": "MiB",
                "quality": MetricQuality.MEASURED,
            },
        ),
        (
            AgentMetricsPayload,
            {
                "captured_at": now,
            },
        ),
        (
            RemoteLogEntry,
            {
                "source": "agent",
                "message": "ok",
            },
        ),
        (
            RuntimeTelemetrySnapshot,
            {
                "session_id": "sess-p5",
                "captured_at": now,
            },
        ),
        (
            StatusSnapshot,
            {
                "has_active_session": False,
                "session_state": "idle",
            },
        ),
        (
            RestartDiff,
            {
                "previous_session_id": "sess-prev",
                "previous_status": "ready",
            },
        ),
        (
            IdleWarningEvent,
            {
                "idle_seconds": 900.0,
                "warning_count": 1,
                "warned_at": now,
                "message": "idle warning",
            },
        ),
        (
            SessionRecord,
            {
                "session_id": "sess-p5",
                "colab_session_name": "localcolab-p5",
                "model_input": "org/model",
                "auth_mode": AuthMode.OAUTH2,
                "status": SessionStatus.READY,
                "created_at": now,
                "updated_at": now,
            },
        ),
        (
            StopResult,
            {
                "session_name": "localcolab-p5",
                "confirmed": True,
                "message": "stopped",
            },
        ),
    ]

    for model_cls, valid_payload in model_samples:
        assert model_cls.model_config.get("extra") == "forbid", (
            f"{model_cls.__name__} must enforce extra='forbid'"
        )
        instance = model_cls.model_validate(valid_payload)
        assert instance is not None

        for secret_field in ("api_key", "hf_token", "control_secret", "unexpected_extra"):
            with pytest.raises(ValidationError):
                model_cls.model_validate({**valid_payload, secret_field: "forbidden-secret"})


def test_pinned_build_releases_use_https_and_64hex_hashes_and_no_moving_branches() -> None:
    """`PINNED_BUILD_RELEASES` enforces pinned `https://` release URLs and 64-hex SHA-256."""
    assert len(PINNED_BUILD_RELEASES) >= 1
    for release in PINNED_BUILD_RELEASES:
        assert release.url.startswith("https://"), f"Release URL must use https://: {release.url}"
        lowered_url = release.url.lower()
        for moving in ("/main/", "/master/", "/latest/", "/head/", "refs/heads/"):
            assert moving not in lowered_url, (
                f"Pinned release URL must not use moving branch/ref {moving!r}: {release.url}"
            )
        assert _HEX64_RE.fullmatch(release.archive_sha256)
        assert _HEX64_RE.fullmatch(release.binary_sha256)
        assert release.archive_size_bytes > 0
        assert release.profile.build_profile_version == BUILD_PROFILE_VERSION
        assert _HEX40_RE.fullmatch(release.profile.llama_cpp_commit)
        assert release.profile.llama_cpp_commit == PINNED_LLAMA_CPP_COMMIT
        meta = release.to_cache_metadata()
        assert meta.smoke_test_passed is True
        assert meta.archive_sha256 == release.archive_sha256
        assert meta.binary_sha256 == release.binary_sha256


def test_install_sh_contract_and_syntax() -> None:
    """`install.sh` is executable, passes `bash -n`, avoids unsafe patterns, supports uv/pipx."""
    install_sh = REPO_ROOT / "install.sh"
    assert install_sh.is_file()
    mode = install_sh.stat().st_mode
    assert mode & stat.S_IXUSR, "install.sh must be executable"

    syntax = subprocess.run(
        ["bash", "-n", str(install_sh)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    text = install_sh.read_text(encoding="utf-8")
    assert _CURL_PIPE_SH_RE.search(text) is None, "install.sh must not contain curl|sh"
    assert "0.0.0.0" not in text
    assert _FORBIDDEN_TOOLS_RE.search(text) is None
    assert "uv" in text
    assert "pipx" in text
    assert "--allow-root" in text
    assert "Refusing to run as root" in text


def test_required_docs_exist_and_readme_audit_passes() -> None:
    """Required Phase 5 docs exist, README passes claims/disclaimer audit, flags match CLI."""
    required_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "docs" / "architecture.md",
        REPO_ROOT / "docs" / "security.md",
        REPO_ROOT / "docs" / "troubleshooting.md",
        REPO_ROOT / "docs" / "development.md",
        REPO_ROOT / "docs" / "release-checklist.md",
    ]
    for path in required_paths:
        assert path.is_file(), f"Missing required Phase 5 document: {path.relative_to(REPO_ROOT)}"
        assert path.read_text(encoding="utf-8").strip(), f"Empty doc: {path.relative_to(REPO_ROOT)}"

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_lower = readme_text.lower()

    # Required notices & installation sections
    assert "independent open-source project" in readme_lower
    assert "not** an official google product" in readme_lower or (
        "not an official google product" in readme_lower
    )
    assert "mit license" in readme_lower
    assert "google colab terms of service" in readme_lower
    assert "personal interactive" in readme_lower
    assert "./install.sh" in readme_text
    assert "uv tool install" in readme_text
    assert "pipx install" in readme_text

    # Must NOT claim public API access, guaranteed GPU availability, or official Google endorsement
    assert "does **not** claim public api access" in readme_lower
    assert "does **not** guarantee google colab gpu availability" in readme_lower
    assert "nor is it affiliated with or endorsed by google" in readme_lower
    for forbidden_claim in (
        "official google product",
        "endorsed by google",
        "guaranteed gpu availability",
        "claims public api access",
    ):
        for line in readme_lower.splitlines():
            if forbidden_claim in line:
                assert "not" in line or "does **not**" in line or "nor" in line, (
                    f"Forbidden positive claim {forbidden_claim!r} in README line: {line}"
                )

    # Verify CLI `--build-transfer` option values match what README.md documents
    assert "--build-transfer <auto|github-release|ssh-upload>" in readme_text
    cli_runner = CliRunner()
    help_res = cli_runner.invoke(app, ["run", "--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "--build-transfer" in help_res.output
    for documented_val in ("auto", "github-release", "ssh-upload"):
        assert documented_val in help_res.output
        parsed = _parse_build_transfer_mode(documented_val)
        assert isinstance(parsed, BuildTransferMode)


def test_zero_committed_secrets_in_source_docs_and_scripts() -> None:
    """Zero committed `lc_sk_...`, `hf_...`, or PEM private keys in src, docs, or scripts."""
    scan_paths: list[Path] = [
        *sorted((REPO_ROOT / "src").rglob("*.py")),
        *sorted((REPO_ROOT / "docs").rglob("*.md")),
        REPO_ROOT / "install.sh",
        REPO_ROOT / "README.md",
        REPO_ROOT / "CHANGELOG.md",
    ]
    for path in scan_paths:
        assert path.is_file(), f"Missing path for secret scan: {path}"
        text = path.read_text(encoding="utf-8")
        assert _HF_SECRET_RE.search(text) is None, (
            f"Potential HF token committed in {path.relative_to(REPO_ROOT)}"
        )
        assert _PRIVATE_KEY_RE.search(text) is None, (
            f"Private key block committed in {path.relative_to(REPO_ROOT)}"
        )
        for match in _LC_KEY_SECRET_RE.finditer(text):
            token = match.group(0)
            if path.resolve() == (SRC_DIR / "readiness.py").resolve():
                assert token in _ALLOWED_SYNTHETIC_PROBE_KEYS, (
                    f"Unexpected lc_sk_ token in readiness.py: {token}"
                )
            else:
                raise AssertionError(
                    f"Potential lc_sk_ secret committed in {path.relative_to(REPO_ROOT)}: {token}"
                )
