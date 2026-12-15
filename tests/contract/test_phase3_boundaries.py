"""Contract tests enforcing Phase 3 architectural, security, schema, and bundle boundaries."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from localcolab.agent_bundle import build_agent_bundle
from localcolab.models import SessionRecord
from localcolab.protocol import DownloadFileSpec, ModelDownloadManifest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src" / "localcolab"

_FORBIDDEN_TOOLS_RE = re.compile(r"\b(?:pkill|ngrok|cloudflared)\b", re.IGNORECASE)
_FORBIDDEN_COOKIE_OR_CRED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "browser cookie extraction library",
        re.compile(r"\b(?:browser_cookie3|browsercookie|rookiepy|pycookiecheat)\b", re.IGNORECASE),
    ),
    (
        "cookie jar / browser cookie extraction",
        re.compile(r"\b(?:http\.cookiejar|CookieJar|MozillaCookieJar|document\.cookie)\b"),
    ),
    (
        "Google auth cookie names",
        re.compile(r"\b(?:SAPISID|__Secure-1PSID|__Secure-3PSID|SIDCC|HSID|APISID)\b"),
    ),
    (
        "browser credential/cookie SQLite stores",
        re.compile(r"(?:Login Data|Web Data|cookies\.sqlite)"),
    ),
    (
        "interactive password prompt",
        re.compile(r"\bgetpass\b"),
    ),
    (
        "Google password collection",
        re.compile(r"\bgoogle[_-]?password\b", re.IGNORECASE),
    ),
)


def _iter_all_src_files() -> list[Path]:
    files = sorted(SRC_DIR.rglob("*.py"))
    assert files, f"Expected Python source files under {SRC_DIR}"
    return files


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


def test_zero_shell_true_anywhere_in_all_src() -> None:
    """No call anywhere in `src/localcolab/**/*.py` may pass `shell=True`."""
    for path in _iter_all_src_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell":
                        is_true = isinstance(kw.value, ast.Constant) and kw.value.value is True
                        assert not is_true, (
                            f"{path.relative_to(REPO_ROOT)} contains forbidden shell=True call"
                        )


def test_zero_wildcard_bind_address_anywhere_in_all_src() -> None:
    """No file under `src/localcolab/**/*.py` may bind or reference `0.0.0.0`."""
    for path in _iter_all_src_files():
        text = path.read_text(encoding="utf-8")
        assert "0.0.0.0" not in text, (
            f"{path.relative_to(REPO_ROOT)} contains forbidden 0.0.0.0 bind/host reference"
        )


def test_zero_forbidden_tunnel_or_process_kill_tools_in_all_src() -> None:
    """Zero occurrences of `pkill`, `ngrok`, or `cloudflared` in `src/localcolab/**/*.py`."""
    for path in _iter_all_src_files():
        text = path.read_text(encoding="utf-8")
        match = _FORBIDDEN_TOOLS_RE.search(text)
        assert match is None, (
            f"Forbidden tool reference {match.group(0)!r} found in {path.relative_to(REPO_ROOT)}"
        )


def test_zero_google_password_or_browser_cookie_collection_in_all_src() -> None:
    """No Google password, browser cookie collection, or getpass in `src/localcolab/**/*.py`."""
    for path in _iter_all_src_files():
        text = path.read_text(encoding="utf-8")
        for label, pattern in _FORBIDDEN_COOKIE_OR_CRED_PATTERNS:
            match = pattern.search(text)
            assert match is None, (
                f"Forbidden {label} ({match.group(0)!r}) found in {path.relative_to(REPO_ROOT)}"
            )

        if path.name != "logging.py":
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    lower = node.id.lower()
                    assert "password" not in lower and "cookie" not in lower, (
                        f"Suspicious credential identifier {node.id!r} in "
                        f"{path.relative_to(REPO_ROOT)}"
                    )


def test_phase3_selection_and_hf_modules_do_not_invoke_subprocess_or_colab_cli() -> None:
    """`huggingface.py`, `gpu_selection.py`, and `quant_selection.py` stay isolated from Colab."""
    restricted_files = (
        SRC_DIR / "huggingface.py",
        SRC_DIR / "gpu_selection.py",
        SRC_DIR / "quant_selection.py",
    )
    for path in restricted_files:
        assert path.is_file(), f"Missing expected Phase 3 module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "subprocess", f"{path.name} must not import subprocess"
                    assert alias.name not in {"colab_cli", "localcolab.colab_cli"}, (
                        f"{path.name} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "subprocess", f"{path.name} must not import from subprocess"
                if mod in {"colab_cli", "localcolab.colab_cli"}:
                    assert path.name == "gpu_selection.py", (
                        f"{path.name} must not import from {mod}"
                    )
                    imported_names = {alias.name for alias in node.names}
                    assert imported_names == {"SUPPORTED_GPUS"}, (
                        f"gpu_selection.py may only import SUPPORTED_GPUS from {mod}, "
                        f"got {sorted(imported_names)}"
                    )
            elif isinstance(node, ast.Call):
                name = _call_name(node)
                assert not name.startswith(("subprocess.", "os.system", "os.popen")), (
                    f"{path.name} must not invoke process execution helper {name}"
                )
                assert not re.match(r"^os\.(?:exec|spawn)", name), (
                    f"{path.name} must not invoke process execution helper {name}"
                )


def test_session_record_and_download_manifest_forbid_extra_secret_fields() -> None:
    """`SessionRecord` and `ModelDownloadManifest` must reject extra secret fields."""
    assert SessionRecord.model_config.get("extra") == "forbid"
    assert ModelDownloadManifest.model_config.get("extra") == "forbid"
    assert DownloadFileSpec.model_config.get("extra") == "forbid"

    now = datetime.now(UTC)
    base_session = {
        "session_id": "sess-contract-1",
        "colab_session_name": "localcolab-contract",
        "model_input": "test-org/model",
        "created_at": now,
        "updated_at": now,
    }
    for secret_field in ("hf_token", "api_key"):
        with pytest.raises(ValidationError):
            SessionRecord.model_validate({**base_session, secret_field: "secret-value"})

    base_manifest = {
        "download_id": "dl-contract-1",
        "repo_id": "test-org/model",
        "revision": "main",
        "quant_name": "Q4_K_M",
        "primary_file_relative_path": "model-Q4_K_M.gguf",
        "files": [
            {
                "repo_path": "model-Q4_K_M.gguf",
                "relative_dest": "model-Q4_K_M.gguf",
                "url": "https://huggingface.co/test-org/model/resolve/main/model-Q4_K_M.gguf",
                "expected_size_bytes": 128,
            }
        ],
        "total_size_bytes": 128,
    }
    for secret_field in ("hf_token", "api_key"):
        with pytest.raises(ValidationError):
            ModelDownloadManifest.model_validate({**base_manifest, secret_field: "secret-value"})


def test_agent_bundle_includes_phase3_modules_deterministically_and_runs_isolated(
    tmp_path: Path,
) -> None:
    """`build_agent_bundle()` deterministically includes Phase 3 Agent modules and runs cleanly."""
    bundle_a, manifest_a = build_agent_bundle(tmp_path / "build_a")
    bundle_b, manifest_b = build_agent_bundle(tmp_path / "build_b")

    assert manifest_a.sha256 == manifest_b.sha256
    assert bundle_a.read_bytes() == bundle_b.read_bytes()
    assert "localcolab/agent/download_model.py" in manifest_a.files
    assert "localcolab/agent/serving.py" in manifest_a.files

    with zipfile.ZipFile(bundle_a, "r") as zf:
        names = set(zf.namelist())
        assert "localcolab/agent/download_model.py" in names
        assert "localcolab/agent/serving.py" in names

    isolated_cwd = tmp_path / "isolated_cwd"
    isolated_cwd.mkdir(parents=True, exist_ok=True)
    clean_env = {"PATH": os.environ.get("PATH", "")}

    help_proc = subprocess.run(
        [sys.executable, str(bundle_a), "--help"],
        cwd=isolated_cwd,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "localcolab-agent" in help_proc.stdout
    assert "--serve-loopback" in help_proc.stdout

    repo_src = str((REPO_ROOT / "src").resolve())
    repo_root_str = str(REPO_ROOT.resolve())
    probe_code = (
        "import sys; "
        "bundle, repo_src, repo_root = sys.argv[1], sys.argv[2], sys.argv[3]; "
        "sys.path = [bundle] + ["
        "p for p in sys.path if p and not p.startswith(repo_src) and p != repo_root"
        "]; "
        "import localcolab.agent.download_model as dm; "
        "import localcolab.agent.serving as sv; "
        "assert dm.__file__ and dm.__file__.startswith(bundle), dm.__file__; "
        "assert sv.__file__ and sv.__file__.startswith(bundle), sv.__file__; "
        "print('BUNDLE_IMPORTS_OK')"
    )
    import_proc = subprocess.run(
        [sys.executable, "-c", probe_code, str(bundle_a.resolve()), repo_src, repo_root_str],
        cwd=isolated_cwd,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert import_proc.returncode == 0, import_proc.stderr
    assert "BUNDLE_IMPORTS_OK" in import_proc.stdout
