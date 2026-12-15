"""Contract tests enforcing Phase 1 architectural, security, and packaging boundaries."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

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


def _iter_src_files() -> list[Path]:
    files = sorted(SRC_DIR.glob("*.py"))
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


def test_only_colab_cli_invokes_subprocesses_or_constructs_colab_commands() -> None:
    """Only `colab_cli.py` builds `colab` argv; `ssh_forward.py`/`updater.py` may spawn procs."""
    for path in _iter_src_files():
        if path.name == "colab_cli.py":
            continue

        allow_subprocess = path.name in {"ssh_forward.py", "updater.py"}
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if not allow_subprocess:
                        assert alias.name != "subprocess", (
                            f"{path.name} must not import subprocess (only colab_cli.py may)"
                        )
            elif isinstance(node, ast.ImportFrom):
                if not allow_subprocess:
                    assert node.module != "subprocess", (
                        f"{path.name} must not import from subprocess (only colab_cli.py may)"
                    )
            elif isinstance(node, ast.Call):
                name = _call_name(node)
                if not allow_subprocess:
                    assert not name.startswith("subprocess."), (
                        f"{path.name} must not invoke subprocess: {name}"
                    )
                assert not name.startswith(("os.system", "os.popen")), (
                    f"{path.name} must not invoke os.system/os.popen: {name}"
                )
                assert not re.match(r"^os\.(?:exec|spawn)", name), (
                    f"{path.name} must not invoke process execution helper: {name}"
                )
                if name == "shutil.which" and node.args:
                    first_arg = node.args[0]
                    if isinstance(first_arg, ast.Constant) and first_arg.value == "colab":
                        raise AssertionError(
                            f"{path.name} must not resolve the `colab` binary directly"
                        )
            elif isinstance(node, (ast.List, ast.Tuple)) and node.elts:
                first_elt = node.elts[0]
                if isinstance(first_elt, ast.Constant) and first_elt.value == "colab":
                    raise AssertionError(
                        f"{path.name} must not construct `colab` CLI command arrays"
                    )


def test_zero_shell_true_anywhere_in_src() -> None:
    """No call anywhere in `src/localcolab/` may pass `shell=True`."""
    for path in _iter_src_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell":
                        is_true = isinstance(kw.value, ast.Constant) and kw.value.value is True
                        assert not is_true, f"{path.name} contains forbidden shell=True call"


def test_zero_forbidden_tunnel_or_process_kill_tools_in_src() -> None:
    """Zero occurrences of `pkill`, `ngrok`, or `cloudflared` anywhere in `src/localcolab/`."""
    for path in _iter_src_files():
        text = path.read_text(encoding="utf-8")
        match = _FORBIDDEN_TOOLS_RE.search(text)
        assert match is None, f"Forbidden tool reference {match.group(0)!r} found in {path.name}"


def test_zero_google_password_or_browser_cookie_collection_in_src() -> None:
    """No Google password or browser cookie collection/extraction logic in `src/localcolab/`."""
    for path in _iter_src_files():
        text = path.read_text(encoding="utf-8")
        for label, pattern in _FORBIDDEN_COOKIE_OR_CRED_PATTERNS:
            match = pattern.search(text)
            assert match is None, f"Forbidden {label} ({match.group(0)!r}) found in {path.name}"

        # Outside logging.py (redaction regex keywords), disallow password/cookie identifiers.
        if path.name != "logging.py":
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    lower = node.id.lower()
                    assert "password" not in lower and "cookie" not in lower, (
                        f"Suspicious credential identifier {node.id!r} in {path.name}"
                    )


def test_pyproject_toml_contract() -> None:
    """Verify packaging metadata, Python version, license, dependency, and CLI entrypoint."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml must exist"

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]

    assert project["requires-python"] == ">=3.12"
    assert project["license"] == "MIT"

    dep_names = {Requirement(dep).name.lower() for dep in project["dependencies"]}
    assert "google-colab-cli" in dep_names

    scripts = project["scripts"]
    assert scripts["localcolab"] == "localcolab.cli:main"


def test_license_file_contains_mit_license() -> None:
    """Verify `LICENSE` exists and contains MIT License text."""
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file(), "LICENSE file must exist"

    text = license_path.read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Permission is hereby granted, free of charge" in text


def test_colab_cli_verification_doc_exists_and_documents_version_and_limitations() -> None:
    """Verify `docs/colab-cli-verification.md` documents verified version and limitations."""
    doc_path = REPO_ROOT / "docs" / "colab-cli-verification.md"
    assert doc_path.is_file(), "docs/colab-cli-verification.md must exist"

    text = doc_path.read_text(encoding="utf-8")
    assert "google-colab-cli" in text
    assert "0.8.1" in text
    assert ">=3.12" in text
    assert "Limitations" in text
    assert "ssh-rsa" in text
    assert "--all" in text
