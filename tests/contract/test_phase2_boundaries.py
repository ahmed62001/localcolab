"""Contract tests enforcing Phase 2 architectural, security, pinning, and doc boundaries."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from localcolab.protocol import PINNED_LLAMA_CPP_COMMIT

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src" / "localcolab"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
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
    """No Google password or browser cookie collection/extraction in `src/localcolab/**/*.py`."""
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


def test_only_colab_cli_constructs_colab_commands_or_resolves_colab_binary() -> None:
    """Only `colab_cli.py` may build `colab` command arrays or call `shutil.which('colab')`."""
    for path in _iter_all_src_files():
        if path.name == "colab_cli.py":
            continue

        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if name == "shutil.which" and node.args:
                    first_arg = node.args[0]
                    if isinstance(first_arg, ast.Constant) and first_arg.value == "colab":
                        raise AssertionError(
                            f"{path.relative_to(REPO_ROOT)} must not resolve `colab` binary"
                        )
            elif isinstance(node, (ast.List, ast.Tuple)) and node.elts:
                first_elt = node.elts[0]
                if isinstance(first_elt, ast.Constant) and first_elt.value == "colab":
                    raise AssertionError(
                        f"{path.relative_to(REPO_ROOT)} must not construct `colab` CLI arrays"
                    )


def test_pinned_llama_cpp_commit_is_full_40_char_hex_sha() -> None:
    """`PINNED_LLAMA_CPP_COMMIT` must be a full 40-char hex SHA, never a moving branch name."""
    assert _HEX40_RE.fullmatch(PINNED_LLAMA_CPP_COMMIT), (
        "PINNED_LLAMA_CPP_COMMIT must be a 40-char lowercase hex SHA, "
        f"got {PINNED_LLAMA_CPP_COMMIT!r}"
    )
    assert PINNED_LLAMA_CPP_COMMIT.lower() not in {"main", "master", "head"}


def test_architecture_doc_records_phase1_carryover_error_categories() -> None:
    """`docs/architecture.md` must record `PROVISIONING_FAILURE` and `NETWORK_ERROR`."""
    arch_path = REPO_ROOT / "docs" / "architecture.md"
    assert arch_path.is_file(), "docs/architecture.md must exist"
    text = arch_path.read_text(encoding="utf-8")
    assert "PROVISIONING_FAILURE" in text
    assert "NETWORK_ERROR" in text


def test_colab_cli_verification_doc_records_transfer_limits_and_llama_tag() -> None:
    """`docs/colab-cli-verification.md` must record 0.8.1 limits (#272, #297) and v1.1.1."""
    doc_path = REPO_ROOT / "docs" / "colab-cli-verification.md"
    assert doc_path.is_file(), "docs/colab-cli-verification.md must exist"
    text = doc_path.read_text(encoding="utf-8")
    assert "google-colab-cli" in text
    assert "0.8.1" in text
    assert "#272" in text
    assert "#297" in text
    assert "v1.1.1" in text


def test_gitignore_excludes_pycache_and_pyc_artifacts() -> None:
    """`.gitignore` must exclude `__pycache__/` and `*.py[cod]`."""
    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.is_file(), ".gitignore must exist"
    lines = [line.strip() for line in gitignore_path.read_text(encoding="utf-8").splitlines()]
    assert "__pycache__/" in lines
    assert "*.py[cod]" in lines
