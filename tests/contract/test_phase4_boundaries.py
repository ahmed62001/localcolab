"""Contract tests enforcing Phase 4 architectural, security, schema, and redaction boundaries."""

from __future__ import annotations

import ast
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from localcolab.build_orchestrator import BuildPreparationResult
from localcolab.logging import REDACTED, SecretRegistry, redact_secrets
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
)
from localcolab.protocol import (
    API_KEY_PREFIX,
    AgentArtifactManifest,
    BuildProfile,
    CacheEntryMetadata,
    DownloadJobState,
    GatewayConfig,
    GatewayMetricsSnapshot,
    GgufFileEntry,
    GgufQuantVariant,
    GpuSelectionPlan,
    HfInputKind,
    HfModelDescriptor,
    KvCacheType,
    LlamaServerState,
    LlamaServerStatus,
    ModelDownloadStatus,
    ParsedHfInput,
    ReadinessCheckItem,
    ReadinessReport,
    RuntimeEnvironmentInfo,
    ServingSelectionResult,
    generate_api_key,
)
from localcolab.serve_orchestrator import Phase3ServeOutcome, Phase4ServeOutcome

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


def test_phase4_modules_exist() -> None:
    """Phase 4 modules (`gateway.py` and `readiness.py`) exist."""
    assert (SRC_DIR / "gateway.py").is_file()
    assert (SRC_DIR / "readiness.py").is_file()


def test_phase4_gateway_and_readiness_isolated_from_subprocess_and_colab_cli() -> None:
    """`gateway.py` and `readiness.py` never import `subprocess`/`colab_cli` or exec."""
    for path in (SRC_DIR / "gateway.py", SRC_DIR / "readiness.py"):
        assert path.is_file(), f"Missing expected Phase 4 module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top != "subprocess", f"{path.name} must not import subprocess"
                    assert alias.name not in {"colab_cli", "localcolab.colab_cli"}, (
                        f"{path.name} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod.split(".")[0] != "subprocess", (
                    f"{path.name} must not import from subprocess"
                )
                assert mod not in {"colab_cli", "localcolab.colab_cli"}, (
                    f"{path.name} must not import from {mod}"
                )
            elif isinstance(node, ast.Call):
                name = _call_name(node)
                assert not name.startswith(("subprocess.", "os.system", "os.popen")), (
                    f"{path.name} must not invoke process execution helper {name}"
                )
                assert not re.match(r"^os\.(?:exec|spawn)", name), (
                    f"{path.name} must not invoke process execution helper {name}"
                )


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


def test_phase4_models_enforce_extra_forbid_and_reject_secret_fields() -> None:
    """Phase 4 models forbid extra fields and reject `api_key` and `hf_token`."""
    for model_cls in (
        GatewayConfig,
        GatewayMetricsSnapshot,
        ReadinessCheckItem,
        ReadinessReport,
        Phase4ServeOutcome,
        SessionRecord,
    ):
        assert model_cls.model_config.get("extra") == "forbid", (
            f"{model_cls.__name__} must enforce extra='forbid'"
        )

    now = datetime.now(UTC)
    base_gateway_cfg = {"upstream_port": 18081}
    base_session = {
        "session_id": "sess-p4-contract",
        "colab_session_name": "localcolab-p4-contract",
        "model_input": "test-org/model",
        "auth_mode": AuthMode.OAUTH2,
        "status": SessionStatus.READY,
        "created_at": now,
        "updated_at": now,
    }
    base_metrics = {"total_requests": 1}
    base_check = {"name": "list_models", "passed": True}
    base_readiness = {"base_url": "http://127.0.0.1:8080/v1", "ready": True}

    variant = GgufQuantVariant(
        quant_name="Q4_K_M",
        group_key="Q4_K_M",
        files=[
            GgufFileEntry(
                path="model-Q4_K_M.gguf",
                size_bytes=1024,
                download_url="https://huggingface.co/test-org/model/resolve/main/model-Q4_K_M.gguf",
            )
        ],
        total_size_bytes=1024,
        primary_file_path="model-Q4_K_M.gguf",
    )
    record = SessionRecord.model_validate(base_session)
    p3 = Phase3ServeOutcome(
        provision=ProvisionOutcome(
            record=record,
            colab_info=ColabSessionInfo(
                name="localcolab-p4-contract",
                endpoint="m-s-contract",
                hardware="T4",
                shape="standard",
                variant="GPU",
            ),
        ),
        descriptor=HfModelDescriptor(
            parsed_input=ParsedHfInput(
                raw_input="test-org/model",
                kind=HfInputKind.REPO_ID,
                repo_id="test-org/model",
            ),
            repo_id="test-org/model",
            revision="main",
            variants=[variant],
        ),
        gpu_plan=GpuSelectionPlan(
            candidate_order=["T4"],
            preferred_gpu="T4",
            estimated_min_vram_mib=1024,
        ),
        build_result=BuildPreparationResult(
            entry=CacheEntryMetadata(
                build_id="build-t4-contract",
                created_at=now,
                archive_sha256="a" * 64,
                archive_size_bytes=512,
                binary_sha256="b" * 64,
                profile=BuildProfile(
                    gpu_name="Tesla T4",
                    gpu_compute_capability="7.5",
                    cuda_arch="75",
                    cuda_version="12.4",
                    driver_version="550.54.15",
                ),
            ),
            reused_cache=True,
            agent_manifest=AgentArtifactManifest(
                agent_version="0.1.0",
                filename="agent.pyz",
                sha256="c" * 64,
                size_bytes=256,
            ),
            runtime_info=RuntimeEnvironmentInfo(
                gpu_name="Tesla T4",
                gpu_compute_capability="7.5",
                cuda_arch="75",
                vram_total_mib=15360,
                vram_free_mib=15000,
                driver_version="550.54.15",
                cuda_version="12.4",
            ),
        ),
        selection=ServingSelectionResult(
            variant=variant,
            context_length=4096,
            total_ctx_size=16384,
            parallel_slots=4,
            cache_type_k=KvCacheType.F16,
            cache_type_v=KvCacheType.F16,
            estimated_weights_mib=512,
            estimated_kv_cache_mib=512,
            estimated_overhead_mib=256,
            estimated_total_vram_mib=1280,
            available_vram_mib=15360,
            model_max_context=8192,
        ),
        download_status=ModelDownloadStatus(download_id="dl-1", state=DownloadJobState.DONE),
        server_status=LlamaServerStatus(state=LlamaServerState.READY, port=8081),
    )
    base_outcome = {
        "phase3": p3.model_dump(),
        "base_url": "http://127.0.0.1:8080/v1",
        "local_host": "127.0.0.1",
        "local_port": 8080,
        "preferred_port": 8080,
        "parallel_limit": 4,
        "readiness": base_readiness,
    }

    with pytest.raises(ValidationError):
        GatewayMetricsSnapshot.model_validate({**base_metrics, "unexpected": 1})
    with pytest.raises(ValidationError):
        ReadinessCheckItem.model_validate({**base_check, "unexpected": True})
    with pytest.raises(ValidationError):
        ReadinessReport.model_validate({**base_readiness, "unexpected": "x"})

    for secret_field in ("api_key", "hf_token"):
        with pytest.raises(ValidationError):
            GatewayConfig.model_validate({**base_gateway_cfg, secret_field: "secret-val"})
        with pytest.raises(ValidationError):
            SessionRecord.model_validate({**base_session, secret_field: "secret-val"})
        with pytest.raises(ValidationError):
            Phase4ServeOutcome.model_validate({**base_outcome, secret_field: "secret-val"})


def test_generate_api_key_distinct_prefix_and_completely_redacted() -> None:
    """`generate_api_key()` generates distinct `lc_sk_...` keys redacted by `redact_secrets()`."""
    keys = [generate_api_key() for _ in range(10)]
    assert len(set(keys)) == 10
    registry = SecretRegistry()
    for key in keys:
        assert key.startswith(API_KEY_PREFIX)
        assert len(key) > len(API_KEY_PREFIX) + 16
        registry.register(key)

        sample = f'Authorization: Bearer {key}\napi_key="{key}"\nraw={key}'
        redacted_pattern = redact_secrets(sample)
        assert key not in redacted_pattern
        assert REDACTED in redacted_pattern

        redacted_registry = redact_secrets(sample, extra_secrets=registry.values())
        assert key not in redacted_registry
        assert REDACTED in redacted_registry
