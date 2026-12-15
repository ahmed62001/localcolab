"""Mocked preflight model validation and VRAM precheck tests before Colab provisioning."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from localcolab.cache import BuildCacheStore
from localcolab.cli import CliRuntime, app
from localcolab.config import LocalColabConfig
from localcolab.errors import (
    ErrorCategory,
    GatedModelAccessError,
    InvalidInputError,
    LocalColabError,
    NoSuitableQuantError,
)
from localcolab.lifecycle import SessionLifecycle
from localcolab.logging import SecretRegistry
from localcolab.models import ColabSessionInfo, StopResult
from localcolab.serve_orchestrator import ServeOrchestrator
from localcolab.state import SessionStore

runner = CliRunner()


class _FakeHfClient:
    def __init__(
        self,
        *,
        meta: tuple[int, Any, dict[str, str]] | None = None,
        tree: tuple[int, Any, dict[str, str]] | None = None,
        config: tuple[int, Any, dict[str, str]] | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self._meta = meta
        self._tree = tree
        self._config = config
        self._raise_exc = raise_exc

    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        _ = token
        if self._raise_exc is not None:
            raise self._raise_exc
        if url.startswith("https://huggingface.co/api/models/") and "/tree/" not in url:
            assert self._meta is not None
            return self._meta
        if "/tree/" in url:
            assert self._tree is not None
            return self._tree
        if url.endswith("/config.json") and self._config is not None:
            return self._config
        return (404, None, {})


class _SpyAdapter:
    def __init__(self) -> None:
        self.provision_calls = 0

    def detect_and_verify(self) -> str:
        return "0.8.1"

    def check_auth(self) -> None:
        return None

    def normalize_gpu(self, gpu: str) -> str:
        return gpu.upper()

    def provision(
        self,
        session_name: str,
        gpu: str | None = None,
        *,
        high_mem: bool = False,
    ) -> ColabSessionInfo:
        _ = (session_name, gpu, high_mem)
        self.provision_calls += 1
        raise RuntimeError("sentinel stop after provision check")

    def stop_session(self, session_name: str, *, endpoint: str | None = None) -> StopResult:
        _ = endpoint
        return StopResult(session_name=session_name, confirmed=True, message="ok")


def _make_orchestrator(
    tmp_path: Path,
    hf_client: _FakeHfClient,
) -> tuple[ServeOrchestrator, _SpyAdapter, CliRuntime]:
    cfg = LocalColabConfig.from_env(
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        log_dir=tmp_path / "logs",
    )
    registry = SecretRegistry()
    store = SessionStore(cfg.state_dir, secret_registry=registry)
    adapter = _SpyAdapter()
    logger = logging.getLogger("test-precheck")
    lifecycle = SessionLifecycle(store=store, adapter=adapter, logger=logger)  # type: ignore[arg-type]
    cache_store = BuildCacheStore(cfg.cache_dir)
    orch = ServeOrchestrator(
        store=store,
        adapter=adapter,  # type: ignore[arg-type]
        lifecycle=lifecycle,
        cache_store=cache_store,
        registry=registry,
        logger=logger,
        hf_client=hf_client,
    )
    rt = CliRuntime(
        config=cfg,
        registry=registry,
        logger=logger,
        store=store,
        adapter=adapter,  # type: ignore[arg-type]
        lifecycle=lifecycle,
        cache_store=cache_store,
        serve_orchestrator=orch,
        gateway_enabled=True,
    )
    return orch, adapter, rt


@pytest.mark.parametrize(
    ("meta_payload", "expected_fragment"),
    [
        (
            {"pipeline_tag": "text-to-image", "library_name": "diffusers", "tags": ["flux"]},
            "text-to-image",
        ),
        (
            {"pipeline_tag": "text-to-video", "tags": ["gguf"]},
            "text-to-video",
        ),
        (
            {"pipeline_tag": "automatic-speech-recognition", "tags": ["whisper"]},
            "automatic-speech-recognition",
        ),
        (
            {"tags": ["stable-diffusion-xl", "gguf"]},
            "stable-diffusion-xl",
        ),
    ],
)
def test_rejects_image_gen_and_non_llm_models_before_provisioning(
    tmp_path: Path,
    meta_payload: dict[str, Any],
    expected_fragment: str,
) -> None:
    hf_client = _FakeHfClient(
        meta=(200, meta_payload, {}),
        tree=(
            200,
            [
                {
                    "type": "file",
                    "path": "model-Q4_K_M.gguf",
                    "lfs": {"size": 4_000_000_000, "oid": "a" * 64},
                }
            ],
            {},
        ),
    )
    orch, adapter, _ = _make_orchestrator(tmp_path, hf_client)

    with pytest.raises(InvalidInputError) as exc_info:
        orch.run_phase4("org/non-llm-model")

    assert adapter.provision_calls == 0
    assert expected_fragment in exc_info.value.summary
    assert "GGUF language models only" in exc_info.value.summary


def test_clear_vram_no_fit_stops_before_provisioning_with_sizes_and_fix(tmp_path: Path) -> None:
    # 20 GiB Q4_K_M on T4 (16 GB / 15360 MiB) cannot fit.
    twenty_gib = 20 * 1024 * 1024 * 1024
    hf_client = _FakeHfClient(
        meta=(200, {"pipeline_tag": "text-generation", "tags": ["gguf"]}, {}),
        tree=(
            200,
            [
                {
                    "type": "file",
                    "path": "big-model-Q4_K_M.gguf",
                    "lfs": {"size": twenty_gib, "oid": "b" * 64},
                }
            ],
            {},
        ),
    )
    orch, adapter, _ = _make_orchestrator(tmp_path, hf_client)

    with pytest.raises(NoSuitableQuantError) as exc_info:
        orch.run_phase4("org/big-model", gpu="T4")

    assert adapter.provision_calls == 0
    err = exc_info.value
    assert "20.00 GiB" in err.summary
    assert "T4" in err.summary
    assert "16 GB" in err.summary or "15360 MiB" in err.summary
    assert "smaller quantization" in err.suggested_fix.lower()
    assert "larger gpu" in err.suggested_fix.lower()


def test_borderline_fit_requires_confirmation_and_never_silently_proceeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ~13.2 GiB weights on T4 (15360 MiB) -> >85% of VRAM -> borderline!
    thirteen_gib = int(13.2 * 1024 * 1024 * 1024)
    hf_client = _FakeHfClient(
        meta=(200, {"pipeline_tag": "text-generation"}, {}),
        tree=(
            200,
            [
                {
                    "type": "file",
                    "path": "tight-model-Q4_K_M.gguf",
                    "lfs": {"size": thirteen_gib, "oid": "c" * 64},
                }
            ],
            {},
        ),
    )
    orch, adapter, rt = _make_orchestrator(tmp_path, hf_client)

    monkeypatch.setattr("localcolab.cli.build_runtime", lambda **kw: rt)
    monkeypatch.setattr("localcolab.cli._is_interactive_tty", lambda: False)

    # Non-TTY without --yes must refuse before provisioning.
    res_no = runner.invoke(app, ["run", "org/tight-model", "--gpu", "T4"])
    assert res_no.exit_code != 0
    assert adapter.provision_calls == 0
    assert "Borderline VRAM fit" in res_no.stderr

    # With --yes it reaches provisioning (our sentinel raises right after counting provision_calls).
    res_yes = runner.invoke(app, ["run", "org/tight-model", "--gpu", "T4", "--yes"])
    assert res_yes.exit_code != 0
    assert adapter.provision_calls == 1
    _ = orch


def test_metadata_fetch_failure_fails_before_provisioning_unless_skip_model_check(
    tmp_path: Path,
) -> None:
    hf_offline = _FakeHfClient(
        raise_exc=LocalColabError(
            category=ErrorCategory.NETWORK_ERROR,
            summary="Failed to reach Hugging Face.",
            cause="Offline DNS error",
            suggested_fix="Check your internet connection and retry.",
            runtime_may_be_active=False,
        )
    )
    orch, adapter, _ = _make_orchestrator(tmp_path, hf_offline)

    with pytest.raises(LocalColabError) as exc_info:
        orch.run_phase4("org/offline-model")
    assert adapter.provision_calls == 0
    assert "--skip-model-check" in exc_info.value.suggested_fix

    # With skip_model_check=True, provisioning is attempted (sentinel raises after increment).
    with pytest.raises(RuntimeError, match="sentinel stop"):
        orch.run_phase4("org/offline-model", skip_model_check=True)
    assert adapter.provision_calls == 1


def test_gated_repo_rejected_before_provisioning_and_allows_vlm_llm(tmp_path: Path) -> None:
    hf_gated = _FakeHfClient(meta=(403, {"error": "gated"}, {}))
    orch_gated, adapter_gated, _ = _make_orchestrator(tmp_path, hf_gated)

    with pytest.raises(GatedModelAccessError) as exc_info:
        orch_gated.run_phase4("org/gated-model")
    assert adapter_gated.provision_calls == 0
    assert "--skip-model-check" in exc_info.value.suggested_fix

    # Vision-language LLM (`image-text-to-text` + mmproj) passes precheck and reaches provision.
    hf_vlm = _FakeHfClient(
        meta=(200, {"pipeline_tag": "image-text-to-text", "tags": ["gguf"]}, {}),
        tree=(
            200,
            [
                {
                    "type": "file",
                    "path": "vlm-Q4_K_M.gguf",
                    "lfs": {"size": 4_000_000_000, "oid": "d" * 64},
                },
                {
                    "type": "file",
                    "path": "mmproj-F16.gguf",
                    "lfs": {"size": 500_000_000, "oid": "e" * 64},
                },
            ],
            {},
        ),
    )
    orch_vlm, adapter_vlm, _ = _make_orchestrator(tmp_path, hf_vlm)
    with pytest.raises(RuntimeError, match="sentinel stop"):
        orch_vlm.run_phase4("org/vlm-model")
    assert adapter_vlm.provision_calls == 1


def test_run_help_documents_skip_model_check() -> None:
    res = runner.invoke(app, ["run", "--help"])
    assert res.exit_code == 0
    assert "--skip-model-check" in res.stdout
