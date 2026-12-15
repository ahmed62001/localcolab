"""Deterministic unit tests for Colab GPU selection, fallbacks, and resource checks."""

from __future__ import annotations

import pytest

from localcolab.colab_cli import SUPPORTED_GPUS
from localcolab.errors import (
    ColabGpuUnavailableError,
    InsufficientResourcesError,
    InvalidInputError,
    NoSuitableQuantError,
)
from localcolab.gpu_selection import (
    COLAB_GPU_CATALOG,
    get_gpu_spec,
    select_gpu_plan,
    verify_allocated_runtime_resources,
)
from localcolab.protocol import (
    GgufFileEntry,
    GgufQuantVariant,
    HfInputKind,
    HfModelDescriptor,
    ModelArchitectureMetadata,
    ParsedHfInput,
    RuntimeEnvironmentInfo,
)
from localcolab.quant_selection import MIB_BYTES


def _make_descriptor(size_mib: int, quant_name: str = "Q4_K_M") -> HfModelDescriptor:
    filename = f"model-{quant_name}.gguf"
    return HfModelDescriptor(
        parsed_input=ParsedHfInput(
            raw_input="org/model-gguf",
            kind=HfInputKind.REPO_ID,
            repo_id="org/model-gguf",
        ),
        repo_id="org/model-gguf",
        revision="main",
        variants=[
            GgufQuantVariant(
                quant_name=quant_name,
                group_key=f"model-{quant_name}",
                files=[
                    GgufFileEntry(
                        path=filename,
                        size_bytes=size_mib * MIB_BYTES,
                        download_url=f"https://huggingface.co/org/model-gguf/resolve/main/{filename}",
                    )
                ],
                total_size_bytes=size_mib * MIB_BYTES,
                is_split=False,
                is_complete=True,
                primary_file_path=filename,
            )
        ],
        architecture=ModelArchitectureMetadata(
            architecture="llama",
            context_length=8192,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
        ),
    )


def _make_runtime_info(
    *,
    vram_total_mib: int = 15360,
    vram_free_mib: int = 15000,
    ram_available_mib: int = 12000,
    disk_free_mib: int = 40000,
) -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        vram_total_mib=vram_total_mib,
        vram_free_mib=vram_free_mib,
        driver_version="550.54",
        cuda_version="12.4",
        ram_total_mib=12800,
        ram_available_mib=ram_available_mib,
        disk_total_mib=80000,
        disk_free_mib=disk_free_mib,
    )


def test_gpu_catalog_matches_adapter_and_ascending_cost_order() -> None:
    tiers = [spec.tier for spec in COLAB_GPU_CATALOG]
    assert tiers == ["T4", "L4", "A100", "H100", "G4"]
    assert set(tiers) == set(SUPPORTED_GPUS)

    vrams = [spec.vram_mib for spec in COLAB_GPU_CATALOG]
    assert vrams == [15360, 23034, 40960, 81920, 98304]
    assert vrams == sorted(vrams)

    ranks = [spec.relative_cost_rank for spec in COLAB_GPU_CATALOG]
    assert ranks == [1, 2, 3, 4, 5]

    high_mem = {spec.tier: spec.supports_high_mem for spec in COLAB_GPU_CATALOG}
    assert high_mem == {
        "T4": True,
        "L4": False,
        "A100": True,
        "H100": False,
        "G4": False,
    }


def test_get_gpu_spec_normalizes_or_rejects_unknown() -> None:
    assert get_gpu_spec(" a100 ").tier == "A100"
    with pytest.raises(ColabGpuUnavailableError) as exc_info:
        get_gpu_spec("V100")
    assert exc_info.value.runtime_may_be_active is False


def test_auto_gpu_selection_picks_smallest_suitable_with_fallbacks() -> None:
    # 4 GiB model fits on T4 -> all 5 GPUs are candidates in ascending order
    plan_small = select_gpu_plan(_make_descriptor(4096))
    assert plan_small.override_requested is None
    assert plan_small.preferred_gpu == "T4"
    assert plan_small.candidate_order == ["T4", "L4", "A100", "H100", "G4"]
    assert plan_small.estimated_min_vram_mib > 4096

    # 16 GiB model skips T4 (15360 MiB) -> L4 first, then A100, H100, G4
    plan_med = select_gpu_plan(_make_descriptor(16384))
    assert plan_med.preferred_gpu == "L4"
    assert plan_med.candidate_order == ["L4", "A100", "H100", "G4"]
    assert any("Skipped T4" in reason for reason in plan_med.reasons)

    # 30 GiB model skips T4 and L4 -> A100 first
    plan_large = select_gpu_plan(_make_descriptor(30720))
    assert plan_large.preferred_gpu == "A100"
    assert plan_large.candidate_order == ["A100", "H100", "G4"]

    # 60 GiB model -> H100, G4
    plan_xl = select_gpu_plan(_make_descriptor(61440))
    assert plan_xl.preferred_gpu == "H100"
    assert plan_xl.candidate_order == ["H100", "G4"]

    # 82 GiB model -> G4 only
    plan_xxl = select_gpu_plan(_make_descriptor(83968))
    assert plan_xxl.preferred_gpu == "G4"
    assert plan_xxl.candidate_order == ["G4"]


def test_auto_gpu_selection_fails_when_no_gpu_fits() -> None:
    with pytest.raises(NoSuitableQuantError) as exc_info:
        select_gpu_plan(_make_descriptor(120000))
    assert exc_info.value.runtime_may_be_active is False
    assert "G4" in exc_info.value.summary


def test_override_gpu_selection_validates_and_preflights_vram() -> None:
    plan = select_gpu_plan(_make_descriptor(4096), override_gpu="l4")
    assert plan.override_requested == "L4"
    assert plan.preferred_gpu == "L4"
    assert plan.candidate_order == ["L4"]

    with pytest.raises(ColabGpuUnavailableError):
        select_gpu_plan(_make_descriptor(4096), override_gpu="RTX4090")

    # 20 GiB model fails preflight when user overrides --gpu T4 (before provisioning!)
    with pytest.raises(NoSuitableQuantError) as exc_info:
        select_gpu_plan(_make_descriptor(20480), override_gpu="T4")
    assert exc_info.value.runtime_may_be_active is False


def test_verify_allocated_runtime_resources() -> None:
    download_bytes = 4096 * MIB_BYTES  # 4096 MiB
    # Exact boundary: 4096 + 2048 headroom = 6144 MiB disk, 2048 MiB RAM
    verify_allocated_runtime_resources(
        _make_runtime_info(disk_free_mib=6144, ram_available_mib=2048),
        download_bytes,
    )

    with pytest.raises(InsufficientResourcesError) as exc_vram:
        verify_allocated_runtime_resources(
            _make_runtime_info(vram_total_mib=0),
            download_bytes,
        )
    assert exc_vram.value.runtime_may_be_active is True
    assert "vram" in exc_vram.value.summary.lower()

    with pytest.raises(InsufficientResourcesError) as exc_disk:
        verify_allocated_runtime_resources(
            _make_runtime_info(disk_free_mib=6143),
            download_bytes,
        )
    assert exc_disk.value.runtime_may_be_active is True
    assert "disk" in exc_disk.value.summary.lower()

    with pytest.raises(InsufficientResourcesError) as exc_ram:
        verify_allocated_runtime_resources(
            _make_runtime_info(ram_available_mib=2047),
            download_bytes,
        )
    assert exc_ram.value.runtime_may_be_active is True
    assert "ram" in exc_ram.value.summary.lower()

    with pytest.raises(InvalidInputError):
        verify_allocated_runtime_resources(_make_runtime_info(), -1)
