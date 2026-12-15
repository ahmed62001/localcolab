"""Deterministic Colab GPU target selection, fallback ordering, and resource checks."""

from __future__ import annotations

import math

from localcolab.colab_cli import SUPPORTED_GPUS
from localcolab.errors import (
    ColabGpuUnavailableError,
    InsufficientResourcesError,
    InvalidInputError,
    NoSuitableQuantError,
)
from localcolab.protocol import (
    GpuSelectionPlan,
    GpuSpec,
    HfModelDescriptor,
    RuntimeEnvironmentInfo,
)
from localcolab.quant_selection import MIB_BYTES, select_serving_config

COLAB_GPU_CATALOG: tuple[GpuSpec, ...] = (
    GpuSpec(
        tier="T4",
        vram_mib=15360,
        compute_capability="7.5",
        relative_cost_rank=1,
        supports_high_mem=True,
    ),
    GpuSpec(
        tier="L4",
        vram_mib=23034,
        compute_capability="8.9",
        relative_cost_rank=2,
        supports_high_mem=False,
    ),
    GpuSpec(
        tier="A100",
        vram_mib=40960,
        compute_capability="8.0",
        relative_cost_rank=3,
        supports_high_mem=True,
    ),
    GpuSpec(
        tier="H100",
        vram_mib=81920,
        compute_capability="9.0",
        relative_cost_rank=4,
        supports_high_mem=False,
    ),
    GpuSpec(
        tier="G4",
        vram_mib=98304,
        compute_capability="12.0",
        relative_cost_rank=5,
        supports_high_mem=False,
    ),
)

_CATALOG_BY_TIER: dict[str, GpuSpec] = {spec.tier: spec for spec in COLAB_GPU_CATALOG}
GPU_DISPLAY_VRAM_GB: dict[str, int] = {
    "T4": 16,
    "L4": 24,
    "A100": 40,
    "H100": 80,
    "G4": 96,
}


def _validate_catalog_matches_adapter() -> None:
    catalog_tiers = frozenset(_CATALOG_BY_TIER.keys())
    adapter_tiers = frozenset(SUPPORTED_GPUS)
    if catalog_tiers != adapter_tiers:
        raise RuntimeError(
            "COLAB_GPU_CATALOG tiers do not match colab_cli.SUPPORTED_GPUS: "
            f"catalog={sorted(catalog_tiers)} vs adapter={sorted(adapter_tiers)}"
        )


_validate_catalog_matches_adapter()


def get_gpu_spec(tier: str) -> GpuSpec:
    """Resolve a user-supplied GPU tier string against the approved GPU catalog."""
    normalized = tier.strip().upper()
    spec = _CATALOG_BY_TIER.get(normalized)
    if spec is None:
        supported = ", ".join(item.tier for item in COLAB_GPU_CATALOG)
        raise ColabGpuUnavailableError(
            summary=f"Unsupported GPU '{tier}'.",
            cause=f"Supported GPUs are: {supported}.",
            suggested_fix=f"Choose one of the supported GPUs ({supported}) or omit `--gpu`.",
            runtime_may_be_active=False,
        )
    return spec


def select_gpu_plan(
    descriptor: HfModelDescriptor,
    *,
    override_gpu: str | None = None,
) -> GpuSelectionPlan:
    """Select the smallest suitable GPU and ordered fallbacks before runtime provisioning."""
    if override_gpu is not None:
        spec = get_gpu_spec(override_gpu)
        try:
            selection = select_serving_config(descriptor, spec.vram_mib)
        except NoSuitableQuantError as exc:
            display_gb = GPU_DISPLAY_VRAM_GB.get(spec.tier, round(spec.vram_mib / 1024))
            raise NoSuitableQuantError(
                summary=(
                    f"Model '{descriptor.repo_id}' does not fit on {spec.tier} "
                    f"({display_gb} GB / {spec.vram_mib} MiB VRAM): {exc.summary}"
                ),
                cause=exc.cause,
                suggested_fix=exc.suggested_fix,
                runtime_may_be_active=False,
            ) from exc
        reason = (
            f"User override '{spec.tier}' ({spec.vram_mib} MiB VRAM) fits "
            f"{selection.variant.quant_name} at context={selection.context_length}, "
            f"parallel={selection.parallel_slots} "
            f"(est. {selection.estimated_total_vram_mib} MiB)."
        )
        return GpuSelectionPlan(
            override_requested=spec.tier,
            candidate_order=[spec.tier],
            preferred_gpu=spec.tier,
            reasons=[reason],
            estimated_min_vram_mib=selection.estimated_total_vram_mib,
        )

    suitable: list[tuple[GpuSpec, int, str]] = []
    reasons: list[str] = []
    last_error: NoSuitableQuantError | None = None

    for spec in COLAB_GPU_CATALOG:
        try:
            selection = select_serving_config(descriptor, spec.vram_mib)
        except NoSuitableQuantError as exc:
            last_error = exc
            reasons.append(f"Skipped {spec.tier} ({spec.vram_mib} MiB): {exc.cause or exc.summary}")
            continue

        suitable.append(
            (
                spec,
                selection.estimated_total_vram_mib,
                f"Selected {spec.tier} ({spec.vram_mib} MiB) for {selection.variant.quant_name} "
                f"(context={selection.context_length}, parallel={selection.parallel_slots}, "
                f"est. {selection.estimated_total_vram_mib} MiB).",
            )
        )

    if not suitable:
        largest_spec = COLAB_GPU_CATALOG[-1]
        cause = (
            last_error.cause
            if last_error is not None and last_error.cause
            else (
                f"Model exceeds capacity of largest supported GPU "
                f"({largest_spec.tier} {largest_spec.vram_mib} MiB)."
            )
        )
        raise NoSuitableQuantError(
            summary=(
                f"No supported Colab GPU can run '{descriptor.repo_id}' "
                f"(tested up to {largest_spec.tier} with {largest_spec.vram_mib} MiB VRAM)."
            ),
            cause=cause,
            suggested_fix=(
                "Choose a smaller model or smaller quantization; no supported Colab GPU tier "
                "has enough VRAM."
            ),
            runtime_may_be_active=False,
        )

    candidate_order = [spec.tier for spec, _, _ in suitable]
    preferred_spec, estimated_min_vram_mib, primary_reason = suitable[0]
    reasons.append(primary_reason)
    if len(candidate_order) > 1:
        fallbacks = ", ".join(candidate_order[1:])
        reasons.append(f"Fallback GPUs in ascending cost/VRAM order: {fallbacks}.")

    return GpuSelectionPlan(
        override_requested=None,
        candidate_order=candidate_order,
        preferred_gpu=preferred_spec.tier,
        reasons=reasons,
        estimated_min_vram_mib=estimated_min_vram_mib,
    )


def assess_vram_fit(
    descriptor: HfModelDescriptor,
    gpu_plan: GpuSelectionPlan,
) -> str | None:
    """Return a borderline VRAM warning if selected config leaves tight headroom, else None."""
    if not descriptor.variants:
        return None
    spec = get_gpu_spec(gpu_plan.preferred_gpu)
    selection = select_serving_config(descriptor, spec.vram_mib)
    total_ratio = selection.estimated_total_vram_mib / max(1, spec.vram_mib)
    weights_ratio = selection.estimated_weights_mib / max(1, spec.vram_mib)
    if total_ratio >= 0.90 or weights_ratio >= 0.80:
        display_gb = GPU_DISPLAY_VRAM_GB.get(spec.tier, round(spec.vram_mib / 1024))
        weights_gib = selection.variant.total_size_bytes / (1024**3)
        return (
            f"Borderline VRAM fit for '{descriptor.repo_id}' ({selection.variant.quant_name}: "
            f"{weights_gib:.2f} GiB / {selection.estimated_weights_mib} MiB) on {spec.tier} "
            f"({display_gb} GB / {spec.vram_mib} MiB VRAM; estimated total "
            f"{selection.estimated_total_vram_mib} MiB at context={selection.context_length}). "
            "Consider a smaller quantization or larger GPU."
        )
    return None


def verify_allocated_runtime_resources(
    runtime_info: RuntimeEnvironmentInfo,
    required_download_bytes: int,
    *,
    min_ram_mib: int = 2048,
    disk_headroom_mib: int = 2048,
) -> None:
    """Verify allocated Colab runtime has sufficient GPU VRAM, disk space, and system RAM."""
    if required_download_bytes < 0:
        raise InvalidInputError(
            summary="Required download size must be non-negative.",
            cause=f"Received required_download_bytes={required_download_bytes}",
            suggested_fix="Provide a valid non-negative download size in bytes.",
        )

    if runtime_info.vram_total_mib <= 0:
        raise InsufficientResourcesError(
            summary="Allocated Colab runtime has no usable GPU VRAM.",
            cause=(
                f"Reported GPU '{runtime_info.gpu_name}' has "
                f"vram_total_mib={runtime_info.vram_total_mib}."
            ),
            suggested_fix=(
                "Stop this session with `localcolab stop` and provision a GPU runtime "
                "with `localcolab run`."
            ),
            runtime_may_be_active=True,
        )

    required_download_mib = math.ceil(required_download_bytes / MIB_BYTES)
    required_disk_mib = required_download_mib + max(0, disk_headroom_mib)
    if runtime_info.disk_free_mib < required_disk_mib:
        raise InsufficientResourcesError(
            summary="Allocated Colab runtime lacks sufficient free disk space for the model.",
            cause=(
                f"Free disk space is {runtime_info.disk_free_mib} MiB, but {required_disk_mib} MiB "
                f"is required ({required_download_mib} MiB model + "
                f"{disk_headroom_mib} MiB headroom)."
            ),
            suggested_fix=(
                "Choose a smaller model or quantization, or free disk space on the runtime."
            ),
            runtime_may_be_active=True,
        )

    if runtime_info.ram_available_mib < min_ram_mib:
        raise InsufficientResourcesError(
            summary="Allocated Colab runtime lacks sufficient available system RAM.",
            cause=(
                f"Available RAM is {runtime_info.ram_available_mib} MiB, below minimum "
                f"required {min_ram_mib} MiB."
            ),
            suggested_fix=(
                "Provision a high-memory runtime, stop unused processes, or choose a smaller model."
            ),
            runtime_may_be_active=True,
        )
