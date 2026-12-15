"""Deterministic quantization, context, KV-cache, and concurrency selection."""

from __future__ import annotations

import math

from localcolab.errors import NoSuitableQuantError
from localcolab.protocol import (
    GgufQuantVariant,
    HfModelDescriptor,
    KvCacheType,
    ModelArchitectureMetadata,
    RuntimeEnvironmentInfo,
    ServingSelectionResult,
)

MIB_BYTES = 1024 * 1024
DEFAULT_MAX_CONTEXT = 32768
MIN_FALLBACK_CONTEXT = 2048
CANDIDATE_CONTEXT_STEPS: tuple[int, ...] = (
    131072,
    65536,
    32768,
    16384,
    8192,
    4096,
    2048,
)
PARALLEL_SLOT_TARGETS: tuple[int, ...] = (4, 2, 1)
KV_CACHE_PREFERENCE_ORDER: tuple[KvCacheType, ...] = (
    KvCacheType.F16,
    KvCacheType.Q8_0,
    KvCacheType.Q4_0,
)

TENSOR_ALIGNMENT_OVERHEAD_MIB = 256
MIN_RUNTIME_SAFETY_MARGIN_MIB = 768
RUNTIME_SAFETY_MARGIN_RATIO = 0.08

_KV_BYTES_PER_ELEMENT: dict[KvCacheType, float] = {
    KvCacheType.F16: 2.0,
    KvCacheType.Q8_0: 1.0,
    KvCacheType.Q4_0: 0.5,
}

_KV_QUALITY_RANK: dict[KvCacheType, int] = {
    KvCacheType.F16: 3,
    KvCacheType.Q8_0: 2,
    KvCacheType.Q4_0: 1,
}

# Explicit quality ordering from Spec / Phase 3 requirements:
# Q8_0 > Q6_K > Q5_K_M > Q5_K_S > Q5_0 > Q4_K_M > Q4_K_S > Q4_0 >
# IQ4_NL > IQ4_XS > Q3_K_L > Q3_K_M > Q3_K_S > Q2_K
_QUANT_QUALITY_RANK: dict[str, int] = {
    "BF16": 160,
    "F16": 155,
    "Q8_0": 140,
    "Q6_K": 130,
    "Q5_K_M": 120,
    "Q5_K_S": 115,
    "Q5_0": 110,
    "Q4_K_M": 100,
    "Q4_K_S": 95,
    "Q4_0": 90,
    "IQ4_NL": 85,
    "IQ4_XS": 80,
    "Q3_K_L": 75,
    "Q3_K_M": 70,
    "Q3_K_S": 65,
    "Q2_K": 60,
    "IQ3_M": 58,
    "IQ3_S": 55,
    "IQ3_XS": 52,
    "IQ2_M": 45,
    "IQ2_S": 42,
    "IQ2_XS": 40,
    "IQ1_M": 30,
    "IQ1_S": 25,
}

_QUANT_BYTES_PER_PARAM: tuple[tuple[str, float], ...] = (
    ("BF16", 2.00),
    ("F16", 2.00),
    ("Q8", 1.06),
    ("Q6", 0.82),
    ("Q5", 0.70),
    ("Q4", 0.58),
    ("IQ4", 0.56),
    ("Q3", 0.45),
    ("IQ3", 0.43),
    ("Q2", 0.35),
    ("IQ2", 0.32),
    ("IQ1", 0.25),
)


def quant_quality_rank(quant_name: str) -> int:
    """Return a deterministic quality rank for a GGUF quantization label."""
    normalized = quant_name.strip().upper()
    if normalized in _QUANT_QUALITY_RANK:
        return _QUANT_QUALITY_RANK[normalized]
    for prefix, fallback_rank in (
        ("BF16", 160),
        ("F16", 155),
        ("Q8", 135),
        ("Q6", 125),
        ("Q5_K", 112),
        ("Q5", 108),
        ("Q4_K", 92),
        ("Q4", 88),
        ("IQ4", 78),
        ("Q3_K", 64),
        ("Q3", 62),
        ("IQ3", 50),
        ("Q2", 50),
        ("IQ2", 38),
        ("IQ1", 22),
    ):
        if normalized.startswith(prefix):
            return fallback_rank
    return 10


def estimate_weights_mib(variant: GgufQuantVariant) -> int:
    """Estimate VRAM (MiB) required for model weights and optional mmproj."""
    mmproj_bytes = variant.mmproj.size_bytes if variant.mmproj is not None else 0
    total_bytes = max(0, variant.total_size_bytes) + max(0, mmproj_bytes)
    return math.ceil(total_bytes / MIB_BYTES)


def estimate_overhead_mib(available_vram_mib: int) -> int:
    """Compute tensor alignment, CUDA/compute buffer, and safety margin overhead (MiB)."""
    if available_vram_mib <= 0:
        return TENSOR_ALIGNMENT_OVERHEAD_MIB + MIN_RUNTIME_SAFETY_MARGIN_MIB
    safety_and_cuda_mib = max(
        MIN_RUNTIME_SAFETY_MARGIN_MIB,
        math.ceil(available_vram_mib * RUNTIME_SAFETY_MARGIN_RATIO),
    )
    return TENSOR_ALIGNMENT_OVERHEAD_MIB + safety_and_cuda_mib


def _estimate_bytes_per_param(quant_name: str) -> float:
    normalized = quant_name.strip().upper()
    for prefix, bpp in _QUANT_BYTES_PER_PARAM:
        if normalized.startswith(prefix):
            return bpp
    return 0.60


def _infer_fallback_kv_dimensions(
    variant: GgufQuantVariant,
    architecture: ModelArchitectureMetadata,
) -> tuple[int, int, int]:
    """Infer conservative `(num_layers, num_kv_heads, head_dim)` when metadata is incomplete."""
    if architecture.parameter_count is not None and architecture.parameter_count > 0:
        params_b = architecture.parameter_count / 1_000_000_000.0
    else:
        bpp = _estimate_bytes_per_param(variant.quant_name)
        params_b = (max(1, variant.total_size_bytes) / bpp) / 1_000_000_000.0

    if params_b <= 2.0:
        return (24, 4, 128)
    if params_b <= 10.0:
        return (32, 8, 128)
    if params_b <= 16.0:
        return (40, 8, 128)
    if params_b <= 36.0:
        return (64, 8, 128)
    return (80, 8, 128)


def _resolve_kv_dimensions(
    variant: GgufQuantVariant,
    architecture: ModelArchitectureMetadata,
) -> tuple[int, int, int, bool]:
    """Return `(num_layers, num_kv_heads, head_dim, used_fallback)`."""
    fb_layers, fb_kv_heads, fb_head_dim = _infer_fallback_kv_dimensions(variant, architecture)
    used_fallback = False

    if architecture.num_hidden_layers is not None and architecture.num_hidden_layers > 0:
        num_layers = architecture.num_hidden_layers
    else:
        num_layers = fb_layers
        used_fallback = True

    attn_heads = (
        architecture.num_attention_heads
        if architecture.num_attention_heads is not None and architecture.num_attention_heads > 0
        else None
    )

    if architecture.num_key_value_heads is not None and architecture.num_key_value_heads > 0:
        num_kv_heads = architecture.num_key_value_heads
    elif attn_heads is not None:
        num_kv_heads = attn_heads
        used_fallback = True
    else:
        num_kv_heads = fb_kv_heads
        used_fallback = True

    if architecture.head_dim is not None and architecture.head_dim > 0:
        head_dim = architecture.head_dim
    elif (
        architecture.embedding_length is not None
        and architecture.embedding_length > 0
        and attn_heads is not None
    ):
        head_dim = max(1, architecture.embedding_length // attn_heads)
    else:
        head_dim = fb_head_dim
        used_fallback = True

    return (num_layers, num_kv_heads, head_dim, used_fallback)


def estimate_kv_cache_mib(
    variant: GgufQuantVariant,
    architecture: ModelArchitectureMetadata,
    *,
    context_length: int,
    parallel_slots: int,
    cache_type_k: KvCacheType = KvCacheType.F16,
    cache_type_v: KvCacheType = KvCacheType.F16,
) -> tuple[int, bool]:
    """Estimate KV-cache VRAM (MiB) for `context_length * parallel_slots`."""
    num_layers, num_kv_heads, head_dim, used_fallback = _resolve_kv_dimensions(
        variant,
        architecture,
    )
    total_ctx_size = max(1, context_length) * max(1, parallel_slots)
    elements = num_layers * num_kv_heads * head_dim * total_ctx_size
    bytes_k = elements * _KV_BYTES_PER_ELEMENT[cache_type_k]
    bytes_v = elements * _KV_BYTES_PER_ELEMENT[cache_type_v]
    kv_mib = math.ceil((bytes_k + bytes_v) / MIB_BYTES)
    return (kv_mib, used_fallback)


def build_candidate_contexts(model_max_context: int) -> list[int]:
    """Build descending candidate context lengths never exceeding `model_max_context`."""
    effective_max = model_max_context if model_max_context > 0 else DEFAULT_MAX_CONTEXT
    candidates = {effective_max}
    for step in CANDIDATE_CONTEXT_STEPS:
        if step <= effective_max:
            candidates.add(step)
    return sorted(candidates, reverse=True)


def _resolve_candidate_variants(descriptor: HfModelDescriptor) -> list[GgufQuantVariant]:
    complete = [v for v in descriptor.variants if v.is_complete and v.total_size_bytes > 0]
    hint = descriptor.selected_variant_hint
    if hint is None:
        return complete

    exact_matches = [
        v
        for v in complete
        if v.group_key == hint
        or v.primary_file_path == hint
        or any(entry.path == hint for entry in v.files)
    ]
    if exact_matches:
        return exact_matches

    quant_matches = [v for v in complete if v.quant_name.upper() == hint.strip().upper()]
    if quant_matches:
        return quant_matches

    incomplete_match = next(
        (
            v
            for v in descriptor.incomplete_variants
            if v.group_key == hint
            or v.primary_file_path == hint
            or any(entry.path == hint for entry in v.files)
            or v.quant_name.upper() == hint.strip().upper()
        ),
        None,
    )
    if incomplete_match is not None:
        missing = ", ".join(str(idx) for idx in incomplete_match.missing_shards) or "unknown"
        raise NoSuitableQuantError(
            summary=f"Requested variant '{hint}' is an incomplete split GGUF group.",
            cause=(
                f"Quant '{incomplete_match.quant_name}' ({incomplete_match.group_key}) "
                f"is missing shard(s): {missing}."
            ),
            suggested_fix=(
                "Select a complete quantization variant or wait until all split GGUF shards "
                "are uploaded to Hugging Face."
            ),
            runtime_may_be_active=False,
        )

    raise NoSuitableQuantError(
        summary=f"Requested variant '{hint}' was not found among complete GGUF files.",
        cause=f"Repository '{descriptor.repo_id}' has no complete variant matching '{hint}'.",
        suggested_fix=(
            "Provide a repository URL to let LocalColab choose a complete quant, "
            "or verify the file URL."
        ),
        runtime_may_be_active=False,
    )


def _evaluate_variant(
    variant: GgufQuantVariant,
    architecture: ModelArchitectureMetadata,
    *,
    available_vram_mib: int,
    model_max_context: int,
    candidate_contexts: list[int],
    runtime_info: RuntimeEnvironmentInfo | None,
) -> ServingSelectionResult | None:
    weights_mib = estimate_weights_mib(variant)
    overhead_mib = estimate_overhead_mib(available_vram_mib)

    if weights_mib + overhead_mib > available_vram_mib:
        return None

    for ctx in candidate_contexts:
        for kv_type in KV_CACHE_PREFERENCE_ORDER:
            for parallel in PARALLEL_SLOT_TARGETS:
                kv_mib, used_fallback = estimate_kv_cache_mib(
                    variant,
                    architecture,
                    context_length=ctx,
                    parallel_slots=parallel,
                    cache_type_k=kv_type,
                    cache_type_v=kv_type,
                )
                total_vram_mib = weights_mib + kv_mib + overhead_mib
                if total_vram_mib <= available_vram_mib:
                    notes: list[str] = []
                    if ctx < model_max_context:
                        notes.append(
                            f"Reduced context from {model_max_context} to {ctx} to fit "
                            f"{available_vram_mib} MiB VRAM."
                        )
                    if parallel < PARALLEL_SLOT_TARGETS[0]:
                        notes.append(
                            f"Reduced parallel_slots from {PARALLEL_SLOT_TARGETS[0]} to "
                            f"{parallel} to preserve context={ctx} within "
                            f"{available_vram_mib} MiB VRAM."
                        )
                    if kv_type != KvCacheType.F16:
                        notes.append(
                            f"Quantized KV cache to {kv_type.value} to preserve context={ctx}."
                        )
                    if used_fallback:
                        notes.append(
                            "Architecture KV dimensions were partially missing; used conservative "
                            "parameter-scale KV cache fallback estimate."
                        )
                    if runtime_info is not None:
                        notes.append(
                            f"Budgeted against runtime GPU '{runtime_info.gpu_name}' "
                            f"({available_vram_mib} MiB available)."
                        )

                    batch_size = min(2048, ctx)
                    ubatch_size = min(512, batch_size)
                    return ServingSelectionResult(
                        variant=variant,
                        context_length=ctx,
                        total_ctx_size=ctx * parallel,
                        parallel_slots=parallel,
                        gpu_layers=999,
                        cache_type_k=kv_type,
                        cache_type_v=kv_type,
                        flash_attn=True,
                        batch_size=batch_size,
                        ubatch_size=ubatch_size,
                        estimated_weights_mib=weights_mib,
                        estimated_kv_cache_mib=kv_mib,
                        estimated_overhead_mib=overhead_mib,
                        estimated_total_vram_mib=total_vram_mib,
                        available_vram_mib=available_vram_mib,
                        model_max_context=model_max_context,
                        enable_jinja=True,
                        chat_template=architecture.chat_template,
                        notes=notes,
                    )
    return None


def _selection_sort_key(result: ServingSelectionResult) -> tuple[int, int, int, int, int]:
    """Rank feasible configurations across variants per Spec 8.2/8.3."""
    return (
        result.context_length,
        result.parallel_slots,
        _KV_QUALITY_RANK[result.cache_type_k],
        quant_quality_rank(result.variant.quant_name),
        -result.estimated_total_vram_mib,
    )


def _raise_no_suitable_quant_error(
    descriptor: HfModelDescriptor,
    candidate_variants: list[GgufQuantVariant],
    *,
    available_vram_mib: int,
    model_max_context: int,
    runtime_may_be_active: bool,
) -> None:
    if not candidate_variants:
        if descriptor.incomplete_variants:
            names = ", ".join(v.quant_name for v in descriptor.incomplete_variants)
            raise NoSuitableQuantError(
                summary=(
                    f"No complete GGUF quantization variants are available for "
                    f"'{descriptor.repo_id}'."
                ),
                cause=f"Only incomplete split GGUF groups were found: {names}.",
                suggested_fix=(
                    "Choose a repository or subfolder with complete GGUF files, or wait for all "
                    "split GGUF shards to be uploaded."
                ),
                runtime_may_be_active=runtime_may_be_active,
            )
        raise NoSuitableQuantError(
            summary=(
                f"No complete GGUF quantization variants were found for '{descriptor.repo_id}'."
            ),
            cause="Zero complete GGUF variants are available for selection.",
            suggested_fix=(
                "Choose a Hugging Face repository containing complete `.gguf` quantizations."
            ),
            runtime_may_be_active=runtime_may_be_active,
        )

    smallest = min(candidate_variants, key=lambda v: v.total_size_bytes)
    min_ctx = min(MIN_FALLBACK_CONTEXT, model_max_context)
    weights_mib = estimate_weights_mib(smallest)
    weights_gib = smallest.total_size_bytes / (1024**3)
    vram_gib = available_vram_mib / 1024.0
    overhead_mib = estimate_overhead_mib(available_vram_mib)
    kv_mib, _ = estimate_kv_cache_mib(
        smallest,
        descriptor.architecture,
        context_length=min_ctx,
        parallel_slots=1,
        cache_type_k=KvCacheType.Q4_0,
        cache_type_v=KvCacheType.Q4_0,
    )
    min_required_mib = weights_mib + kv_mib + overhead_mib
    usable_mib = max(0, available_vram_mib - overhead_mib)
    limiting_factor = (
        f"Smallest variant '{smallest.quant_name}' ({weights_gib:.2f} GiB / {weights_mib} MiB) "
        f"weights alone exceed usable VRAM ({usable_mib} MiB out of {available_vram_mib} MiB "
        f"[{vram_gib:.1f} GiB] total after {overhead_mib} MiB runtime/safety overhead)."
        if weights_mib > usable_mib
        else (
            f"Smallest variant '{smallest.quant_name}' ({weights_gib:.2f} GiB / {weights_mib} MiB) "
            f"requires at least {min_required_mib} MiB "
            f"(weights={weights_mib} MiB + min_kv@{min_ctx}/p1/q4_0={kv_mib} MiB + "
            f"overhead={overhead_mib} MiB), exceeding {available_vram_mib} MiB "
            f"({vram_gib:.1f} GiB) available VRAM."
        )
    )
    raise NoSuitableQuantError(
        summary=(
            f"Model '{descriptor.repo_id}' ({smallest.quant_name}: {weights_gib:.2f} GiB / "
            f"{weights_mib} MiB) does not fit in {available_vram_mib} MiB "
            f"({vram_gib:.1f} GiB) VRAM."
        ),
        cause=limiting_factor,
        suggested_fix=(
            "Choose a smaller quantization, a smaller model, or provision a larger GPU "
            "(`--gpu L4`, `--gpu A100`, `--gpu H100`, or `--gpu G4`)."
        ),
        runtime_may_be_active=runtime_may_be_active,
    )


def select_serving_config(
    descriptor: HfModelDescriptor,
    vram_mib: int,
    *,
    runtime_info: RuntimeEnvironmentInfo | None = None,
) -> ServingSelectionResult:
    """Deterministically choose quant, context, KV-cache, and concurrency for `vram_mib`."""
    runtime_may_be_active = runtime_info is not None
    available_vram_mib = vram_mib
    if runtime_info is not None:
        if runtime_info.vram_free_mib <= 0:
            available_vram_mib = 0
        elif available_vram_mib > 0:
            available_vram_mib = min(available_vram_mib, runtime_info.vram_free_mib)
        else:
            available_vram_mib = runtime_info.vram_free_mib

    model_max_context = (
        descriptor.architecture.context_length
        if descriptor.architecture.context_length is not None
        and descriptor.architecture.context_length > 0
        else DEFAULT_MAX_CONTEXT
    )
    candidate_variants = _resolve_candidate_variants(descriptor)

    if available_vram_mib <= 0 or not candidate_variants:
        _raise_no_suitable_quant_error(
            descriptor,
            candidate_variants,
            available_vram_mib=max(0, available_vram_mib),
            model_max_context=model_max_context,
            runtime_may_be_active=runtime_may_be_active,
        )

    candidate_contexts = build_candidate_contexts(model_max_context)
    feasible_results: list[ServingSelectionResult] = []
    for variant in candidate_variants:
        evaluated = _evaluate_variant(
            variant,
            descriptor.architecture,
            available_vram_mib=available_vram_mib,
            model_max_context=model_max_context,
            candidate_contexts=candidate_contexts,
            runtime_info=runtime_info,
        )
        if evaluated is not None:
            feasible_results.append(evaluated)

    if not feasible_results:
        _raise_no_suitable_quant_error(
            descriptor,
            candidate_variants,
            available_vram_mib=available_vram_mib,
            model_max_context=model_max_context,
            runtime_may_be_active=runtime_may_be_active,
        )

    return max(feasible_results, key=_selection_sort_key)
