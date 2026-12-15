"""Deterministic unit tests for quantization, context, KV-cache, and concurrency selection."""

from __future__ import annotations

import pytest

from localcolab.errors import NoSuitableQuantError
from localcolab.protocol import (
    GgufFileEntry,
    GgufQuantVariant,
    HfInputKind,
    HfModelDescriptor,
    KvCacheType,
    MmprojFileEntry,
    ModelArchitectureMetadata,
    ParsedHfInput,
    RuntimeEnvironmentInfo,
)
from localcolab.quant_selection import (
    MIB_BYTES,
    build_candidate_contexts,
    estimate_kv_cache_mib,
    estimate_overhead_mib,
    estimate_weights_mib,
    quant_quality_rank,
    select_serving_config,
)


def _make_variant(
    quant_name: str,
    size_mib: int,
    *,
    is_complete: bool = True,
    mmproj_mib: int | None = None,
    group_key: str | None = None,
) -> GgufQuantVariant:
    key = group_key or f"model-{quant_name}"
    filename = f"{key}.gguf"
    mmproj = (
        MmprojFileEntry(
            path="mmproj-f16.gguf",
            size_bytes=mmproj_mib * MIB_BYTES,
            download_url="https://huggingface.co/org/repo/resolve/main/mmproj-f16.gguf",
            precision_hint="f16",
        )
        if mmproj_mib is not None
        else None
    )
    return GgufQuantVariant(
        quant_name=quant_name,
        group_key=key,
        files=[
            GgufFileEntry(
                path=filename,
                size_bytes=size_mib * MIB_BYTES,
                download_url=f"https://huggingface.co/org/repo/resolve/main/{filename}",
            )
        ],
        total_size_bytes=size_mib * MIB_BYTES,
        is_split=False,
        is_complete=is_complete,
        missing_shards=[] if is_complete else [2],
        primary_file_path=filename,
        mmproj=mmproj,
    )


def _make_descriptor(
    variants: list[GgufQuantVariant],
    *,
    architecture: ModelArchitectureMetadata | None = None,
    incomplete_variants: list[GgufQuantVariant] | None = None,
    selected_variant_hint: str | None = None,
) -> HfModelDescriptor:
    return HfModelDescriptor(
        parsed_input=ParsedHfInput(
            raw_input="org/model-gguf",
            kind=HfInputKind.REPO_ID,
            repo_id="org/model-gguf",
        ),
        repo_id="org/model-gguf",
        revision="main",
        variants=variants,
        incomplete_variants=incomplete_variants or [],
        architecture=architecture
        or ModelArchitectureMetadata(
            architecture="llama",
            context_length=32768,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            embedding_length=4096,
            chat_template="{% for m in messages %}{{ m.content }}{% endfor %}",
            has_tool_use_template=True,
        ),
        selected_variant_hint=selected_variant_hint,
    )


def test_vram_budget_constants_and_weights_with_mmproj() -> None:
    t4_vram_mib = 15360
    overhead_mib = estimate_overhead_mib(t4_vram_mib)
    usable_mib = t4_vram_mib - overhead_mib
    assert 13500 <= usable_mib <= 14000

    variant = _make_variant("Q4_K_M", size_mib=4096, mmproj_mib=512)
    assert estimate_weights_mib(variant) == 4608


def test_kv_cache_estimation_exact_and_fallback_metadata() -> None:
    variant = _make_variant("Q4_K_M", size_mib=4500)
    arch = ModelArchitectureMetadata(
        context_length=32768,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
    )
    # 2 * 32 * 8 * 128 * (8192 * 4) * 2 bytes = 4096 MiB
    kv_f16, used_fallback = estimate_kv_cache_mib(
        variant,
        arch,
        context_length=8192,
        parallel_slots=4,
        cache_type_k=KvCacheType.F16,
        cache_type_v=KvCacheType.F16,
    )
    assert not used_fallback
    assert kv_f16 == 4096

    kv_q8, _ = estimate_kv_cache_mib(
        variant,
        arch,
        context_length=8192,
        parallel_slots=4,
        cache_type_k=KvCacheType.Q8_0,
        cache_type_v=KvCacheType.Q8_0,
    )
    assert kv_q8 == 2048

    kv_q4, _ = estimate_kv_cache_mib(
        variant,
        arch,
        context_length=8192,
        parallel_slots=4,
        cache_type_k=KvCacheType.Q4_0,
        cache_type_v=KvCacheType.Q4_0,
    )
    assert kv_q4 == 1024

    # Missing metadata uses conservative fallback and still scales with ctx & parallel
    missing_arch = ModelArchitectureMetadata()
    kv_small, fb1 = estimate_kv_cache_mib(
        variant, missing_arch, context_length=2048, parallel_slots=1, cache_type_k=KvCacheType.F16
    )
    kv_large, fb2 = estimate_kv_cache_mib(
        variant, missing_arch, context_length=8192, parallel_slots=4, cache_type_k=KvCacheType.F16
    )
    assert fb1 and fb2
    assert kv_small > 0
    assert kv_large == kv_small * 16


def test_kv_cache_derives_head_dim_from_embedding_length() -> None:
    variant = _make_variant("Q4_K_M", size_mib=4500)
    arch = ModelArchitectureMetadata(
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        embedding_length=4096,  # 4096 // 32 = 128
    )
    kv_mib, used_fallback = estimate_kv_cache_mib(
        variant,
        arch,
        context_length=8192,
        parallel_slots=4,
        cache_type_k=KvCacheType.F16,
        cache_type_v=KvCacheType.F16,
    )
    assert not used_fallback
    assert kv_mib == 4096


def test_candidate_contexts_never_exceed_model_max() -> None:
    assert build_candidate_contexts(32768) == [32768, 16384, 8192, 4096, 2048]
    assert build_candidate_contexts(40960) == [40960, 32768, 16384, 8192, 4096, 2048]
    assert build_candidate_contexts(8192) == [8192, 4096, 2048]
    assert build_candidate_contexts(1024) == [1024]


def test_parallelism_reduces_before_context_under_memory_pressure() -> None:
    # Architecture: 32 layers, 8 kv heads, 128 head_dim =>
    # At ctx=32768:
    #   parallel=4 F16 => 16384 MiB KV
    #   parallel=2 F16 => 8192 MiB KV
    #   parallel=1 F16 => 4096 MiB KV
    #   parallel=1 Q8  => 2048 MiB KV
    #   parallel=1 Q4  => 1024 MiB KV
    variant = _make_variant("Q4_K_M", size_mib=4000)
    descriptor = _make_descriptor([variant])

    # Budget enough for 4000 + 8192 + overhead (~1485) = 13677, not enough for 4000 + 16384 + 1485
    # On T4 (15360 MiB), usable = 13875 MiB:
    result_p2 = select_serving_config(descriptor, 15360)
    assert result_p2.context_length == 32768
    assert result_p2.parallel_slots == 2
    assert result_p2.total_ctx_size == 65536
    assert result_p2.cache_type_k == KvCacheType.F16

    # Tighter VRAM: 10000 MiB (overhead = 256 + 800 = 1056 => usable = 8944 MiB)
    # weights=4000 => 4944 MiB left for KV => parallel=1 F16 (4096 MiB) fits at ctx=32768!
    result_p1 = select_serving_config(descriptor, 10000)
    assert result_p1.context_length == 32768
    assert result_p1.parallel_slots == 1
    assert result_p1.cache_type_k == KvCacheType.F16

    # Even tighter VRAM: 7500 MiB (overhead = 256 + 768 = 1024 => usable = 6476 MiB)
    # weights=4000 => 2476 MiB left for KV => parallel=1 Q8_0 (2048 MiB) fits at ctx=32768!
    result_q8 = select_serving_config(descriptor, 7500)
    assert result_q8.context_length == 32768
    assert result_q8.parallel_slots == 1
    assert result_q8.cache_type_k == KvCacheType.Q8_0

    # Even tighter VRAM: 6200 MiB (overhead = 1024 => usable = 5176 MiB)
    # weights=4000 => 1176 MiB left for KV => parallel=1 Q4_0 (1024 MiB) fits at ctx=32768!
    result_q4 = select_serving_config(descriptor, 6200)
    assert result_q4.context_length == 32768
    assert result_q4.parallel_slots == 1
    assert result_q4.cache_type_k == KvCacheType.Q4_0

    # Too tight for ctx=32768 even with Q4_0 (needs 5024 usable):
    # 5800 MiB (usable = 4776 MiB, left = 776 MiB) -> drops ctx to 16384!
    # At ctx=16384, Q4_0 p=1 needs 512 MiB (fits!).
    result_ctx16k = select_serving_config(descriptor, 5800)
    assert result_ctx16k.context_length == 16384
    assert result_ctx16k.parallel_slots == 1
    assert result_ctx16k.cache_type_k == KvCacheType.Q4_0


def test_never_exceeds_model_supported_context_and_defaults_to_32768() -> None:
    variant = _make_variant("Q4_K_M", size_mib=2000)
    desc_8k = _make_descriptor(
        [variant],
        architecture=ModelArchitectureMetadata(
            context_length=8192,
            num_hidden_layers=24,
            num_key_value_heads=8,
            head_dim=128,
        ),
    )
    res_8k = select_serving_config(desc_8k, 40960)
    assert res_8k.context_length == 8192
    assert res_8k.model_max_context == 8192
    assert res_8k.parallel_slots == 4

    desc_none = _make_descriptor(
        [variant],
        architecture=ModelArchitectureMetadata(context_length=None),
    )
    res_none = select_serving_config(desc_none, 81920)
    assert res_none.context_length == 32768
    assert res_none.model_max_context == 32768


def test_variant_ranking_prefers_context_then_parallel_then_quant_quality() -> None:
    # Verify explicit quality order
    ordered = [
        "Q8_0",
        "Q6_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q5_0",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_0",
        "IQ4_NL",
        "IQ4_XS",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K",
    ]
    ranks = [quant_quality_rank(q) for q in ordered]
    assert ranks == sorted(ranks, reverse=True)

    # On plenty of VRAM (A100 40960 MiB), all achieve ctx=32768, parallel=4, F16 -> Q8_0 wins
    variants = [
        _make_variant("Q2_K", size_mib=2500),
        _make_variant("Q4_K_M", size_mib=4500),
        _make_variant("Q6_K", size_mib=6500),
        _make_variant("Q8_0", size_mib=8000),
    ]
    res_a100 = select_serving_config(_make_descriptor(variants), 40960)
    assert res_a100.variant.quant_name == "Q8_0"
    assert res_a100.context_length == 32768
    assert res_a100.parallel_slots == 4

    # On T4 (15360 MiB, usable=13875 MiB):
    # - Q8_0 (8000 MiB) leaves 5875 MiB => at 32768 max is parallel=1 F16 (4096 MiB)
    # - Q4_K_M (4500 MiB) leaves 9375 MiB => at 32768 achieves parallel=2 F16 (8192 MiB)
    # - Q2_K (2500 MiB) leaves 11375 MiB => max parallel=2 F16 (8192 MiB; p=4 needs 16384)
    # So Q4_K_M beats Q8_0 (parallel=2 > 1 at ctx=32768) and Q2_K (higher quant quality).
    res_t4 = select_serving_config(_make_descriptor(variants), 15360)
    assert res_t4.variant.quant_name == "Q4_K_M"
    assert res_t4.context_length == 32768
    assert res_t4.parallel_slots == 2
    assert res_t4.enable_jinja is True
    assert res_t4.chat_template is not None


def test_ignores_incomplete_variants_and_honors_selected_variant_hint() -> None:
    incomplete_q8 = _make_variant("Q8_0", size_mib=8000, is_complete=False)
    complete_q4 = _make_variant("Q4_K_M", size_mib=4500, is_complete=True)
    complete_q3 = _make_variant("Q3_K_M", size_mib=3500, is_complete=True)

    desc = _make_descriptor(
        [incomplete_q8, complete_q4, complete_q3],
        incomplete_variants=[incomplete_q8],
        selected_variant_hint="model-Q3_K_M.gguf",
    )
    result = select_serving_config(desc, 40960)
    assert result.variant.quant_name == "Q3_K_M"

    # If hinted variant doesn't fit, must raise NoSuitableQuantError instead of picking Q3_K_M
    big_q8 = _make_variant("Q8_0", size_mib=18000, is_complete=True)
    desc_big_hint = _make_descriptor(
        [big_q8, complete_q3],
        selected_variant_hint="model-Q8_0.gguf",
    )
    with pytest.raises(NoSuitableQuantError) as exc_info:
        select_serving_config(desc_big_hint, 15360)
    assert "Q8_0" in (exc_info.value.cause or "")
    assert exc_info.value.runtime_may_be_active is False

    # Hinted incomplete variant raises NoSuitableQuantError mentioning incomplete shards
    desc_incomplete_hint = _make_descriptor(
        [complete_q4],
        incomplete_variants=[incomplete_q8],
        selected_variant_hint="model-Q8_0.gguf",
    )
    with pytest.raises(NoSuitableQuantError) as exc_incomplete:
        select_serving_config(desc_incomplete_hint, 40960)
    assert "incomplete" in exc_incomplete.value.summary.lower()


def test_runtime_info_caps_available_vram_and_sets_active_flag_on_error() -> None:
    variant = _make_variant("Q4_K_M", size_mib=12000)
    descriptor = _make_descriptor([variant])
    runtime_info = RuntimeEnvironmentInfo(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        vram_total_mib=15360,
        vram_free_mib=10000,
        driver_version="550.54",
        cuda_version="12.4",
        ram_available_mib=12000,
        disk_free_mib=50000,
    )
    with pytest.raises(NoSuitableQuantError) as exc_info:
        select_serving_config(descriptor, 15360, runtime_info=runtime_info)
    assert exc_info.value.runtime_may_be_active is True
    assert "10000 MiB" in exc_info.value.summary


def test_no_suitable_quant_error_when_only_incomplete_or_too_large() -> None:
    incomplete = _make_variant("Q4_K_M", size_mib=4500, is_complete=False)
    desc_incomplete = _make_descriptor([], incomplete_variants=[incomplete])
    with pytest.raises(NoSuitableQuantError) as exc_inc:
        select_serving_config(desc_incomplete, 15360)
    assert "incomplete" in (exc_inc.value.cause or "").lower()

    huge = _make_variant("Q4_K_M", size_mib=40000)
    desc_huge = _make_descriptor([huge])
    with pytest.raises(NoSuitableQuantError) as exc_huge:
        select_serving_config(desc_huge, 15360)
    assert "exceed" in (exc_huge.value.cause or "").lower()
    assert "--gpu" in exc_huge.value.suggested_fix


def test_small_context_batch_clamping_and_zero_vram_guard() -> None:
    variant = _make_variant("q4_k_m", size_mib=1024)
    desc = _make_descriptor(
        [variant],
        architecture=ModelArchitectureMetadata(
            context_length=1024,
            num_hidden_layers=16,
            num_key_value_heads=4,
            head_dim=64,
        ),
    )
    res = select_serving_config(desc, 15360)
    assert res.context_length == 1024
    assert res.batch_size == 1024
    assert res.ubatch_size == 512
    assert quant_quality_rank("q4_k_m") == quant_quality_rank("Q4_K_M")
    assert quant_quality_rank("UNKNOWN_QUANT") < quant_quality_rank("Q2_K")

    with pytest.raises(NoSuitableQuantError):
        select_serving_config(desc, 0)
