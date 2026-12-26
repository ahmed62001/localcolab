from __future__ import annotations

from typing import Any

# Curated static GGUF recommendations verified against Hugging Face API metadata
# (https://huggingface.co/api/models/<repo>?blobs=true and base config.json).
RECOMMENDATIONS_VERIFIED_DATE = "2026-12-22"

GPU_TIER_VRAM_GB: dict[str, float] = {
    "T4": 15.0,
    "L4": 24.0,
}

# Constants kept aligned with backend/app/agent/bootstrap_template.py dynamic sizing math.
COMPUTE_BUFFER_GB = 0.75
SAFETY_MARGIN_GB = 0.75
KV_CACHE_TYPE_BYTES: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}
DEFAULT_KV_CACHE_TYPE = "q8_0"
ALL_CONTEXT_STEPS = (8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144)
AGENT_COMFORT_FLOOR = 65536
MIN_RECOMMENDED_CONTEXT = 16384

CURATED_MODELS: list[dict[str, Any]] = [
    {
        "name": "Qwen3.5 9B",
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "filename": "Qwen3.5-9B-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 5680522464,
        "tag": "agent",
        "family": "Qwen",
        "badge": "Q3",
        "categories": ["coding", "chat"],
        "traits": "Hybrid · Long context",
        "description": "Hybrid attention architecture with strong reasoning, coding, and long-context chat.",
        "layers": 32,
        "kv_heads": 4,
        "k_head_dim": 256,
        "v_head_dim": 256,
        "full_attention_interval": 4,
        "native_context": 262144,
    },
    {
        "name": "Qwen2.5 Coder 7B",
        "repo_id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        "filename": "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 4683073536,
        "tag": "coding",
        "family": "Qwen",
        "badge": "QC",
        "categories": ["coding"],
        "traits": "Fast · Code",
        "description": "Purpose-built code generation, editing, and completion model that runs fast on T4.",
        "layers": 28,
        "kv_heads": 4,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 131072,
    },
    {
        "name": "Llama 3.1 8B Instruct",
        "repo_id": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "filename": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 4920739232,
        "tag": "chat",
        "family": "Meta",
        "badge": "L3",
        "categories": ["chat"],
        "traits": "General · Tool use",
        "description": "Fast, reliable general-purpose chat, instruction following, and tool calling.",
        "layers": 32,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 131072,
    },
    {
        "name": "Gemma 3 4B",
        "repo_id": "unsloth/gemma-3-4b-it-GGUF",
        "filename": "gemma-3-4b-it-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 2489894016,
        "tag": "vision",
        "family": "Google",
        "badge": "G3",
        "categories": ["chat", "vision", "small"],
        "traits": "Light · Multimodal",
        "description": "Lightweight multimodal-ready Google model for fast chat and low VRAM headroom.",
        "layers": 34,
        "kv_heads": 4,
        "k_head_dim": 256,
        "v_head_dim": 256,
        "full_attention_interval": None,
        "native_context": 131072,
    },
    {
        "name": "Mistral 7B Instruct v0.3",
        "repo_id": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        "filename": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 4372812000,
        "tag": "chat",
        "family": "Mistral",
        "badge": "M7",
        "categories": ["coding", "chat"],
        "traits": "Fast · General",
        "description": "Balanced 7B instruction model for general chat, summarization, and light coding.",
        "layers": 32,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 32768,
    },
    {
        "name": "Qwen3 8B",
        "repo_id": "unsloth/Qwen3-8B-GGUF",
        "filename": "Qwen3-8B-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 5027784512,
        "tag": "chat",
        "family": "Qwen",
        "badge": "Q3",
        "categories": ["chat"],
        "traits": "Reasoning · Chat",
        "description": "Versatile Qwen3 model balancing reasoning quality, speed, and T4 compatibility.",
        "layers": 36,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 40960,
    },
    {
        "name": "Qwen2.5 3B Instruct",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 2104932768,
        "tag": "chat",
        "family": "Qwen",
        "badge": "Q2",
        "categories": ["chat", "small"],
        "traits": "Compact · Fast",
        "description": "Small, fast instruction model with generous VRAM headroom for multi-slot chat.",
        "layers": 36,
        "kv_heads": 2,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 32768,
    },
    {
        "name": "Qwen2.5 Coder 14B",
        "repo_id": "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        "filename": "qwen2.5-coder-14b-instruct-q4_k_m.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 8988110272,
        "tag": "coding",
        "family": "Qwen",
        "badge": "QC",
        "categories": ["coding"],
        "traits": "Repo-scale · Code",
        "description": "Stronger 14B coding model suited for repo-level tasks and refactoring.",
        "layers": 48,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 131072,
    },
    {
        "name": "DeepSeek R1 Distill 14B",
        "repo_id": "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "filename": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 8988110240,
        "tag": "agent",
        "family": "DeepSeek",
        "badge": "R1",
        "categories": ["coding", "chat"],
        "traits": "Reasoning · Math",
        "description": "Reasoning-distilled 14B model tuned for math, logic, and step-by-step analysis.",
        "layers": 48,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 131072,
    },
    {
        "name": "Phi-4 14B",
        "repo_id": "bartowski/phi-4-GGUF",
        "filename": "phi-4-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 9053114816,
        "tag": "chat",
        "family": "Microsoft",
        "badge": "P4",
        "categories": ["chat"],
        "traits": "Reasoning · Science",
        "description": "Compact Microsoft reasoning model with strong math, STEM, and structured output.",
        "layers": 40,
        "kv_heads": 10,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 16384,
    },
    {
        "name": "Mistral Small 24B",
        "repo_id": "unsloth/Mistral-Small-24B-Instruct-2501-GGUF",
        "filename": "Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 14333909248,
        "tag": "chat",
        "family": "Mistral",
        "badge": "MS",
        "categories": ["chat"],
        "traits": "Multilingual · L4",
        "description": "Powerful 24B multilingual model; requires an L4 GPU for safe KV-cache headroom.",
        "layers": 40,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 32768,
    },
    {
        "name": "Qwen3.5 27B",
        "repo_id": "unsloth/Qwen3.5-27B-GGUF",
        "filename": "Qwen3.5-27B-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 16740812704,
        "tag": "agent",
        "family": "Qwen",
        "badge": "Q3",
        "categories": ["coding", "chat"],
        "traits": "Hybrid · L4",
        "description": "High-capacity hybrid Qwen3.5 model designed for L4 long-context agent workflows.",
        "layers": 64,
        "kv_heads": 4,
        "k_head_dim": 256,
        "v_head_dim": 256,
        "full_attention_interval": 4,
        "native_context": 262144,
    },
    {
        "name": "Qwen3 30B-A3B (MoE)",
        "repo_id": "unsloth/Qwen3-30B-A3B-GGUF",
        "filename": "Qwen3-30B-A3B-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 18556686912,
        "tag": "chat",
        "family": "Qwen",
        "badge": "Q3",
        "categories": ["chat"],
        "traits": "MoE · Fast L4",
        "description": "Sparse mixture-of-experts model delivering fast token throughput on L4 GPUs.",
        "layers": 48,
        "kv_heads": 4,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 40960,
    },
    {
        "name": "Qwen2.5 Coder 32B",
        "repo_id": "Qwen/Qwen2.5-Coder-32B-Instruct-GGUF",
        "filename": "qwen2.5-coder-32b-instruct-q4_k_m.gguf",
        "quant": "Q4_K_M",
        "size_bytes": 19851335872,
        "tag": "coding",
        "family": "Qwen",
        "badge": "QC",
        "categories": ["coding"],
        "traits": "Flagship · Code",
        "description": "Flagship open coding model for complex software tasks on L4 GPUs.",
        "layers": 64,
        "kv_heads": 8,
        "k_head_dim": 128,
        "v_head_dim": 128,
        "full_attention_interval": None,
        "native_context": 131072,
    },
]


def _round_down_context(raw_tokens: int, native_context: int | None = None) -> int:
    capped = int(raw_tokens)
    if native_context and int(native_context) > 0:
        capped = min(capped, int(native_context))
    chosen: int | None = None
    for step in ALL_CONTEXT_STEPS:
        if step <= capped:
            chosen = step
        else:
            break
    if chosen is not None:
        return chosen
    floor = ALL_CONTEXT_STEPS[0]
    if native_context and int(native_context) > 0:
        return min(floor, int(native_context))
    return floor


def _select_auto_parallel(total_context: int) -> int:
    if total_context >= 4 * AGENT_COMFORT_FLOOR:
        return 4
    if total_context >= 2 * AGENT_COMFORT_FLOOR:
        return 2
    return 1


def estimate_model_fit(
    entry: dict[str, Any],
    tier_vram_gb: float,
    kv_cache_type: str = DEFAULT_KV_CACHE_TYPE,
) -> dict[str, Any] | None:
    """Estimate VRAM headroom and expected dynamic context for a model on a GPU tier.

    Returns None when the model exceeds VRAM headroom or cannot reach MIN_RECOMMENDED_CONTEXT.
    """
    size_bytes = int(entry.get("size_bytes") or 0)
    if size_bytes <= 0:
        return None
    size_gb = size_bytes / (1024 ** 3)
    budget_gb = float(tier_vram_gb) - size_gb - COMPUTE_BUFFER_GB - SAFETY_MARGIN_GB
    if budget_gb <= 0:
        return None

    bpe = float(KV_CACHE_TYPE_BYTES.get(str(kv_cache_type or DEFAULT_KV_CACHE_TYPE).lower(), 2.0))
    layers = int(entry["layers"])
    fai = entry.get("full_attention_interval")
    kv_layers = max(1, layers // int(fai)) if fai and int(fai) >= 2 else layers
    kv_heads = int(entry["kv_heads"])
    head_dim_sum = int(entry["k_head_dim"]) + int(entry["v_head_dim"])
    kv_bytes_per_token = kv_layers * kv_heads * head_dim_sum * bpe
    if kv_bytes_per_token <= 0:
        return None

    raw_max_ctx = int((budget_gb * (1024 ** 3)) // kv_bytes_per_token)
    if raw_max_ctx < MIN_RECOMMENDED_CONTEXT:
        return None

    native_context = entry.get("native_context")
    expected_context = _round_down_context(raw_max_ctx, native_context=native_context)
    if expected_context < MIN_RECOMMENDED_CONTEXT:
        return None

    expected_parallel = _select_auto_parallel(expected_context)
    return {
        "size_gb": round(size_gb, 2),
        "vram_headroom_gb": round(budget_gb, 2),
        "expected_context": expected_context,
        "expected_parallel": expected_parallel,
        "expected_per_slot_context": expected_context // max(1, expected_parallel),
        "kv_bytes_per_token": round(kv_bytes_per_token, 1),
        "kv_cache_type": str(kv_cache_type or DEFAULT_KV_CACHE_TYPE).lower(),
    }


def _enrich_base_fields(entry: dict[str, Any], fit_t4: dict[str, Any] | None, fit_l4: dict[str, Any] | None) -> dict[str, Any]:
    size_bytes = int(entry["size_bytes"])
    return {
        "name": entry["name"],
        "repo_id": entry["repo_id"],
        "filename": entry["filename"],
        "quant": entry["quant"],
        "size_bytes": size_bytes,
        "tag": entry.get("tag", "chat"),
        "family": entry.get("family", ""),
        "badge": entry.get("badge", entry["name"][:2].upper()),
        "categories": list(entry.get("categories") or [entry.get("tag", "chat")]),
        "traits": entry.get("traits", ""),
        "description": entry.get("description", ""),
        "native_context": int(entry.get("native_context") or 0),
        "fits_t4": fit_t4 is not None,
        "fits_l4": fit_l4 is not None,
    }


def get_recommendations_for_tier(
    gpu: str | None = None,
    *,
    allocated_gpu: str | None = None,
    catalog: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return curated GGUF models that fit the requested or allocated GPU tier."""
    req_raw = (gpu or "").strip().upper()
    alloc_raw = (allocated_gpu or "").strip().upper()
    requested_tier = req_raw if req_raw in ("T4", "L4", "AUTO") else (alloc_raw if alloc_raw in ("T4", "L4") else "AUTO")

    if requested_tier == "L4":
        effective_tier = "L4"
    elif requested_tier == "T4":
        effective_tier = "T4"
    else:
        effective_tier = "L4" if alloc_raw == "L4" else "T4"

    vram_gb = GPU_TIER_VRAM_GB[effective_tier]
    source_catalog = CURATED_MODELS if catalog is None else catalog

    items: list[dict[str, Any]] = []
    full_catalog: list[dict[str, Any]] = []
    for entry in source_catalog:
        fit_t4 = estimate_model_fit(entry, GPU_TIER_VRAM_GB["T4"])
        fit_l4 = estimate_model_fit(entry, GPU_TIER_VRAM_GB["L4"])
        fit = fit_l4 if effective_tier == "L4" else fit_t4
        base = _enrich_base_fields(entry, fit_t4, fit_l4)
        size_gb = round(base["size_bytes"] / (1024 ** 3), 2)
        vram_pct = round((size_gb / vram_gb) * 100) if vram_gb > 0 else 0

        if fit is not None:
            enriched = {
                **base,
                **fit,
                "vram_pct": vram_pct,
                "fits_gpu": True,
            }
            items.append(enriched)
            full_catalog.append(enriched)
        else:
            headroom_gb = round(vram_gb - size_gb - COMPUTE_BUFFER_GB - SAFETY_MARGIN_GB, 2)
            full_catalog.append({
                **base,
                "size_gb": size_gb,
                "vram_headroom_gb": headroom_gb,
                "expected_context": base["native_context"],
                "expected_parallel": 0,
                "expected_per_slot_context": 0,
                "vram_pct": vram_pct,
                "fits_gpu": False,
            })

    if effective_tier == "L4":
        items.sort(key=lambda item: item["size_bytes"], reverse=True)

    return {
        "requested_tier": requested_tier,
        "effective_tier": effective_tier,
        "vram_gb": vram_gb,
        "verified_date": RECOMMENDATIONS_VERIFIED_DATE,
        "items": items,
        "catalog": full_catalog,
    }
