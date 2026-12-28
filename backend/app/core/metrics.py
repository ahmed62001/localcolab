from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

# Rough public reference ranges (compute units / hour).
# Google Colab does not expose exact compute-unit consumption; actual rates vary by demand and tier.
GPU_CU_ESTIMATE_RANGES: dict[str, tuple[float, float]] = {
    "T4": (1.5, 2.5),
    "L4": (4.0, 6.0),
    "A100": (10.0, 15.0),
}

COST_ESTIMATE_DISCLAIMER = (
    "Rough estimate only — Colab does not expose exact compute-unit usage."
)


def resolve_gpu_tier(gpu: str | None, gpu_name: str | None = None) -> str | None:
    """Normalize a GPU tier or nvidia-smi GPU name to 'A100', 'L4', 'T4', or None."""
    for raw in (gpu, gpu_name):
        upper = (raw or "").strip().upper()
        if not upper:
            continue
        if upper == "A100" or "A100" in upper:
            return "A100"
        if upper == "L4" or "L4" in upper:
            return "L4"
        if upper == "T4" or "T4" in upper:
            return "T4"
    return None


def compute_session_metrics_summary(
    session: dict[str, Any],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute elapsed time and a clearly labeled rough compute-unit estimate range."""
    status = str(session.get("status") or "idle")
    gpu_tier = resolve_gpu_tier(session.get("gpu"), session.get("gpu_name"))
    started_raw = session.get("started_at")
    elapsed_seconds = 0

    if status in {"running", "reconnecting"} and started_raw:
        try:
            started_dt = datetime.fromisoformat(str(started_raw).replace("Z", "+00:00"))
            if started_dt.tzinfo is None:
                started_dt = started_dt.replace(tzinfo=timezone.utc)
            current = now or datetime.now(timezone.utc)
            if current.tzinfo is None:
                current = current.replace(tzinfo=timezone.utc)
            elapsed_seconds = max(0, int((current - started_dt).total_seconds()))
        except (TypeError, ValueError):
            elapsed_seconds = 0

    rate_range = GPU_CU_ESTIMATE_RANGES.get(gpu_tier) if gpu_tier else None
    rate_min = rate_range[0] if rate_range else None
    rate_max = rate_range[1] if rate_range else None

    estimate_min_cu: float | None = None
    estimate_max_cu: float | None = None
    if elapsed_seconds > 0 and rate_range is not None:
        hours = elapsed_seconds / 3600.0
        estimate_min_cu = round(hours * rate_range[0], 2)
        estimate_max_cu = round(hours * rate_range[1], 2)

    return {
        "elapsed_seconds": elapsed_seconds,
        "gpu_tier": gpu_tier,
        "is_estimate": True,
        "rate_min_per_hour": rate_min,
        "rate_max_per_hour": rate_max,
        "estimate_min_cu": estimate_min_cu,
        "estimate_max_cu": estimate_max_cu,
        "disclaimer": COST_ESTIMATE_DISCLAIMER,
    }
