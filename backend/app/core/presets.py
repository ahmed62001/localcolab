from __future__ import annotations

from typing import Any

USAGE_PRESETS: dict[str, dict[str, Any]] = {
    "agent": {
        "context_size": "AUTO",
        "parallel_requests": "AUTO",
        "prompt_caching": True,
    },
    "chat": {
        "context_size": "AUTO",
        "parallel_requests": "4",
        "prompt_caching": True,
    },
}

VALID_USAGE_PRESETS = frozenset({"agent", "chat", "custom"})
PRESET_MANAGED_KEYS = ("context_size", "parallel_requests", "prompt_caching")


def apply_preset_settings(current_settings: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Normalize a settings patch against usage presets.

    - Choosing a named preset ('agent' or 'chat') expands its defaults into the patch
      so the underlying options are always explicitly stored and visible. If the caller
      also passes a conflicting managed key in the same patch, mark 'custom'.
    - Manually editing any managed key without choosing a named preset marks
      usage_preset as 'custom' when the resulting values diverge from the active preset.
    - Non-preset keys (e.g. gpu_selection, theme, language) are preserved unchanged.
    """
    normalized = dict(patch)
    requested_preset = normalized.get("usage_preset")

    if requested_preset in USAGE_PRESETS:
        defaults = USAGE_PRESETS[requested_preset]
        merged: dict[str, Any] = dict(defaults)
        diverged = False
        for key in PRESET_MANAGED_KEYS:
            if key in normalized:
                val = bool(normalized[key]) if key == "prompt_caching" else normalized[key]
                merged[key] = val
                if val != defaults[key]:
                    diverged = True
        normalized.update(merged)
        normalized["usage_preset"] = "custom" if diverged else requested_preset
        return normalized

    if any(key in normalized for key in PRESET_MANAGED_KEYS):
        if requested_preset == "custom":
            return normalized
        active_preset = current_settings.get("usage_preset") or "agent"
        if active_preset in USAGE_PRESETS:
            defaults = USAGE_PRESETS[active_preset]
            resulting = {
                key: (
                    bool(normalized[key])
                    if key == "prompt_caching" and key in normalized
                    else normalized.get(key, current_settings.get(key, defaults[key]))
                )
                for key in PRESET_MANAGED_KEYS
            }
            if any(resulting[key] != defaults[key] for key in PRESET_MANAGED_KEYS):
                normalized["usage_preset"] = "custom"
        else:
            normalized["usage_preset"] = "custom"

    return normalized
