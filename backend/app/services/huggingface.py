from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from app.core.security import validate_repo_id

logger = logging.getLogger("localcolab.huggingface")


class HuggingFaceError(RuntimeError):
    pass


_QUANT_FALLBACK_ORDER = (
    "Q4_K_S",
    "Q4_0",
    "IQ4_XS",
    "Q5_K_S",
    "Q5_K_M",
    "Q3_K_M",
    "Q6_K",
    "Q8_0",
    "Q2_K",
)

_QUANT_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|FP16|FP32)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_QUANT_FAMILY_RE = re.compile(r"^I?(Q\d+)", re.IGNORECASE)
_MMPROJ_INFIX_RE = re.compile(r"[-_.]mmproj(?:[-_.]|\.gguf$)", re.IGNORECASE)


def is_mmproj_filename(filename: str) -> bool:
    """Return True iff filename is a GGUF multimodal projector (mmproj) file."""
    if not isinstance(filename, str):
        return False
    low = filename.lower()
    if not low.endswith(".gguf"):
        return False
    basename = filename.rsplit("/", 1)[-1]
    base_low = basename.lower()
    return base_low.startswith("mmproj") or bool(_MMPROJ_INFIX_RE.search(basename))


def extract_quant_and_family(filename: str | None) -> tuple[str | None, str | None]:
    """Extract normalized quant label and family (e.g. ('Q4_K_M', 'Q4')) from a filename or quant."""
    if not filename:
        return None, None
    basename = str(filename).rsplit("/", 1)[-1]
    if basename.lower().endswith(".gguf"):
        basename = basename[:-5]
    match = _QUANT_TOKEN_RE.search(basename)
    if not match:
        return None, None
    exact = match.group(1).upper()
    if exact == "FP16":
        exact = "F16"
    elif exact == "FP32":
        exact = "F32"
    fam_match = _QUANT_FAMILY_RE.match(exact)
    family = fam_match.group(1).upper() if fam_match else exact
    return exact, family


def _mmproj_size_sort_key(item: dict[str, Any]) -> tuple[bool, int, str]:
    raw_size = item.get("size_bytes")
    has_size = (
        isinstance(raw_size, (int, float))
        and not isinstance(raw_size, bool)
        and raw_size > 0
    )
    return (
        not has_size,
        int(raw_size) if has_size else 0,
        str(item.get("filename") or "").lower(),
    )


def select_mmproj(
    mmproj_files: list[dict[str, Any]],
    *,
    selected_filename: str | None = None,
    selected_quant: str | None = None,
    repo_id: str | None = None,
) -> dict[str, Any] | None:
    """Deterministically select one mmproj file (exact quant > quant family > smallest)."""
    if not mmproj_files:
        return None
    if len(mmproj_files) == 1:
        return dict(mmproj_files[0])

    if selected_filename and selected_filename != "__auto__":
        target_exact, target_family = extract_quant_and_family(selected_filename)
    else:
        target_exact, target_family = extract_quant_and_family(selected_quant)

    chosen: dict[str, Any] | None = None
    reason = "smallest_variant"

    if target_exact:
        exact_matches = [
            item
            for item in mmproj_files
            if extract_quant_and_family(item.get("filename"))[0] == target_exact
        ]
        if exact_matches:
            exact_matches.sort(key=_mmproj_size_sort_key)
            chosen = exact_matches[0]
            reason = f"matched_quant:{target_exact}"

    if chosen is None and target_family:
        family_matches = [
            item
            for item in mmproj_files
            if extract_quant_and_family(item.get("filename"))[1] == target_family
        ]
        if family_matches:
            family_matches.sort(key=_mmproj_size_sort_key)
            chosen = family_matches[0]
            reason = f"matched_quant_family:{target_family}"

    if chosen is None:
        ordered = sorted(mmproj_files, key=_mmproj_size_sort_key)
        chosen = ordered[0]
        reason = "smallest_variant"

    logger.info(
        "Selected mmproj %s (%s bytes) for %s from %d variants (%s; model=%s)",
        chosen["filename"],
        chosen.get("size_bytes"),
        repo_id or "repo",
        len(mmproj_files),
        reason,
        selected_filename or selected_quant or "default",
    )
    return dict(chosen)


def partition_gguf_files(
    raw_files: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split GGUF file entries into (model_files, mmproj_files) with deterministic sorting."""
    model_files: list[dict[str, Any]] = []
    mmproj_files: list[dict[str, Any]] = []
    for item in raw_files:
        filename = item.get("filename", "")
        if is_mmproj_filename(filename):
            mmproj_files.append(item)
        else:
            model_files.append(item)
    model_files.sort(key=lambda item: (item.get("size_bytes") is None, item["filename"].lower()))
    mmproj_files.sort(key=_mmproj_size_sort_key)
    return model_files, mmproj_files


def build_repo_model_info(
    repo_id: str,
    raw_files: list[dict[str, Any]],
    *,
    selected_filename: str | None = None,
) -> dict[str, Any]:
    """Build the API model info payload with vision detection and mmproj selection."""
    model_files, mmproj_files = partition_gguf_files(raw_files)
    if not model_files:
        raise HuggingFaceError("No GGUF files were found in this repository.")
    model_files = model_files[:300]
    recommended = select_default_gguf(model_files)
    effective_filename = (
        selected_filename
        if (selected_filename and selected_filename != "__auto__")
        else recommended.get("filename")
    )
    chosen_mmproj = select_mmproj(
        mmproj_files,
        selected_filename=effective_filename,
        selected_quant=recommended.get("quant"),
        repo_id=repo_id,
    )
    return {
        "repo_id": repo_id,
        "files": model_files,
        "recommended": recommended,
        "vision": chosen_mmproj is not None,
        "mmproj": chosen_mmproj,
        "mmproj_filename": chosen_mmproj["filename"] if chosen_mmproj else None,
        "mmproj_size_bytes": chosen_mmproj.get("size_bytes") if chosen_mmproj else None,
        "mmproj_files": mmproj_files,
    }


def select_default_gguf(files: list[dict[str, Any]]) -> dict[str, Any]:
    if not files:
        return {
            "filename": None,
            "q4_k_m_found": False,
            "fallback_reason": "No GGUF files available.",
            "quant": None,
        }
    for item in files:
        name = str(item.get("filename", ""))
        if "q4_k_m" in name.lower():
            return {
                "filename": name,
                "q4_k_m_found": True,
                "fallback_reason": None,
                "quant": "Q4_K_M",
            }
    for quant in _QUANT_FALLBACK_ORDER:
        needle = quant.lower()
        for item in files:
            name = str(item.get("filename", ""))
            if needle in name.lower():
                return {
                    "filename": name,
                    "q4_k_m_found": False,
                    "fallback_reason": f"Q4_K_M is not available for this model; auto-selected nearest quantization ({quant}).",
                    "quant": quant,
                }
    return {
        "filename": files[0]["filename"],
        "q4_k_m_found": False,
        "fallback_reason": "Q4_K_M is not available for this model; auto-selected the first available GGUF file.",
        "quant": None,
    }


def check_vram_warning(
    size_bytes: int | None,
    gpu_selection: str = "AUTO",
    mmproj_size_bytes: int | None = None,
) -> dict[str, Any] | None:
    if not size_bytes or size_bytes <= 0:
        return None
    extra_bytes = (
        int(mmproj_size_bytes)
        if isinstance(mmproj_size_bytes, (int, float))
        and not isinstance(mmproj_size_bytes, bool)
        and mmproj_size_bytes > 0
        else 0
    )
    total_bytes = int(size_bytes) + extra_bytes
    file_gb = total_bytes / (1024 ** 3)
    estimated_gb = file_gb * 1.15
    gpu = (gpu_selection or "AUTO").upper()
    if gpu == "A100":
        if estimated_gb > 37.5:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds A100 GPU VRAM (~40 GB total). Consider a smaller quantization.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 40.0,
            }
        if estimated_gb > 22.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) fits A100 (~40 GB) only; L4 and T4 fallbacks will be skipped if A100 has no capacity.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 40.0,
            }
        return None
    if gpu == "L4":
        if estimated_gb > 22.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds L4 GPU VRAM (~24 GB total). Consider a smaller quantization or A100.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 24.0,
            }
        if estimated_gb > 14.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) fits L4 (~24 GB); T4 fallback will be skipped if L4 has no capacity.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 24.0,
            }
        return None
    if gpu == "T4":
        if estimated_gb > 14.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds T4 GPU VRAM (~15 GB total). Consider a smaller quantization, L4, or A100.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 15.0,
            }
        return None
    if gpu == "AUTO":
        if estimated_gb > 37.5:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds A100 (~40 GB), L4 (~24 GB), and T4 (~15 GB) GPU VRAM. Consider a smaller quantization.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 40.0,
            }
        if estimated_gb > 22.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) requires A100 (~40 GB); L4 and T4 fallbacks will be skipped.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 40.0,
            }
        if estimated_gb > 14.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) exceeds T4 (~15 GB); requires A100 (~40 GB) or L4 (~24 GB), and T4 fallback will be skipped.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 24.0,
            }
    return None


class HuggingFaceService:
    BASE = "https://huggingface.co/api"

    async def search_models(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        q = (query or "").strip()
        if not q or len(q) > 120 or any(ord(c) < 32 for c in q):
            raise ValueError("Enter a valid Hugging Face search query.")
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            response = await client.get(f"{self.BASE}/models", params={
                "search": q, "filter": "gguf", "sort": "downloads", "direction": "-1",
                "limit": min(max(limit, 1), 30),
            })
            response.raise_for_status()
            data = response.json()
        results = []
        for item in data if isinstance(data, list) else []:
            repo_id = item.get("id")
            if isinstance(repo_id, str) and "/" in repo_id:
                results.append({"repo_id": repo_id, "downloads": item.get("downloads", 0),
                                "likes": item.get("likes", 0), "private": item.get("private", False)})
        return results

    async def _fetch_raw_gguf_files(self, repo_id: str) -> tuple[str, list[dict[str, Any]]]:
        repo_id = validate_repo_id(repo_id)
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            response = await client.get(f"{self.BASE}/models/{repo_id}", params={"blobs": "true"})
            if response.status_code == 401 or response.status_code == 403:
                raise HuggingFaceError("This repository is private or gated. v1 currently supports public GGUF files only.")
            if response.status_code == 404:
                raise HuggingFaceError("Hugging Face repository was not found.")
            response.raise_for_status()
            data = response.json()
        files = []
        for sibling in data.get("siblings", []):
            filename = sibling.get("rfilename", "")
            if (isinstance(filename, str) and filename.lower().endswith(".gguf")
                    and not re.search(r"-\d{5}-of-\d{5}\.gguf$", filename, re.IGNORECASE)):
                raw_size = sibling.get("size")
                if raw_size is None:
                    raw_size = (sibling.get("lfs") or {}).get("size")
                size = (
                    int(raw_size)
                    if isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool) and raw_size > 0
                    else None
                )
                files.append({"filename": filename, "size_bytes": size})
        if not files:
            raise HuggingFaceError("No GGUF files were found in this repository.")
        return repo_id, files

    async def inspect_repo_files(
        self,
        repo_id: str,
        selected_filename: str | None = None,
    ) -> dict[str, Any]:
        cleaned_repo_id, raw_files = await self._fetch_raw_gguf_files(repo_id)
        return build_repo_model_info(
            cleaned_repo_id,
            raw_files,
            selected_filename=selected_filename,
        )

    async def list_gguf_files(self, repo_id: str) -> list[dict[str, Any]]:
        info = await self.inspect_repo_files(repo_id)
        return info["files"]
