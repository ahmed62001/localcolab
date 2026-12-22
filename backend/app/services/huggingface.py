from __future__ import annotations

import re
from typing import Any

import httpx

from app.core.security import validate_repo_id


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


def check_vram_warning(size_bytes: int | None, gpu_selection: str = "AUTO") -> dict[str, Any] | None:
    if not size_bytes or size_bytes <= 0:
        return None
    file_gb = size_bytes / (1024 ** 3)
    estimated_gb = file_gb * 1.15
    gpu = (gpu_selection or "AUTO").upper()
    if gpu == "L4":
        if estimated_gb > 22.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds L4 GPU VRAM (~24 GB total). Consider a smaller quantization.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 24.0,
            }
        return None
    if gpu == "T4":
        if estimated_gb > 14.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds T4 GPU VRAM (~15 GB total). Consider a smaller quantization or L4.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 15.0,
            }
        return None
    if gpu == "AUTO":
        if estimated_gb > 22.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds both T4 (~15 GB) and L4 (~24 GB) GPU VRAM. Consider a smaller quantization.",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 24.0,
            }
        if estimated_gb > 14.0:
            return {
                "level": "warning",
                "message": f"Selected file ({file_gb:.2f} GB) likely exceeds T4 GPU VRAM (~15 GB) and will require L4 (~24 GB).",
                "file_gb": round(file_gb, 2),
                "target_vram_gb": 15.0,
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

    async def list_gguf_files(self, repo_id: str) -> list[dict[str, Any]]:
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
        files.sort(key=lambda item: (item.get("size_bytes") is None, item["filename"].lower()))
        return files[:300]
