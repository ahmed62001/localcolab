"""Per-architecture llama.cpp build cache management and pinned downloads."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path
from typing import Any

import httpx

from app.config import settings
from app.core.events import EventBus

PINNED_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"

PINNED_RELEASES: dict[str, dict[str, Any]] = {
    "T4": {
        "arch": "sm75",
        "url": "https://github.com/ahmed62001/localcolab-builds/releases/download/"
               "llama-v1.1.1-sm75-cuda13.0-1579b025/llama-v1.1.1-sm75-cuda13.0-1579b025.tar.gz",
        "size": 188585240,
        "sha256": "c93c58b8a8f2c0efd3b2f06e331c57546daaf303860741a6ebf483775b6a35d5",
    },
    "L4": {
        "arch": "sm89",
        "url": "https://github.com/ahmed62001/localcolab-builds/releases/download/"
               "llama-v1.1.1-sm89-cuda13.0-1579b025/llama-v1.1.1-sm89-cuda13.0-1579b025.tar.gz",
        "size": 179289957,
        "sha256": "d04e28a9d6d08e5fa3b1ed1e727273c91d18d5608621b1cbb339009f90f61bef",
    },
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_paths_for_arch(arch: str) -> tuple[Path, Path, Path]:
    safe_arch = arch.strip().lower()
    archive = settings.cache_dir / f"llama-build-{safe_arch}.tar.gz"
    sha256_file = settings.cache_dir / f"llama-build-{safe_arch}.tar.gz.sha256"
    metadata_file = settings.cache_dir / f"llama-build-{safe_arch}.metadata.json"
    return archive, sha256_file, metadata_file


def verify_archive_file(archive: Path, expected_sha256: str, expected_size: int | None = None) -> bool:
    if not archive.is_file():
        return False
    expected = (expected_sha256 or "").strip().lower()
    if len(expected) != 64 or not all(ch in "0123456789abcdef" for ch in expected):
        return False
    if expected_size is not None and archive.stat().st_size != expected_size:
        return False
    actual = _sha256_file(archive)
    return secrets.compare_digest(expected, actual)


def _read_checksum_file(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        parts = path.read_text("ascii", errors="ignore").strip().split()
        return parts[0].lower() if parts else ""
    except OSError:
        return ""


def _read_metadata_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_local_cache(arch: str | None) -> tuple[Path, str, str] | None:
    """Return (archive_path, sha256, arch) if a verified local cache matches."""
    if arch:
        norm_arch = arch.strip().lower()
        archive, sha_file, meta_file = cache_paths_for_arch(norm_arch)
        if archive.is_file():
            expected_sha = _read_checksum_file(sha_file)
            if not expected_sha:
                meta = _read_metadata_file(meta_file)
                expected_sha = str(meta.get("archive_sha256") or "").strip().lower()
            expected_size = None
            for info in PINNED_RELEASES.values():
                if info["arch"] == norm_arch:
                    expected_size = info["size"]
                    if not expected_sha:
                        expected_sha = info["sha256"]
                    break
            if expected_sha and verify_archive_file(archive, expected_sha, expected_size=expected_size):
                return archive, expected_sha, norm_arch

    legacy_archive = settings.build_cache
    legacy_sha_file = legacy_archive.with_suffix(legacy_archive.suffix + ".sha256")
    legacy_meta = _read_metadata_file(settings.build_cache_metadata)
    legacy_arch = str(legacy_meta.get("gpu_arch") or "").strip().lower()
    if legacy_archive.is_file() and legacy_sha_file.is_file():
        expected_sha = _read_checksum_file(legacy_sha_file)
        if expected_sha and verify_archive_file(legacy_archive, expected_sha):
            if arch is None or (legacy_arch and legacy_arch == arch.strip().lower()):
                return legacy_archive, expected_sha, legacy_arch or (arch.strip().lower() if arch else "")
    return None


class BuildManager:
    def __init__(self) -> None:
        self._downloading: dict[str, bool] = {}
        self._progress: dict[str, int] = {}
        self._errors: dict[str, str | None] = {}

    def get_build_statuses(self) -> list[dict[str, Any]]:
        statuses: list[dict[str, Any]] = []
        for tier in ("T4", "L4"):
            info = PINNED_RELEASES[tier]
            arch = info["arch"]
            archive, sha_file, _ = cache_paths_for_arch(arch)
            downloaded = archive.is_file()
            size_bytes = archive.stat().st_size if downloaded else 0
            expected_sha = _read_checksum_file(sha_file) or info["sha256"]
            verified = bool(
                downloaded
                and verify_archive_file(archive, info["sha256"], expected_size=info["size"])
                and secrets.compare_digest(expected_sha, info["sha256"])
            )
            statuses.append({
                "tier": tier,
                "arch": arch,
                "downloaded": downloaded,
                "verified": verified,
                "size_bytes": size_bytes,
                "expected_size_bytes": info["size"],
                "sha256": info["sha256"],
                "downloading": bool(self._downloading.get(tier, False)),
                "progress": int(self._progress.get(tier, 100 if verified else 0)),
                "error": self._errors.get(tier),
            })
        return statuses

    async def download_pinned_build(self, tier: str, events: EventBus) -> dict[str, Any]:
        norm_tier = (tier or "").strip().upper()
        if norm_tier not in PINNED_RELEASES:
            raise ValueError(f"Unsupported build tier: {tier!r}. Expected 'T4' or 'L4'.")
        if self._downloading.get(norm_tier):
            raise RuntimeError(f"Pinned {norm_tier} build download is already in progress.")

        release = PINNED_RELEASES[norm_tier]
        arch = release["arch"]
        expected_size = int(release["size"])
        expected_sha256 = str(release["sha256"]).lower()
        archive, sha_file, meta_file = cache_paths_for_arch(arch)
        part_path = settings.cache_dir / f".llama-build-{arch}.tar.gz.part"

        settings.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._downloading[norm_tier] = True
        self._progress[norm_tier] = 0
        self._errors[norm_tier] = None

        await events.publish({
            "type": "build",
            "tier": norm_tier,
            "arch": arch,
            "status": "downloading",
            "progress": 0,
            "message": f"Downloading pinned {norm_tier} ({arch}) llama.cpp build.",
        })

        try:
            digest = hashlib.sha256()
            received = 0
            last_pct = 0
            async with httpx.AsyncClient(timeout=300, follow_redirects=True) as client:
                async with client.stream(
                    "GET",
                    release["url"],
                    headers={"User-Agent": "LocalColab"},
                ) as response:
                    response.raise_for_status()
                    with part_path.open("wb") as handle:
                        async for chunk in response.aiter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            digest.update(chunk)
                            received += len(chunk)
                            pct = min(99, int(received * 100 / expected_size)) if expected_size > 0 else 0
                            if pct >= last_pct + 5:
                                last_pct = pct
                                self._progress[norm_tier] = pct
                                await events.publish({
                                    "type": "build",
                                    "tier": norm_tier,
                                    "arch": arch,
                                    "status": "downloading",
                                    "progress": pct,
                                    "message": f"Downloading pinned {norm_tier} ({arch}) build ({pct}%).",
                                })

            actual_sha256 = digest.hexdigest()
            if received != expected_size or not secrets.compare_digest(expected_sha256, actual_sha256):
                part_path.unlink(missing_ok=True)
                err_msg = (
                    f"Pinned {norm_tier} build verification failed "
                    f"(size {received}, expected {expected_size}, sha256 {actual_sha256})."
                )
                self._errors[norm_tier] = err_msg
                self._progress[norm_tier] = 0
                await events.publish({
                    "type": "build",
                    "tier": norm_tier,
                    "arch": arch,
                    "status": "error",
                    "progress": 0,
                    "message": err_msg,
                })
                raise RuntimeError(err_msg)

            os.replace(part_path, archive)
            archive.chmod(0o600)
            sha_file.write_text(f"{actual_sha256}\n", encoding="ascii")
            sha_file.chmod(0o600)
            metadata = {
                "gpu_arch": arch,
                "build_source": "pinned-release",
                "archive_sha256": actual_sha256,
                "llama_cpp_commit": PINNED_COMMIT,
            }
            meta_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            meta_file.chmod(0o600)

            self._progress[norm_tier] = 100
            self._errors[norm_tier] = None
            await events.publish({
                "type": "build",
                "tier": norm_tier,
                "arch": arch,
                "status": "ready",
                "progress": 100,
                "message": f"Pinned {norm_tier} ({arch}) llama.cpp build downloaded and verified.",
            })
            return next(item for item in self.get_build_statuses() if item["tier"] == norm_tier)
        except RuntimeError:
            raise
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            err_msg = f"Pinned {norm_tier} build download failed: {exc}"
            self._errors[norm_tier] = err_msg
            self._progress[norm_tier] = 0
            await events.publish({
                "type": "build",
                "tier": norm_tier,
                "arch": arch,
                "status": "error",
                "progress": 0,
                "message": err_msg,
            })
            raise RuntimeError(err_msg) from exc
        finally:
            self._downloading[norm_tier] = False
