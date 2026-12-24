"""This file is rendered locally and executed by `colab exec` inside Colab."""
import hashlib
import hmac
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

CONFIG = json.loads(__CONFIG_JSON__)
_FILE_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+@() -]{0,180}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_SHARDED_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)

# Pinned llama.cpp v1.1.1 builds (commit 1579b02545274244eb159d204218d8dfab37baf0,
# CUDA 13.0). Values verified against the GitHub release assets; the archive is
# downloaded inside Colab and its exact size + SHA-256 are checked before use.
# A mismatch is a clear error, never a silent fallback to another build path.
PINNED_RELEASES = {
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


def _validate_gguf_filename(filename):
    value = (filename or "").strip()
    if not value or len(value) > 512 or value.startswith(("/", "\\")) or "\\" in value:
        raise RuntimeError("Rejected invalid GGUF path from repository metadata.")
    parts = value.split("/")
    if any(not p or p in {".", ".."} or not _FILE_PART_RE.fullmatch(p) for p in parts):
        raise RuntimeError("Rejected GGUF filename containing invalid path characters.")
    if not value.lower().endswith(".gguf"):
        raise RuntimeError("Only GGUF model files are allowed.")
    return value


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


WORK = Path("/content/localcolab")
MODEL_DIR = Path("/content/localcolab/models")
BUILD_DIR = Path("/content/localcolab/build")
ARCHIVE = WORK / "llama-build.tar.gz"
STATUS_FILE = WORK / "status.json"
SERVER_LOG = WORK / "llama-server.log"


def emit(phase, message, progress=None, step_progress=None):
    payload = {"phase": phase, "message": message, "progress": progress}
    if step_progress is not None:
        payload["step_progress"] = max(0, min(100, int(step_progress)))
    print("LOCALCOLAB_EVENT=" + json.dumps(payload, separators=(",", ":")), flush=True)


_CMAKE_PROGRESS_RE = re.compile(r"\[\s*(\d{1,3})%\]")


def run_stream(argv, cwd=None, phase="working", progress=None):
    emit(phase, " ".join(str(x) for x in argv[:4]) + (" …" if len(argv) > 4 else ""), progress)
    proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    tail = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail.append(line)
            if len(tail) > 30:
                tail.pop(0)
            if phase == "building":
                match = _CMAKE_PROGRESS_RE.search(line)
                if match:
                    pct = max(0, min(100, int(match.group(1))))
                    try:
                        emit("building", line[:120], 24 + int(pct * 0.41), step_progress=pct)
                    except TypeError:
                        emit("building", line[:120], 24 + int(pct * 0.41))
            print("REMOTE_LOG=" + line[:800], flush=True)
    code = proc.wait()
    if code:
        raise RuntimeError("Remote step failed: " + " | ".join(tail[-8:]))


def gpu_info():
    try:
        line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=8,
        ).splitlines()[0]
        name, total, free = [x.strip() for x in line.split(",", 2)]
        return name, float(total) / 1024, float(free) / 1024
    except Exception:
        return "Unknown GPU", 0.0, 0.0


def _gpu_tier(gpu_name):
    """Map an nvidia-smi GPU name to a pinned-release tier, or None."""
    upper = (gpu_name or "").upper()
    if "T4" in upper:
        return "T4"
    if "L4" in upper:
        return "L4"
    return None


def _safe_extract_archive(archive_path):
    """Extract a build archive into BUILD_DIR; return the llama-server path.

    Handles both archive layouts: the pinned release layout
    (bin/llama-server + shared libraries + metadata.json) and the locally
    built static layout (a single llama-server file). Only regular files
    with safe relative paths are extracted; anything else is rejected.
    """
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    binary = None
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            name = member.name
            if name.startswith(("/", "\\")) or "\\" in name:
                raise RuntimeError(f"Rejected unsafe path in build archive: {name!r}")
            parts = [p for p in name.split("/") if p not in ("", ".")]
            if not parts or any(p == ".." for p in parts):
                raise RuntimeError(f"Rejected unsafe path in build archive: {name!r}")
            if member.isdir():
                continue
            if not member.isfile():
                raise RuntimeError(f"Rejected non-file entry in build archive: {name!r}")
            target = BUILD_DIR.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = tar.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"Could not read {name!r} from build archive.")
            with extracted, target.open("wb") as out:
                shutil.copyfileobj(extracted, out)
            if parts[-1] == "llama-server":
                binary = target
    if binary is None:
        raise RuntimeError("Build archive did not contain llama-server.")
    binary.chmod(0o755)
    return binary


class _PinnedDownloadError(RuntimeError):
    """Raised when downloading the pinned release fails (network/HTTP/timeout)."""


def _resolve_pinned_release(tier, detected_arch):
    """Return pinned release metadata from CONFIG when matching, else PINNED_RELEASES."""
    cfg = CONFIG.get("pinned_release")
    if isinstance(cfg, dict):
        url = str(cfg.get("url") or "").strip()
        sha256 = str(cfg.get("sha256") or "").strip().lower()
        cfg_arch = str(cfg.get("arch") or "").strip().lower()
        if url and sha256 and (not cfg_arch or cfg_arch == detected_arch):
            return {
                "arch": cfg_arch or detected_arch,
                "url": url,
                "size": int(cfg.get("size") or 0),
                "sha256": sha256,
            }
    return PINNED_RELEASES.get(tier)


def _download_pinned_release(tier):
    """Download the pinned release archive inside Colab, verify size + SHA-256, extract it."""
    default_arch = PINNED_RELEASES[tier]["arch"]
    release = _resolve_pinned_release(tier, default_arch)
    emit("downloading_build",
         f"Downloading pinned build inside Colab ({tier} / {release['arch']}).", 20, step_progress=0)
    tmp_path = WORK / "pinned-build.tar.gz.part"
    request = urllib.request.Request(release["url"], headers={"User-Agent": "LocalColab"})
    expected_size = int(release.get("size") or 0)
    try:
        received = 0
        last_pct = 0
        with urllib.request.urlopen(request, timeout=120) as response, tmp_path.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                received += len(chunk)
                if expected_size > 0:
                    pct = min(99, int(received * 100 / expected_size))
                    if pct >= last_pct + 5:
                        last_pct = pct
                        emit("downloading_build",
                             f"Downloading pinned build inside Colab ({tier} / {release['arch']}, {pct}%).",
                             20 + int(pct * 0.45), step_progress=pct)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        payload = {
            "phase": "downloading_build",
            "message": f"Pinned {tier} ({release['arch']}) build download failed inside Colab: {exc}",
            "progress": 20,
            "build_download_failed": True,
            "gpu_arch": release["arch"],
        }
        print("LOCALCOLAB_EVENT=" + json.dumps(payload, separators=(",", ":")), flush=True)
        raise _PinnedDownloadError(
            f"Pinned {tier} build download failed ({exc})."
        ) from None
    actual_size = tmp_path.stat().st_size
    actual_sha256 = _sha256_file(tmp_path)
    if (expected_size > 0 and actual_size != expected_size) or not hmac.compare_digest(release["sha256"], actual_sha256):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Pinned {tier} build verification failed (size {actual_size}, sha256 {actual_sha256}); "
            "refusing to execute it."
        )
    tmp_path.replace(ARCHIVE)
    binary = _safe_extract_archive(ARCHIVE)
    emit("downloading_build", f"Pinned {tier} ({release['arch']}) build verified and ready.", 65, step_progress=100)
    return binary, {"build_source": "pinned-release", "gpu_arch": release["arch"],
                    "archive_sha256": actual_sha256}


def _build_from_pinned_commit(llama_cpp_ref, gpu_name):
    """Build llama.cpp from the exact pinned commit (GPUs without a pinned release)."""
    if not llama_cpp_ref:
        raise RuntimeError("No llama.cpp ref configured and no pinned release for this GPU.")
    emit("building", "Building llama.cpp with CUDA support on this Colab GPU.", 18)
    source = WORK / "llama.cpp"
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    # Fetch the exact pinned commit (a depth-1 clone of HEAD would not contain it).
    run_stream(["git", "-C", str(source), "init", "-q"], phase="building", progress=19)
    run_stream(["git", "-C", str(source), "remote", "add", "origin",
                "https://github.com/ggml-org/llama.cpp.git"], phase="building", progress=19)
    run_stream(["git", "-C", str(source), "fetch", "--depth", "1", "origin", llama_cpp_ref],
               phase="building", progress=20)
    run_stream(["git", "-C", str(source), "checkout", "--detach", "FETCH_HEAD"],
               phase="building", progress=21)
    head = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=30).strip()
    if head != llama_cpp_ref:
        raise RuntimeError(f"llama.cpp checkout verification failed: HEAD is {head}, expected {llama_cpp_ref}.")
    run_stream(["cmake", "-S", str(source), "-B", str(source / "build"),
                "-DGGML_CUDA=ON", "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=OFF",
                "-DCMAKE_BUILD_TYPE=Release"], phase="building", progress=24)
    jobs = str(max(2, min(os.cpu_count() or 2, 8)))
    run_stream(["cmake", "--build", str(source / "build"), "--config", "Release",
                "--target", "llama-server", "--", "-j" + jobs], phase="building", progress=65)
    built = source / "build" / "bin" / "llama-server"
    if not built.is_file():
        raise RuntimeError("llama.cpp build completed without producing llama-server.")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    binary = BUILD_DIR / "llama-server"
    shutil.copy2(built, binary)
    binary.chmod(0o755)
    with tarfile.open(ARCHIVE, "w:gz") as tar:
        tar.add(binary, arcname="llama-server")
    arch = (gpu_name or "unknown").split()[-1].lower()
    return binary, {"build_source": "source-build", "gpu_arch": arch,
                    "archive_sha256": _sha256_file(ARCHIVE)}


def _try_restore_from_drive(tier, detected_arch):
    """Attempt to restore a verified build archive from Google Drive if enabled."""
    if not CONFIG.get("upload_build_to_drive"):
        return None
    drive_dir = Path("/content/drive/MyDrive/LocalColab")
    try:
        from google.colab import drive
        if not drive_dir.exists():
            drive.mount("/content/drive")
    except Exception as exc:
        emit("restoring_build", f"Google Drive build lookup skipped: {str(exc)[:140]}", 17)
        return None
    if not drive_dir.is_dir():
        return None

    candidates = [drive_dir / f"llama-build-{detected_arch}.tar.gz"]
    legacy = drive_dir / "llama-build.tar.gz"
    if legacy.is_file():
        legacy_meta_path = drive_dir / "llama-build.metadata.json"
        legacy_arch = ""
        if legacy_meta_path.is_file():
            try:
                legacy_arch = str(json.loads(legacy_meta_path.read_text("utf-8")).get("gpu_arch") or "").strip().lower()
            except Exception:
                legacy_arch = ""
        if not legacy_arch or legacy_arch == detected_arch:
            candidates.append(legacy)
        else:
            emit("restoring_build",
                 f"Google Drive legacy build is for arch '{legacy_arch}', skipping for '{detected_arch}'.", 17)

    for candidate in candidates:
        if not candidate.is_file():
            continue
        expected_sha = ""
        sha_path = candidate.with_suffix(candidate.suffix + ".sha256")
        if sha_path.is_file():
            try:
                parts = sha_path.read_text("ascii", errors="ignore").strip().split()
                expected_sha = parts[0].lower() if parts else ""
            except OSError:
                expected_sha = ""
        if not expected_sha and tier in PINNED_RELEASES:
            expected_sha = PINNED_RELEASES[tier]["sha256"]
        actual_sha = _sha256_file(candidate)
        if expected_sha and not hmac.compare_digest(expected_sha, actual_sha):
            raise RuntimeError(
                f"Google Drive build verification failed for {candidate.name} "
                f"(expected sha256 {expected_sha}, got {actual_sha}); refusing to execute it."
            )
        emit("restoring_build", f"Restoring verified llama.cpp build from Google Drive ({candidate.name}).", 28)
        shutil.copy2(candidate, ARCHIVE)
        binary = _safe_extract_archive(ARCHIVE)
        return binary, {"build_source": "drive", "gpu_arch": detected_arch,
                        "archive_sha256": actual_sha}
    return None


def _try_restore_local_cache(detected_arch, reason=""):
    """Restore a verified uploaded local cache archive matching detected_arch, or None."""
    cached_raw = (CONFIG.get("cached_archive") or "").strip()
    expected_sha256 = (CONFIG.get("cached_archive_sha256") or "").strip().lower()
    cached_arch = (CONFIG.get("cached_arch") or "").strip().lower()
    if not cached_raw or not expected_sha256:
        return None
    cached = Path(cached_raw)
    if not cached.is_file():
        return None
    actual_sha256 = _sha256_file(cached)
    if not hmac.compare_digest(expected_sha256, actual_sha256):
        emit("restoring_build",
             "Cached llama.cpp archive failed SHA-256 verification; ignoring it and re-acquiring the build.", 16)
        return None
    if cached_arch and cached_arch != detected_arch:
        emit("restoring_build",
             f"Cached llama.cpp build is for arch '{cached_arch}' but the allocated GPU is "
             f"'{detected_arch}'; ignoring it and re-acquiring the build.", 16)
        return None
    if reason == "download_failed":
        emit("restoring_build", f"Restoring local cache (download failed) for {detected_arch}.", 28, step_progress=50)
    else:
        emit("restoring_build", "Restoring the verified cached llama.cpp build.", 28, step_progress=50)
    binary = _safe_extract_archive(cached)
    shutil.copy2(cached, ARCHIVE)
    emit("restoring_build", f"Local cache restored for {detected_arch}.", 65, step_progress=100)
    return binary, {"build_source": "cache", "gpu_arch": detected_arch,
                    "archive_sha256": actual_sha256}


def build_server(gpu_name):
    """Return (llama-server path, build info) for the allocated GPU.

    Order for pinned GPUs (T4/L4): pinned GitHub release downloaded and
    verified inside Colab -> fallback to verified local cache (same arch +
    SHA-256) ONLY when the in-Colab download fails (never on a verification
    mismatch, and never silently falling back to a source build).

    Order for non-pinned GPUs (A100, G4, H100): verified local cache (if
    uploaded) -> Google Drive copy (when enabled) -> pinned-commit CUDA
    source build inside Colab.
    """
    llama_cpp_ref = (CONFIG.get("llama_cpp_ref") or "").strip()
    tier = _gpu_tier(gpu_name)
    detected_arch = PINNED_RELEASES[tier]["arch"] if tier else (gpu_name or "unknown").split()[-1].lower()

    if bool(CONFIG.get("use_cached_fallback")):
        cached_result = _try_restore_local_cache(detected_arch, reason="download_failed")
        if cached_result is not None:
            return cached_result
        raise RuntimeError(
            f"Fallback local cache for arch '{detected_arch}' was missing, mismatched, or failed verification."
        )

    if tier in PINNED_RELEASES:
        try:
            return _download_pinned_release(tier)
        except _PinnedDownloadError:
            cached_result = _try_restore_local_cache(detected_arch, reason="download_failed")
            if cached_result is not None:
                return cached_result
            raise

    cached_result = _try_restore_local_cache(detected_arch)
    if cached_result is not None:
        return cached_result

    drive_result = _try_restore_from_drive(tier, detected_arch)
    if drive_result is not None:
        return drive_result

    return _build_from_pinned_commit(llama_cpp_ref, gpu_name)


AUTO_QUANT_PREFERENCE = (
    "Q4_K_M",
    "Q5_K_M",
    "Q4_K_S",
    "Q5_K_S",
    "IQ4_NL",
    "IQ4_XS",
    "Q4_0",
    "Q5_0",
    "Q6_K",
    "Q6_0",
    "Q8_0",
    "Q8_K",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K",
    "IQ2",
)
_BALANCED_QUANTS = frozenset({"Q4_K_M", "Q5_K_M", "Q4_K_S", "Q5_K_S", "IQ4_NL", "IQ4_XS", "Q4_0", "Q5_0"})
_LARGE_QUANTS = frozenset({"Q6_K", "Q6_0", "Q8_0", "Q8_K"})


def _detect_quant_label(filename):
    upper = (filename or "").upper()
    for quant in AUTO_QUANT_PREFERENCE:
        if quant in upper:
            return quant
    return None


def choose_gguf_file(repo_id, free_vram):
    import warnings
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
    from huggingface_hub import HfApi
    emit("selecting_quant", "Selecting a balanced compatible GGUF quantization for the allocated GPU.", 68)
    info = HfApi().model_info(repo_id=repo_id, files_metadata=True)
    candidates = []
    pref_index = {quant: idx for idx, quant in enumerate(AUTO_QUANT_PREFERENCE)}
    unknown_idx = len(AUTO_QUANT_PREFERENCE)
    for sibling in getattr(info, "siblings", []) or []:
        filename = getattr(sibling, "rfilename", "")
        if not filename.lower().endswith(".gguf") or _SHARDED_RE.search(filename):
            continue
        try:
            filename = _validate_gguf_filename(filename)
        except RuntimeError:
            continue
        lfs = getattr(sibling, "lfs", None)
        size = getattr(sibling, "size", None) or (getattr(lfs, "size", None) if lfs else None)
        if not size:
            continue
        quant = _detect_quant_label(filename)
        rank = pref_index.get(quant, unknown_idx)
        candidates.append((filename, int(size), rank, quant))
    if not candidates:
        raise RuntimeError("No single-file GGUF model with size metadata was found in this repository.")
    budget_gb = max(0.5, free_vram - 2.0) * 0.82
    fitting = [item for item in candidates if item[1] / (1024 ** 3) <= budget_gb]
    if fitting:
        # Prefer balanced Q4_K_M (then Q5_K_M/Q4_K_S class); only fall back to larger quants if none exist.
        selected = min(fitting, key=lambda item: (item[2], item[1]))
        quant = selected[3]
        if quant == "Q4_K_M":
            reason = "preferred balanced default Q4_K_M fits VRAM budget"
        elif quant in _BALANCED_QUANTS:
            reason = f"Q4_K_M unavailable or exceeds VRAM budget; selected balanced {quant}"
        elif quant in _LARGE_QUANTS:
            reason = f"no balanced 4/5-bit quant fits VRAM budget; fell back to larger {quant}"
        elif quant is not None:
            reason = f"balanced quants unavailable or exceed VRAM budget; selected {quant}"
        else:
            reason = "no standard quant label found; selected smallest compatible GGUF"
    else:
        selected = min(candidates, key=lambda item: item[1])
        reason = f"all GGUF files exceed {budget_gb:.2f} GB VRAM budget; selected smallest available file"
    emit("selecting_quant", f"Selected {selected[0]} ({selected[1] / (1024 ** 3):.2f} GB) — {reason}.", 70)
    return selected[0]


def _safe_emit(*args, **kwargs):
    try:
        emit(*args, **kwargs)
    except Exception:
        pass


class _NullStream:
    def write(self, _text):
        return 0

    def flush(self):
        pass


class _FallbackTqdm:
    def __init__(self, *args, total=None, initial=0, desc="", disable=False, **kwargs):
        self.total = total or 0
        self.n = initial or 0
        self.desc = desc or ""
        self.disable = bool(disable)

    def update(self, n=1):
        if self.disable:
            return None
        self.n += n
        return None

    def set_description(self, desc=None, refresh=True):
        if desc is not None:
            self.desc = str(desc)

    def set_description_str(self, desc=None, refresh=True):
        if desc is not None:
            self.desc = str(desc)

    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        pass

    def set_postfix_str(self, s="", refresh=True):
        pass

    def reset(self, total=None):
        self.n = 0
        if total is not None:
            self.total = total

    def refresh(self, nolock=False, lock_args=None):
        pass

    def clear(self, nolock=False):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _build_progress_tqdm_class():
    import threading
    try:
        from tqdm import tqdm as base_tqdm
    except Exception:
        base_tqdm = _FallbackTqdm

    progress_lock = threading.Lock()
    high_water = [-5]

    class _ProgressTqdm(base_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            total = kwargs.get("total", None)
            initial = kwargs.get("initial", 0)
            desc = kwargs.get("desc", "")
            disable = kwargs.get("disable", False)
            kwargs["file"] = _NullStream()
            kwargs.setdefault("mininterval", 60.0)
            try:
                super().__init__(*args, **kwargs)
            except Exception:
                try:
                    super().__init__(
                        total=total,
                        initial=initial or 0,
                        desc=desc,
                        disable=bool(disable),
                        file=_NullStream(),
                        mininterval=60.0,
                    )
                except Exception:
                    self.total = total or 0
                    self.n = initial or 0
                    self.desc = desc or ""
                    self.disable = bool(disable)

        def _emit_progress(self):
            try:
                total = getattr(self, "total", None)
                n = getattr(self, "n", 0)
                if total and total > 0:
                    pct = max(0, min(99, int(n * 100 / total)))
                    emit_pct = None
                    with progress_lock:
                        if pct > high_water[0] and pct >= high_water[0] + 5:
                            high_water[0] = pct
                            emit_pct = pct
                    if emit_pct is not None:
                        _safe_emit(
                            "downloading_model",
                            f"Downloading model to Colab ({emit_pct}%).",
                            72 + int(emit_pct * 0.14),
                            step_progress=emit_pct,
                        )
            except Exception:
                pass

        def update(self, n=1):
            result = None
            try:
                result = super().update(n)
            except Exception:
                try:
                    self.n = getattr(self, "n", 0) + n
                except Exception:
                    pass
            self._emit_progress()
            return result

        def reset(self, total=None):
            try:
                return super().reset(total=total)
            except Exception:
                self.n = 0
                if total is not None:
                    self.total = total
                return None

        def close(self):
            try:
                return super().close()
            except Exception:
                return None

    return _ProgressTqdm


def download_model(free_vram):
    import warnings
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
    _safe_emit("downloading_model", "Downloading the selected GGUF file to the Colab VM.", 72, step_progress=0)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        run_stream([sys.executable, "-m", "pip", "install", "--quiet", "huggingface_hub"],
                   phase="downloading_model", progress=70)
        from huggingface_hub import hf_hub_download
    repo_id = CONFIG["repo_id"]
    if not _REPO_RE.fullmatch(repo_id) or ".." in repo_id:
        raise RuntimeError("Invalid Hugging Face repository identifier.")
    filename = CONFIG["filename"]
    if filename == "__auto__":
        filename = choose_gguf_file(repo_id, free_vram)
    filename = _validate_gguf_filename(filename)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _ProgressTqdm = _build_progress_tqdm_class()
    try:
        import inspect
        if "tqdm_class" in inspect.signature(hf_hub_download).parameters:
            path = hf_hub_download(repo_id=repo_id, filename=filename,
                                   local_dir=str(MODEL_DIR), tqdm_class=_ProgressTqdm)
        else:
            path = hf_hub_download(repo_id=repo_id, filename=filename,
                                   local_dir=str(MODEL_DIR))
    except TypeError:
        path = hf_hub_download(repo_id=repo_id, filename=filename,
                               local_dir=str(MODEL_DIR))
    _safe_emit("downloading_model", f"Model download complete: {filename}.", 86, step_progress=100)
    return Path(path), filename


CONTEXT_SIZE_MAP = {
    "16k": 16384,
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "256k": 262144,
    "500k": 500000,
}

# Explicit VRAM allowances for dynamic AUTO context sizing (in GiB).
# Both are kept modest and explicit so operators can see where VRAM goes.
COMPUTE_BUFFER_GB = 0.75   # 768 MiB: llama.cpp CUDA compute graph & scratch activations
SAFETY_MARGIN_GB = 0.75    # 768 MiB: CUDA runtime/driver overhead & fragmentation headroom

KV_CACHE_TYPE_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}
DEFAULT_KV_CACHE_TYPE = "q8_0"  # 1.0625 B/elem; ~47% KV VRAM savings, FA Q8_0 kernels verified on sm75/sm89

# Explicit llama-server prompt-caching & throughput tuning constants (verified in pinned v1.1.1 build).
PROMPT_CACHE_REUSE_MIN = 256      # --cache-reuse 256: KV-shift reuse of >=256-token matching chunks
PROMPT_CACHE_RAM_MIB = 4096       # --cache-ram 4096: cap host RAM prompt cache at 4 GiB
SLOT_PROMPT_SIMILARITY = 0.5      # --slot-prompt-similarity 0.5: route prefixes to best-matching slot
T4_BATCH_SIZE = 2048              # --batch-size for T4 (15 GB)
L4_BATCH_SIZE = 4096              # --batch-size for L4 (24 GB+)
UBATCH_SIZE = 1024                # --ubatch-size for prompt prefill throughput

CONTEXT_STEPS = (32768, 49152, 65536, 98304, 131072, 196608, 262144)
ALL_CONTEXT_STEPS = (8192, 16384, 24576) + CONTEXT_STEPS
AGENT_COMFORT_FLOOR = 65536
AGENT_MAX_AUTO_PARALLEL = 2
DEFAULT_MAX_AUTO_PARALLEL = 4
MIN_PER_SLOT_CONTEXT = 32768
MAX_OOM_RETRIES = 4

_OOM_RE = re.compile(
    r"out of memory|cudaMalloc failed|not enough vram|insufficient memory|"
    r"failed to allocate.*(?:buffer|kv|cuda|vram|memory)",
    re.IGNORECASE,
)
_FA_UNSUPPORTED_RE = re.compile(
    r"flash.?attn.*(?:not supported|unsupported|failed|invalid|error)|"
    r"cache-type-v.*flash|unknown argument.*flash-attn",
    re.IGNORECASE,
)

# GGUF scalar value type -> (struct format, byte size)
_GGUF_SCALAR_TYPES = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_MAX_KV = 100_000
_GGUF_MAX_RETAINED_STR = 1_000_000
_GGUF_MAX_KV_HEAD_ARRAY = 4096
_GGUF_RETAINED_SUFFIXES = (
    ".block_count",
    ".embedding_length",
    ".context_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".full_attention_interval",
    ".attention.sliding_window",
    ".attention.sliding_window_pattern",
)


def _gguf_read_exact(fh, n):
    data = fh.read(n)
    if len(data) != n:
        raise EOFError("Truncated GGUF header")
    return data


def _gguf_read_u32(fh):
    return struct.unpack("<I", _gguf_read_exact(fh, 4))[0]


def _gguf_read_u64(fh):
    return struct.unpack("<Q", _gguf_read_exact(fh, 8))[0]


def _gguf_skip_value(fh, vtype):
    if vtype in _GGUF_SCALAR_TYPES:
        _, size = _GGUF_SCALAR_TYPES[vtype]
        fh.seek(size, os.SEEK_CUR)
    elif vtype == _GGUF_STRING:
        length = _gguf_read_u64(fh)
        fh.seek(length, os.SEEK_CUR)
    elif vtype == _GGUF_ARRAY:
        elem_type = _gguf_read_u32(fh)
        count = _gguf_read_u64(fh)
        if elem_type in _GGUF_SCALAR_TYPES:
            _, size = _GGUF_SCALAR_TYPES[elem_type]
            fh.seek(count * size, os.SEEK_CUR)
        elif elem_type == _GGUF_STRING:
            for _ in range(count):
                length = _gguf_read_u64(fh)
                fh.seek(length, os.SEEK_CUR)
        elif elem_type == _GGUF_ARRAY:
            for _ in range(count):
                _gguf_skip_value(fh, elem_type)
        else:
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _gguf_read_value(fh, vtype, allow_int_array=False):
    if vtype in _GGUF_SCALAR_TYPES:
        fmt, size = _GGUF_SCALAR_TYPES[vtype]
        return struct.unpack(fmt, _gguf_read_exact(fh, size))[0]
    if vtype == _GGUF_STRING:
        length = _gguf_read_u64(fh)
        if length > _GGUF_MAX_RETAINED_STR:
            raise ValueError("Retained GGUF string too large")
        return _gguf_read_exact(fh, length).decode("utf-8", errors="replace")
    if vtype == _GGUF_ARRAY:
        elem_type = _gguf_read_u32(fh)
        count = _gguf_read_u64(fh)
        if (
            allow_int_array
            and elem_type in _GGUF_SCALAR_TYPES
            and elem_type in (0, 1, 2, 3, 4, 5, 10, 11)
            and count <= _GGUF_MAX_KV_HEAD_ARRAY
        ):
            fmt_char = _GGUF_SCALAR_TYPES[elem_type][0][1]
            size = _GGUF_SCALAR_TYPES[elem_type][1]
            raw = _gguf_read_exact(fh, count * size)
            return list(struct.unpack(f"<{count}{fmt_char}", raw))
        # Not a retained integer array; skip without allocating.
        if elem_type in _GGUF_SCALAR_TYPES:
            _, size = _GGUF_SCALAR_TYPES[elem_type]
            fh.seek(count * size, os.SEEK_CUR)
        elif elem_type == _GGUF_STRING:
            for _ in range(count):
                length = _gguf_read_u64(fh)
                fh.seek(length, os.SEEK_CUR)
        elif elem_type == _GGUF_ARRAY:
            for _ in range(count):
                _gguf_skip_value(fh, elem_type)
        else:
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
        return None
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def read_gguf_metadata(model_path):
    """Read architecture metadata from a GGUF v2/v3 file header.

    Returns a normalized dict on success, or None if the file is missing,
    truncated, corrupt, or lacks required attention metadata.
    """
    try:
        path = Path(model_path)
        with path.open("rb") as fh:
            magic = fh.read(4)
            if magic != b"GGUF":
                return None
            version = _gguf_read_u32(fh)
            if version not in (2, 3):
                return None
            _tensor_count = _gguf_read_u64(fh)
            kv_count = _gguf_read_u64(fh)
            if kv_count > _GGUF_MAX_KV:
                return None

            raw_meta = {}
            for _ in range(kv_count):
                key_len = _gguf_read_u64(fh)
                if key_len > 1024:
                    fh.seek(key_len, os.SEEK_CUR)
                    vtype = _gguf_read_u32(fh)
                    _gguf_skip_value(fh, vtype)
                    continue
                key = _gguf_read_exact(fh, key_len).decode("utf-8", errors="replace")
                vtype = _gguf_read_u32(fh)
                if key == "general.architecture" or key.endswith(_GGUF_RETAINED_SUFFIXES):
                    val = _gguf_read_value(fh, vtype, allow_int_array=key.endswith(".attention.head_count_kv"))
                    if val is not None:
                        raw_meta[key] = val
                else:
                    _gguf_skip_value(fh, vtype)
    except (OSError, struct.error, ValueError, EOFError):
        return None

    arch = raw_meta.get("general.architecture")
    if not isinstance(arch, str) or not arch.strip():
        return None
    arch = arch.strip()

    layers = raw_meta.get(f"{arch}.block_count")
    embedding_dim = raw_meta.get(f"{arch}.embedding_length")
    head_count = raw_meta.get(f"{arch}.attention.head_count")
    kv_heads_raw = raw_meta.get(f"{arch}.attention.head_count_kv")
    key_length = raw_meta.get(f"{arch}.attention.key_length")
    value_length = raw_meta.get(f"{arch}.attention.value_length")
    context_length = raw_meta.get(f"{arch}.context_length")
    fai = raw_meta.get(f"{arch}.full_attention_interval")
    sw = raw_meta.get(f"{arch}.attention.sliding_window")
    swp = raw_meta.get(f"{arch}.attention.sliding_window_pattern")

    try:
        layers = int(layers) if layers is not None else 0
        embedding_dim = int(embedding_dim) if embedding_dim is not None else 0
        head_count = int(head_count) if head_count is not None else 0
    except (TypeError, ValueError):
        return None

    if layers <= 0:
        return None

    if isinstance(kv_heads_raw, list):
        try:
            kv_heads = [int(h) for h in kv_heads_raw]
        except (TypeError, ValueError):
            return None
        if not kv_heads:
            return None
    elif kv_heads_raw is not None:
        try:
            kv_heads = int(kv_heads_raw)
        except (TypeError, ValueError):
            return None
        if kv_heads <= 0:
            return None
    elif head_count > 0:
        kv_heads = head_count
    else:
        return None

    if key_length is not None:
        try:
            k_head_dim = int(key_length)
        except (TypeError, ValueError):
            return None
    elif embedding_dim > 0 and head_count > 0:
        k_head_dim = embedding_dim // head_count
    else:
        return None

    if k_head_dim <= 0:
        return None

    if value_length is not None:
        try:
            v_head_dim = int(value_length)
        except (TypeError, ValueError):
            v_head_dim = k_head_dim
        if v_head_dim <= 0:
            v_head_dim = k_head_dim
    else:
        v_head_dim = k_head_dim

    ctx_len = None
    if context_length is not None:
        try:
            c = int(context_length)
            if c > 0:
                ctx_len = c
        except (TypeError, ValueError):
            pass

    fai_val = None
    if fai is not None:
        try:
            f_int = int(fai)
            if f_int >= 2:
                fai_val = f_int
        except (TypeError, ValueError):
            pass

    sw_val = None
    if sw is not None:
        try:
            s_int = int(sw)
            if s_int > 0:
                sw_val = s_int
        except (TypeError, ValueError):
            pass

    swp_val = None
    if swp is not None:
        try:
            p_int = int(swp)
            if p_int >= 2:
                swp_val = p_int
        except (TypeError, ValueError):
            pass

    return {
        "arch": arch,
        "layers": layers,
        "embedding_dim": embedding_dim,
        "head_count": head_count,
        "kv_heads": kv_heads,
        "k_head_dim": k_head_dim,
        "v_head_dim": v_head_dim,
        "context_length": ctx_len,
        "full_attention_interval": fai_val,
        "sliding_window": sw_val,
        "sliding_window_pattern": swp_val,
    }


def kv_bytes_per_token_from_metadata(meta, kv_cache_type=DEFAULT_KV_CACHE_TYPE):
    """Compute KV cache bytes per token from parsed GGUF metadata.

    Returns (bytes_per_token, is_hybrid).
    Uses layers * kv_heads * (k_head_dim + v_head_dim) * bytes_per_element.
    Accounts for hybrid architectures only when metadata clearly provides
    per-layer kv_heads (with 0s) or full_attention_interval >= 2.
    """
    if not meta:
        return 0.0, False
    bpe = float(KV_CACHE_TYPE_BYTES.get(str(kv_cache_type or DEFAULT_KV_CACHE_TYPE).lower(), 2.0))
    head_dim_sum = int(meta["k_head_dim"]) + int(meta["v_head_dim"])
    if head_dim_sum <= 0:
        return 0.0, False
    kv_heads = meta["kv_heads"]
    if isinstance(kv_heads, list):
        total_kv_heads = sum(max(0, int(h)) for h in kv_heads)
        if total_kv_heads <= 0:
            return 0.0, False
        is_hybrid = any(int(h) == 0 for h in kv_heads)
        return total_kv_heads * head_dim_sum * bpe, is_hybrid
    layers = int(meta["layers"])
    fai = meta.get("full_attention_interval")
    if fai and int(fai) >= 2:
        kv_layers = max(1, layers // int(fai))
        return kv_layers * int(kv_heads) * head_dim_sum * bpe, True
    return layers * int(kv_heads) * head_dim_sum * bpe, False


def estimate_kv_bytes_per_token_fallback(model_gb, kv_cache_type=DEFAULT_KV_CACHE_TYPE):
    """Conservative KV bytes/token estimate by file-size class when GGUF metadata is unreadable.

    Base table is calibrated for FP16 (2.0 bytes/element) and scaled by the active KV cache type.
    """
    if model_gb <= 2.5:
        base_f16 = 32_768.0
    elif model_gb <= 6.5:
        base_f16 = 131_072.0
    elif model_gb <= 11.0:
        base_f16 = 196_608.0
    else:
        base_f16 = 262_144.0
    bpe = float(KV_CACHE_TYPE_BYTES.get(str(kv_cache_type or DEFAULT_KV_CACHE_TYPE).lower(), 2.0))
    return base_f16 * (bpe / 2.0)


def round_down_context(raw_tokens, native_context=None):
    """Cap by native context length (if known) and round down to clean context steps."""
    capped = int(raw_tokens)
    if native_context and int(native_context) > 0:
        capped = min(capped, int(native_context))
    chosen = None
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


def _max_auto_parallel_for_preset(usage_preset):
    preset = str(usage_preset or "").strip().lower()
    if preset == "agent":
        return AGENT_MAX_AUTO_PARALLEL
    return DEFAULT_MAX_AUTO_PARALLEL


def select_auto_parallel(total_context, usage_preset=None, max_parallel=None):
    """Prefer 1 slot with the largest context; scale parallel only while per-slot >= 65536.

    Agent preset caps auto-parallel at 2 slots (e.g. 131072 x 2 at 262144 total);
    Chat / uncapped presets can scale up to 4 slots.
    """
    cap = int(max_parallel) if max_parallel is not None else _max_auto_parallel_for_preset(usage_preset)
    if cap >= 4 and total_context >= 4 * AGENT_COMFORT_FLOOR:
        return 4
    if cap >= 2 and total_context >= 2 * AGENT_COMFORT_FLOOR:
        return 2
    return 1


def format_sizing_summary(context, parallel, model_gb, kv_bytes_per_token, total_vram,
                          is_estimate=False, is_manual=False, kv_cache_type=DEFAULT_KV_CACHE_TYPE):
    per_slot = int(context) // max(1, int(parallel))
    kv_kb = float(kv_bytes_per_token) / 1024.0
    slot_label = "1 slot" if int(parallel) == 1 else f"{int(parallel)} slots"
    est_suffix = " est." if is_estimate else ""
    total_suffix = f"{int(context)} total; " if int(parallel) > 1 else ""
    mode_suffix = ", manual" if is_manual else ""
    kv_type = str(kv_cache_type or DEFAULT_KV_CACHE_TYPE).lower()
    return (
        f"Context {per_slot} x {slot_label} "
        f"({total_suffix}model {model_gb:.2f} GB, KV {kv_type} ~{kv_kb:.1f} KB/token{est_suffix}, "
        f"VRAM {total_vram:.1f} GB{mode_suffix})"
    )


def choose_runtime_details(model_path, total_vram, free_vram, config=None,
                           kv_cache_type=DEFAULT_KV_CACHE_TYPE):
    cfg = CONFIG if config is None else config
    kv_type = str(kv_cache_type or DEFAULT_KV_CACHE_TYPE).lower()
    path = Path(model_path)
    model_gb = path.stat().st_size / (1024 ** 3)
    meta = read_gguf_metadata(path)
    kv_bytes, is_hybrid = (
        kv_bytes_per_token_from_metadata(meta, kv_cache_type=kv_type) if meta else (0.0, False)
    )
    if meta and kv_bytes > 0:
        sizing_source = "gguf_metadata"
        native_context = meta.get("context_length")
    else:
        kv_bytes = estimate_kv_bytes_per_token_fallback(model_gb, kv_cache_type=kv_type)
        is_hybrid = False
        native_context = None
        sizing_source = "fallback_estimate"

    budget_gb = max(0.0, float(total_vram) - model_gb - COMPUTE_BUFFER_GB - SAFETY_MARGIN_GB)
    budget_bytes = budget_gb * (1024 ** 3)
    raw_max_ctx = int(budget_bytes // kv_bytes) if kv_bytes > 0 else 0
    auto_context = round_down_context(raw_max_ctx, native_context=native_context)

    raw_context = str(cfg.get("context_size", "AUTO") or "AUTO")
    manual_context = raw_context in CONTEXT_SIZE_MAP
    context = CONTEXT_SIZE_MAP[raw_context] if manual_context else auto_context

    usage_preset = str(cfg.get("usage_preset", "agent") or "agent").strip().lower()
    raw_parallel = str(cfg.get("parallel_requests", "AUTO") or "AUTO")
    manual_parallel = raw_parallel in ("1", "2", "4")
    parallel = (
        int(raw_parallel)
        if manual_parallel
        else select_auto_parallel(context, usage_preset=usage_preset)
    )

    sizing_summary = format_sizing_summary(
        context, parallel, model_gb, kv_bytes, float(total_vram),
        is_estimate=(sizing_source == "fallback_estimate"),
        is_manual=(manual_context or manual_parallel),
        kv_cache_type=kv_type,
    )
    return {
        "parallel": parallel,
        "context": context,
        "per_slot_context": context // max(1, parallel),
        "model_gb": model_gb,
        "kv_bytes_per_token": kv_bytes,
        "kv_cache_type": kv_type,
        "budget_gb": budget_gb,
        "native_context": native_context,
        "sizing_source": sizing_source,
        "is_hybrid": is_hybrid,
        "manual_context": manual_context,
        "manual_parallel": manual_parallel,
        "sizing_summary": sizing_summary,
        "metadata": meta,
    }


def choose_runtime(model_path, total_vram, free_vram):
    details = choose_runtime_details(model_path, total_vram, free_vram)
    return details["parallel"], details["context"], details["model_gb"]


def select_server_tuning(gpu_name, total_vram, flash_attn=True, kv_cache_type=None, cache_prompt=None):
    """Select verified llama-server speed & caching options for the allocated GPU."""
    fa_enabled = bool(flash_attn)
    # llama.cpp requires Flash Attention for quantized V cache; fall back to f16 if FA is off.
    kv_type = "f16" if not fa_enabled else str(kv_cache_type or DEFAULT_KV_CACHE_TYPE).lower()
    is_l4_or_larger = float(total_vram or 0.0) >= 20.0 or "L4" in (gpu_name or "").upper()
    caching_enabled = bool(CONFIG.get("prompt_caching", True)) if cache_prompt is None else bool(cache_prompt)
    return {
        "flash_attn": fa_enabled,
        "kv_cache_type": kv_type,
        "batch_size": L4_BATCH_SIZE if is_l4_or_larger else T4_BATCH_SIZE,
        "ubatch_size": UBATCH_SIZE,
        "cache_prompt": caching_enabled,
        "cache_reuse": PROMPT_CACHE_REUSE_MIN,
        "cache_ram_mib": PROMPT_CACHE_RAM_MIB,
        "slot_prompt_similarity": SLOT_PROMPT_SIMILARITY,
    }


def build_llama_server_command(binary, model_path, context, parallel, alias, tuning):
    """Build llama-server argv with verified prompt caching, batching, FA, and KV cache flags.

    Never passes --slot-save-path so prompt cache stays strictly in-memory for the active session.
    """
    command = [
        str(binary),
        "--model", str(model_path),
        "--host", "127.0.0.1",
        "--port", "8000",
        "--ctx-size", str(int(context)),
        "--parallel", str(int(parallel)),
        "--n-gpu-layers", "999",
        "--alias", str(alias),
        "--batch-size", str(int(tuning["batch_size"])),
        "--ubatch-size", str(int(tuning["ubatch_size"])),
    ]
    if tuning.get("cache_prompt", True):
        command.extend([
            "--cache-prompt",
            "--cache-reuse", str(int(tuning["cache_reuse"])),
            "--cache-ram", str(int(tuning["cache_ram_mib"])),
            "--slot-prompt-similarity", str(tuning["slot_prompt_similarity"]),
        ])
    else:
        command.append("--no-cache-prompt")
    if tuning.get("flash_attn"):
        kv_type = str(tuning.get("kv_cache_type") or DEFAULT_KV_CACHE_TYPE).lower()
        command.extend([
            "--flash-attn", "on",
            "--cache-type-k", kv_type,
            "--cache-type-v", kv_type,
        ])
    else:
        command.extend(["--flash-attn", "off"])
    return command


def _is_oom_error(text):
    return bool(_OOM_RE.search(text or ""))


def _is_flash_attn_error(text):
    return bool(_FA_UNSUPPORTED_RE.search(text or ""))


def _next_lower_context(current_context):
    lower = None
    for step in ALL_CONTEXT_STEPS:
        if step < int(current_context):
            lower = step
        else:
            break
    return lower


SERVER_HEALTH_HEARTBEAT_INTERVAL = 8.0   # <=10s heartbeat (with 2s poll/urlopen margin) to prevent exec silence timeout
SERVER_HEALTH_TIMEOUT_SECONDS = 360.0    # 6 min bounded wall-clock deadline per server start attempt


def _read_server_log_slice(log_offset=0, max_bytes=8192):
    try:
        if not SERVER_LOG.exists():
            return ""
        size = SERVER_LOG.stat().st_size
        start = max(int(log_offset), size - int(max_bytes))
        with SERVER_LOG.open("rb") as fh:
            fh.seek(start)
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _read_last_server_log_line(log_offset=0, max_len=160):
    text = _read_server_log_slice(log_offset=log_offset)
    for line in reversed(text.splitlines()):
        cleaned = line.strip()
        if cleaned:
            return cleaned[:max_len]
    return ""


def start_llama_server(binary, model_path, initial_context, initial_parallel,
                       auto_parallel=True, max_oom_retries=MAX_OOM_RETRIES,
                       poll_interval=2.0, max_polls=180, tuning=None,
                       auto_context_recompute=None,
                       heartbeat_interval=SERVER_HEALTH_HEARTBEAT_INTERVAL,
                       health_timeout=SERVER_HEALTH_TIMEOUT_SECONDS):
    context = int(initial_context)
    parallel = int(initial_parallel)
    active_tuning = tuning if tuning is not None else select_server_tuning("", 15.0)
    fa_fallback_used = False
    oom_retries = 0
    while True:
        log_offset = 0
        try:
            if SERVER_LOG.exists():
                log_offset = SERVER_LOG.stat().st_size
        except OSError:
            pass
        log = SERVER_LOG.open("ab", buffering=0)
        command = build_llama_server_command(
            binary, model_path, context, parallel,
            CONFIG["repo_id"].split("/")[-1], active_tuning,
        )
        server = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=True,
        )
        start_time = time.monotonic()
        last_heartbeat = start_time
        exited = False
        for _ in range(max_polls):
            if server.poll() is not None:
                exited = True
                break
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                    if response.status < 500:
                        return server, context, parallel, oom_retries
            except Exception:
                pass
            now = time.monotonic()
            elapsed = now - start_time
            if health_timeout is not None and elapsed >= health_timeout:
                break
            if heartbeat_interval and heartbeat_interval > 0 and (now - last_heartbeat) >= heartbeat_interval:
                last_heartbeat = now
                last_line = _read_last_server_log_line(log_offset=log_offset)
                msg = f"Waiting for llama-server to become ready ({int(elapsed)}s elapsed)"
                if last_line:
                    msg += f" — {last_line}"
                emit("starting_server", msg, 89)
            time.sleep(poll_interval)
        if exited:
            attempt_log = ""
            tail = ""
            try:
                if SERVER_LOG.exists():
                    raw = SERVER_LOG.read_bytes()
                    attempt_log = raw[log_offset:].decode("utf-8", errors="replace")
                    tail = raw.decode("utf-8", errors="replace")[-1000:].strip()
            except OSError:
                pass
            if active_tuning.get("flash_attn") and not fa_fallback_used and _is_flash_attn_error(attempt_log):
                fa_fallback_used = True
                active_tuning["flash_attn"] = False
                active_tuning["kv_cache_type"] = "f16"
                if auto_context_recompute is not None:
                    new_ctx, new_par = auto_context_recompute("f16")
                    context = int(new_ctx)
                    if auto_parallel:
                        parallel = int(new_par)
                emit(
                    "starting_server",
                    f"Flash Attention unsupported on this model/GPU; falling back to --flash-attn off "
                    f"with f16 KV cache (context {context} x {parallel} slot(s)).",
                    88,
                )
                continue
            if _is_oom_error(attempt_log) and oom_retries < max_oom_retries:
                next_ctx = _next_lower_context(context)
                if next_ctx is not None:
                    prev_ctx = context
                    context = next_ctx
                    oom_retries += 1
                    if auto_parallel:
                        parallel = select_auto_parallel(
                            context, usage_preset=CONFIG.get("usage_preset", "agent"),
                        )
                    emit(
                        "starting_server",
                        f"llama-server hit OOM at context {prev_ctx}; stepping down to "
                        f"{context} x {parallel} slot(s) (retry {oom_retries}/{max_oom_retries}).",
                        88,
                    )
                    continue
            if tail:
                raise RuntimeError(f"llama-server exited during startup: {tail}")
            raise RuntimeError("llama-server exited during startup; inspect the remote server log.")
        elapsed = int(time.monotonic() - start_time)
        tail = _read_server_log_slice(log_offset=log_offset)[-1000:].strip()
        try:
            if server.poll() is None:
                server.terminate()
        except Exception:
            pass
        if tail:
            raise RuntimeError(
                f"llama-server did not become healthy before the startup timeout ({elapsed}s elapsed). "
                f"Last server log lines:\n{tail}"
            )
        raise RuntimeError(
            f"llama-server did not become healthy before the startup timeout ({elapsed}s elapsed)."
        )


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    emit("inspecting_gpu", "Inspecting the allocated Colab GPU and available VRAM.", 8)
    gpu_name, total_vram, free_vram = gpu_info()
    emit("gpu_ready", f"Allocated {gpu_name} ({total_vram:.1f} GB VRAM).", 12)
    binary, build_info = build_server(gpu_name)
    model_path, selected_filename = download_model(free_vram)
    tuning = select_server_tuning(gpu_name, total_vram)
    details = choose_runtime_details(
        model_path, total_vram, free_vram, kv_cache_type=tuning["kv_cache_type"],
    )
    if details["sizing_source"] == "fallback_estimate":
        emit(
            "starting_server",
            f"GGUF metadata unavailable; using conservative KV estimate "
            f"(~{details['kv_bytes_per_token'] / 1024.0:.1f} KB/token for {details['model_gb']:.2f} GB model, "
            f"{tuning['kv_cache_type']}).",
            87,
        )
    emit(
        "starting_server",
        f"Starting llama-server: {details['sizing_summary']} "
        f"[FA {'on' if tuning['flash_attn'] else 'off'}, batch {tuning['batch_size']}/{tuning['ubatch_size']}, "
        f"prompt-cache {'on' if tuning['cache_prompt'] else 'off'}]",
        88,
    )

    def _recompute_for_kv(new_kv_type):
        new_details = choose_runtime_details(
            model_path, total_vram, free_vram, kv_cache_type=new_kv_type,
        )
        return new_details["context"], new_details["parallel"]

    server, context, parallel, oom_retries = start_llama_server(
        binary, model_path, details["context"], details["parallel"],
        auto_parallel=not details["manual_parallel"],
        tuning=tuning,
        auto_context_recompute=_recompute_for_kv if not details["manual_context"] else None,
    )
    final_kv_type = tuning["kv_cache_type"]
    if final_kv_type != details["kv_cache_type"]:
        details = choose_runtime_details(
            model_path, total_vram, free_vram, kv_cache_type=final_kv_type,
        )
    sizing_summary = format_sizing_summary(
        context, parallel, details["model_gb"], details["kv_bytes_per_token"], total_vram,
        is_estimate=(details["sizing_source"] == "fallback_estimate"),
        is_manual=(details["manual_context"] or details["manual_parallel"]),
        kv_cache_type=final_kv_type,
    )
    if oom_retries > 0:
        sizing_summary += f" [after {oom_retries} OOM step-down(s)]"
    data = {
        "gpu_name": gpu_name,
        "filename": selected_filename,
        "vram_total_gb": round(total_vram, 2),
        "vram_free_gb": round(free_vram, 2),
        "parallel": parallel,
        "context": context,
        "per_slot_context": context // max(1, parallel),
        "model_gb": round(details["model_gb"], 2),
        "kv_bytes_per_token": round(details["kv_bytes_per_token"], 1),
        "kv_cache_type": final_kv_type,
        "flash_attn": bool(tuning["flash_attn"]),
        "batch_size": int(tuning["batch_size"]),
        "ubatch_size": int(tuning["ubatch_size"]),
        "cache_prompt": bool(tuning["cache_prompt"]),
        "cache_reuse": int(tuning["cache_reuse"]),
        "sizing_source": details["sizing_source"],
        "sizing_summary": sizing_summary,
        "oom_retries": oom_retries,
        "server_pid": server.pid,
        **build_info,
    }
    STATUS_FILE.write_text(json.dumps(data), encoding="utf-8")
    if CONFIG.get("upload_build_to_drive"):
        emit("drive_upload", "Optional Google Drive build upload requested; starting the Colab Drive mount flow.", 96)
        try:
            from google.colab import drive
            drive.mount("/content/drive")
            target = Path("/content/drive/MyDrive/LocalColab")
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ARCHIVE, target / "llama-build.tar.gz")
            emit("drive_upload", "Build archive copied to Google Drive.", 98)
        except Exception as exc:
            emit("drive_upload_skipped", "Drive upload could not be completed; the local cache remains available: " + str(exc)[:180], 98)
    emit("running", "OpenAI-compatible model server is healthy inside Colab.", 100)
    print("LOCALCOLAB_RESULT=" + json.dumps(data, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
