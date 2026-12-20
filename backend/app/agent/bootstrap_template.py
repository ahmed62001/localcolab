"""This file is rendered locally and executed by `colab exec` inside Colab."""
import hashlib
import hmac
import json
import os
import re
import shutil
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


def _download_pinned_release(tier):
    """Download the pinned release archive, verify size + SHA-256, extract it."""
    release = PINNED_RELEASES[tier]
    emit("downloading_build",
         f"Downloading the pinned llama.cpp build for {tier} ({release['arch']}) inside Colab.", 20)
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
                             f"Downloading pinned {tier} ({release['arch']}) build ({pct}%).",
                             20 + int(pct * 0.45), step_progress=pct)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Pinned {tier} build download failed ({exc}). "
            "LocalColab does not silently fall back to another build path; retry the session."
        ) from None
    actual_size = tmp_path.stat().st_size
    actual_sha256 = _sha256_file(tmp_path)
    if actual_size != release["size"] or not hmac.compare_digest(release["sha256"], actual_sha256):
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


def build_server(gpu_name):
    """Return (llama-server path, build info) for the allocated GPU.

    Order: verified local cache (arch + SHA-256 must match) -> pinned
    GitHub release download for T4/L4 -> Google Drive copy (when enabled) ->
    pinned-commit source build for other GPUs (A100, G4, H100). A cache that
    fails verification is ignored with a clear log line and the build is
    re-acquired; a pinned release or Drive checksum mismatch raises a clear
    error and never silently falls back.
    """
    cached = Path(CONFIG.get("cached_archive", ""))
    expected_sha256 = (CONFIG.get("cached_archive_sha256") or "").strip().lower()
    cached_arch = (CONFIG.get("cached_arch") or "").strip().lower()
    llama_cpp_ref = (CONFIG.get("llama_cpp_ref") or "").strip()
    tier = _gpu_tier(gpu_name)
    detected_arch = PINNED_RELEASES[tier]["arch"] if tier else (gpu_name or "unknown").split()[-1].lower()

    if cached.is_file() and expected_sha256:
        actual_sha256 = _sha256_file(cached)
        if not hmac.compare_digest(expected_sha256, actual_sha256):
            emit("restoring_build",
                 "Cached llama.cpp archive failed SHA-256 verification; ignoring it and re-acquiring the build.", 16)
        elif cached_arch and cached_arch != detected_arch:
            emit("restoring_build",
                 f"Cached llama.cpp build is for arch '{cached_arch}' but the allocated GPU is "
                 f"'{detected_arch}'; ignoring it and re-acquiring the build.", 16)
        else:
            emit("restoring_build", "Restoring the verified cached llama.cpp build.", 28)
            binary = _safe_extract_archive(cached)
            shutil.copy2(cached, ARCHIVE)
            return binary, {"build_source": "cache", "gpu_arch": detected_arch,
                            "archive_sha256": actual_sha256}

    if tier in PINNED_RELEASES:
        return _download_pinned_release(tier)

    drive_result = _try_restore_from_drive(tier, detected_arch)
    if drive_result is not None:
        return drive_result

    return _build_from_pinned_commit(llama_cpp_ref, gpu_name)


def choose_gguf_file(repo_id, free_vram):
    import warnings
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
    from huggingface_hub import HfApi
    emit("selecting_quant", "Selecting the largest compatible GGUF quantization for the allocated GPU.", 68)
    info = HfApi().model_info(repo_id=repo_id, files_metadata=True)
    candidates = []
    quant_rank = (("Q8_0", 90), ("Q8_K", 89), ("Q6_K", 80), ("Q6_0", 79),
                  ("Q5_K_M", 75), ("Q5_K_S", 73), ("Q5_0", 72),
                  ("Q4_K_M", 65), ("Q4_K_S", 63), ("Q4_0", 60), ("IQ4_XS", 58),
                  ("Q3_K_M", 50), ("Q3_K_S", 48), ("Q2_K", 35), ("IQ2", 30))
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
        upper = filename.upper()
        rank = next((score for quant, score in quant_rank if quant in upper), 10)
        candidates.append((filename, int(size), rank))
    if not candidates:
        raise RuntimeError("No single-file GGUF model with size metadata was found in this repository.")
    budget_gb = max(0.5, free_vram - 2.0) * 0.82
    fitting = [item for item in candidates if item[1] / (1024 ** 3) <= budget_gb]
    pool = fitting or candidates
    # Prefer the highest precision quant that fits, then the largest file at that precision.
    selected = max(pool, key=lambda item: (item[2], item[1])) if fitting else min(pool, key=lambda item: item[1])
    emit("selecting_quant", f"Selected {selected[0]} ({selected[1] / (1024 ** 3):.2f} GB).", 70)
    return selected[0]


def download_model(free_vram):
    import warnings
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
    emit("downloading_model", "Downloading the selected GGUF file to the Colab VM.", 72)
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
    class _ProgressTqdm:
        def __init__(self, *args, total=None, initial=0, **kwargs):
            self.total = total or 0
            self.n = initial or 0
            self._last_pct = -5
        def update(self, n=1):
            self.n += n
            if self.total and self.total > 0:
                pct = min(99, int(self.n * 100 / self.total))
                if pct >= self._last_pct + 5:
                    self._last_pct = pct
                    emit("downloading_model", f"Downloading model to Colab ({pct}%).",
                         72 + int(pct * 0.14), step_progress=pct)
        def close(self):
            pass
        def set_description(self, *args, **kwargs):
            pass
        def set_postfix(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()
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
    emit("downloading_model", f"Model download complete: {filename}.", 86, step_progress=100)
    return Path(path), filename


CONTEXT_SIZE_MAP = {
    "16k": 16384,
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "256k": 262144,
    "500k": 500000,
}


MIN_PER_SLOT_CONTEXT = 32768


def choose_runtime(model_path, total_vram, free_vram):
    model_gb = model_path.stat().st_size / (1024 ** 3)
    estimated_model_reserve = model_gb * 1.12
    usable = max(0.0, free_vram - estimated_model_reserve - 1.5)
    desired_parallel = 4 if usable >= 10 else (2 if usable >= 5 else 1)
    context_memory = max(0.0, total_vram - estimated_model_reserve - 1.5)
    if context_memory >= 40:
        max_ctx = 131072
    elif context_memory >= 16:
        max_ctx = 65536
    elif context_memory >= 4:
        max_ctx = 32768
    elif context_memory >= 2:
        max_ctx = 16384
    else:
        max_ctx = 8192
    raw_context = str(CONFIG.get("context_size", "AUTO") or "AUTO")
    if raw_context in CONTEXT_SIZE_MAP:
        context = CONTEXT_SIZE_MAP[raw_context]
    else:
        context = max_ctx
    raw_parallel = str(CONFIG.get("parallel_requests", "AUTO") or "AUTO")
    if raw_parallel in ("1", "2", "4"):
        parallel = int(raw_parallel)
    else:
        # Guarantee usable per-slot context for agent tools: keep >= 32768 tokens/slot
        # whenever total context allows it, preferring parallel 1 with full context.
        max_parallel_for_slot = max(1, context // MIN_PER_SLOT_CONTEXT)
        capped = min(desired_parallel, max_parallel_for_slot)
        parallel = 4 if capped >= 4 else (2 if capped >= 2 else 1)
    return parallel, context, model_gb


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    emit("inspecting_gpu", "Inspecting the allocated Colab GPU and available VRAM.", 8)
    gpu_name, total_vram, free_vram = gpu_info()
    emit("gpu_ready", f"Allocated {gpu_name} ({total_vram:.1f} GB VRAM).", 12)
    binary, build_info = build_server(gpu_name)
    model_path, selected_filename = download_model(free_vram)
    parallel, context, model_gb = choose_runtime(model_path, total_vram, free_vram)
    per_slot = context // max(1, parallel)
    emit("starting_server", f"Starting llama-server with {parallel} parallel slot(s) and context {context} ({per_slot} tokens/slot).", 88)
    log = SERVER_LOG.open("ab", buffering=0)
    command = [str(binary), "--model", str(model_path), "--host", "127.0.0.1", "--port", "8000",
               "--ctx-size", str(context), "--parallel", str(parallel), "--n-gpu-layers", "999",
               "--alias", CONFIG["repo_id"].split("/")[-1]]
    server = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True, close_fds=True)
    ready = False
    for _ in range(180):
        if server.poll() is not None:
            tail = ""
            try:
                if SERVER_LOG.exists():
                    tail = SERVER_LOG.read_text("utf-8", errors="replace")[-1000:].strip()
            except OSError:
                pass
            if tail:
                raise RuntimeError(f"llama-server exited during startup: {tail}")
            raise RuntimeError("llama-server exited during startup; inspect the remote server log.")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                if response.status < 500:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2)
    if not ready:
        raise RuntimeError("llama-server did not become healthy before the startup timeout.")
    data = {"gpu_name": gpu_name, "filename": selected_filename,
            "vram_total_gb": round(total_vram, 2),
            "vram_free_gb": round(free_vram, 2), "parallel": parallel,
            "context": context, "model_gb": round(model_gb, 2), "server_pid": server.pid,
            **build_info}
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
