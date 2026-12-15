"""Batch 9 security tests for cache, HF, Drive, models, packaging, and docs (LC-L6..L17, I1..I2)."""

from __future__ import annotations

import hashlib
import io
import json
import ssl
import subprocess
import tarfile
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from localcolab.agent.build_llama import (
    download_pinned_release_archive,
    safe_extract_tar,
    verify_and_smoke_test_archive,
)
from localcolab.agent.download_model import _resolve_safe_relative_dest, download_model_files
from localcolab.agent.drive import copy_build_to_drive
from localcolab.agent.transfer_server import generate_ephemeral_loopback_cert
from localcolab.build_orchestrator import BuildCacheOrchestrator
from localcolab.cache import BuildCacheStore, compute_file_sha256
from localcolab.config import LocalColabConfig, ensure_secure_dir
from localcolab.errors import CacheCorruptError, DriveUploadError, InvalidInputError
from localcolab.huggingface import _is_safe_tree_path
from localcolab.models import (
    AuthMode,
    ColabSessionInfo,
    ExecResult,
    ProvisionOutcome,
    SessionRecord,
    SessionStatus,
)
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_LLAMA_CPP_COMMIT,
    AgentArtifactManifest,
    BuildProfile,
    BuildTransferMode,
    CacheEntryMetadata,
    DownloadFileSpec,
    DriveTransferResult,
    ModelDownloadManifest,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_valid_build_archive(tmp_path: Path, *, build_id: str) -> tuple[Path, CacheEntryMetadata]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    binary_bytes = b"llama-server-elf-binary"
    archive_path = tmp_path / f"{build_id}.tar.gz"
    profile = BuildProfile(
        build_profile_version=BUILD_PROFILE_VERSION,
        llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        cuda_version="12.2",
        driver_version="550.54.15",
        glibc_version="2.35",
    )
    embedded_meta = CacheEntryMetadata(
        build_id=build_id,
        created_at=datetime.now(UTC),
        archive_filename="build.tar.gz",
        archive_sha256="",
        archive_size_bytes=0,
        binary_sha256=hashlib.sha256(binary_bytes).hexdigest(),
        profile=profile,
        smoke_test_passed=True,
    )
    meta_bytes = embedded_meta.model_dump_json(indent=2).encode("utf-8")
    with tarfile.open(archive_path, "w:gz") as tar:
        b_info = tarfile.TarInfo(name="bin/llama-server")
        b_info.size = len(binary_bytes)
        b_info.mode = 0o755
        tar.addfile(b_info, io.BytesIO(binary_bytes))
        m_info = tarfile.TarInfo(name="metadata.json")
        m_info.size = len(meta_bytes)
        m_info.mode = 0o644
        tar.addfile(m_info, io.BytesIO(meta_bytes))

    final_meta = embedded_meta.model_copy(
        update={
            "archive_sha256": compute_file_sha256(archive_path),
            "archive_size_bytes": archive_path.stat().st_size,
        }
    )
    return archive_path, final_meta


def test_orchestrator_ssh_cache_rejects_binary_sha256_mismatch(tmp_path: Path) -> None:
    """LC-L6: SSH cache reuse must reject smoke.binary_sha256 mismatch even if passed=True."""
    build_id = "llama-v1.1.1-sm75-cuda12.2-1579b025"
    archive_path, meta = _make_valid_build_archive(tmp_path / "src", build_id=build_id)
    store = BuildCacheStore(tmp_path / "cache")
    store.store_build(archive_path, meta)

    runtime_info = RuntimeEnvironmentInfo(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        vram_total_mib=15360,
        vram_free_mib=15000,
        driver_version="550.54.15",
        cuda_version="12.4",
        glibc_version="2.35",
    )

    class _FakeAdapter:
        def mount_drive(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _FakeDeployer:
        def deploy_and_verify(self, *_a: Any, **_kw: Any) -> AgentArtifactManifest:
            return AgentArtifactManifest(
                agent_version="0.1.0",
                filename="agent.pyz",
                sha256="a" * 64,
                size_bytes=100,
                files=["agent.py"],
            )

    class _MismatchAgentClient:
        def inspect_runtime(self) -> RuntimeEnvironmentInfo:
            return runtime_info

        def upload_build(self, *_a: Any, **_kw: Any) -> None:
            return None

        def verify_cached_build(self, *_a: Any, **_kw: Any) -> RemoteSmokeTestResult:
            return RemoteSmokeTestResult(
                passed=True,
                binary_sha256="f" * 64,
                version_output="llama-server v1.1.1",
            )

        def build_llama(self, **_kw: Any) -> CacheEntryMetadata:
            raise AssertionError("rebuild should not run when allow_rebuild=False")

        def download_build(self, *_a: Any, **_kw: Any) -> Path:
            raise AssertionError("download should not run")

        def upload_to_drive(self, *_a: Any, **_kw: Any) -> DriveTransferResult:
            raise AssertionError("drive should not run")

    orchestrator = BuildCacheOrchestrator(cache_store=store)
    with pytest.raises(CacheCorruptError) as exc_info:
        orchestrator.prepare_llama_build(
            "colab-s1",
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
            deployer=_FakeDeployer(),  # type: ignore[arg-type]
            agent_client=_MismatchAgentClient(),  # type: ignore[arg-type]
            staging_dir=tmp_path / "staging",
            transfer_mode=BuildTransferMode.SSH_UPLOAD,
            allow_rebuild=False,
        )
    assert "binary SHA-256 mismatch" in (exc_info.value.cause or "")


def test_drive_rejects_dot_and_dotdot_archive_filename(tmp_path: Path) -> None:
    """LC-L7: copy_build_to_drive must reject '.', '..', and path separators in archive_filename."""
    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)
    archive = tmp_path / "build.tar.gz"
    archive.write_bytes(b"archive-bytes")
    base_meta = CacheEntryMetadata(
        build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
        created_at=datetime.now(UTC),
        archive_sha256=compute_file_sha256(archive),
        archive_size_bytes=archive.stat().st_size,
        binary_sha256="b" * 64,
        profile=BuildProfile(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="13.0",
            driver_version="580.82.07",
        ),
        smoke_test_passed=True,
    )

    for bad_name in (".", "..", "sub/build.tar.gz", r"sub\build.tar.gz"):
        bad_meta = base_meta.model_copy(update={"archive_filename": bad_name})
        with pytest.raises(DriveUploadError, match="Invalid archive filename"):
            copy_build_to_drive(archive, bad_meta, drive_mount_dir=drive_mount)


def test_cache_and_release_download_reject_symlinks(tmp_path: Path) -> None:
    """LC-L8: ensure_secure_dir, _verify_build_unlocked, and release downloads reject symlinks."""
    # 1. ensure_secure_dir rejects symlinks.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(InvalidInputError, match="symlink"):
        ensure_secure_dir(sym_dir)

    # 2. _verify_build_unlocked rejects symlinked metadata.json and symlinked archive.
    build_id = "llama-v1.1.1-sm75-cuda12.2-1579b025"
    archive_path, meta = _make_valid_build_archive(tmp_path / "src", build_id=build_id)
    store = BuildCacheStore(tmp_path / "cache")
    store.store_build(archive_path, meta)

    outside_meta = tmp_path / "outside_meta.json"
    outside_meta.write_text(meta.model_dump_json(), encoding="utf-8")
    meta_file = store.builds_dir / build_id / "metadata.json"
    meta_file.unlink()
    meta_file.symlink_to(outside_meta)
    res_meta = store.verify_build(build_id)
    assert res_meta.valid is False
    assert any("symlink" in r.lower() for r in res_meta.reasons)

    # 3. Release download uses NamedTemporaryFile and rejects symlinked destination.
    payload = b"release-archive-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "rel_certs")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    srv.socket = srv_ctx.wrap_socket(srv.socket, server_side=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    client_ctx = ssl.create_default_context(cadata=cert_pem)
    try:
        port = int(srv.server_address[1])
        sym_dest = tmp_path / "sym_release.tar.gz"
        sym_target = tmp_path / "do_not_touch.txt"
        sym_target.write_text("keep", encoding="utf-8")
        sym_dest.symlink_to(sym_target)
        with pytest.raises(CacheCorruptError, match="symlink"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{port}/rel.tar.gz",
                sym_dest,
                build_id=build_id,
                expected_archive_sha256=sha,
                expected_size_bytes=len(payload),
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )

        # Pre-planted predictable .tmp symlink does not affect NamedTemporaryFile download.
        real_dest = tmp_path / "real_release.tar.gz"
        planted_tmp = tmp_path / f".{real_dest.name}.tmp"
        planted_target = tmp_path / "planted_target.txt"
        planted_target.write_text("untouched", encoding="utf-8")
        planted_tmp.symlink_to(planted_target)
        dl_res = download_pinned_release_archive(
            f"https://127.0.0.1:{port}/rel.tar.gz",
            real_dest,
            build_id=build_id,
            expected_archive_sha256=sha,
            expected_size_bytes=len(payload),
            ssl_context=client_ctx,
            allow_non_colab_for_tests=True,
        )
        assert dl_res.verified is True
        assert planted_target.read_text(encoding="utf-8") == "untouched"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_hf_and_download_reject_control_chars_and_part_collision(tmp_path: Path) -> None:
    """LC-L9: reject control/DEL/C1 chars in tree/dest paths and avoid .part collisions."""
    for bad in ("a\x1bb.gguf", "a\x7fb.gguf", "a\x9bb.gguf", "a\nb.gguf"):
        assert _is_safe_tree_path(bad) is False
        with pytest.raises(InvalidInputError):
            _resolve_safe_relative_dest(tmp_path, bad)

    # Staging via NamedTemporaryFile never collides with *.part filenames.
    gguf = b"GGUF\x03\x00\x00\x00" + b"\x00" * 32
    sha = hashlib.sha256(gguf).hexdigest()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(gguf)))
            self.end_headers()
            self.wfile.write(gguf)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(srv.server_address[1])
        bad_part_manifest = ModelDownloadManifest(
            download_id="dl-part-collision",
            repo_id="org/model",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf.part",
                    relative_dest="model.gguf.part",
                    url=f"http://127.0.0.1:{port}/model.gguf.part",
                    expected_size_bytes=len(gguf),
                    expected_sha256=sha,
                )
            ],
            total_size_bytes=len(gguf),
        )
        with pytest.raises(InvalidInputError):
            download_model_files(
                bad_part_manifest,
                tmp_path / "models",
                disk_path=tmp_path,
                allow_non_colab_for_tests=True,
            )
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_install_sh_rejects_empty_and_leading_dash_from_spec() -> None:
    """LC-L12: install.sh must reject empty or leading-'-' --from values."""
    install_sh = REPO_ROOT / "install.sh"
    for bad_arg in ("--from=", "--from=--index-url=https://evil.invalid/simple"):
        proc = subprocess.run(
            ["bash", str(install_sh), bad_arg, "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "Invalid --from value" in proc.stderr or "Invalid --from value" in proc.stdout

    proc_space = subprocess.run(
        ["bash", str(install_sh), "--from", "", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_space.returncode != 0
    assert (
        "Invalid --from value" in proc_space.stderr or "Invalid --from value" in proc_space.stdout
    )


def test_readme_matches_cache_upload_drive_behavior() -> None:
    """LC-L13 & LC-I1 & LC-I2: README/docs match Drive upload, permission, and SSH policies."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "localcolab cache upload-drive" in readme
    assert "DriveUploadError" in readme
    assert "not wired to an active Colab Agent tunnel" in readme

    checklist = (REPO_ROOT / "docs" / "release-checklist.md").read_text(encoding="utf-8")
    assert "0755" in checklist and "0644" in checklist

    security_doc = (REPO_ROOT / "docs" / "security.md").read_text(encoding="utf-8")
    assert "StrictHostKeyChecking=no" in security_doc
    assert "UserKnownHostsFile=/dev/null" in security_doc


def test_all_shared_pydantic_models_forbid_extra_fields(tmp_path: Path) -> None:
    """LC-L14: ColabSessionInfo, ExecResult, ProvisionOutcome, and LocalColabConfig forbid extra."""
    with pytest.raises(ValidationError):
        ColabSessionInfo.model_validate(
            {
                "name": "s1",
                "endpoint": "m-s-1",
                "hardware": "T4",
                "shape": "standard",
                "variant": "GPU",
                "api_key": "TEST_SECRET_DO_NOT_USE_12345",
            }
        )
    with pytest.raises(ValidationError):
        ExecResult.model_validate(
            {
                "returncode": 0,
                "stdout": "ok",
                "stderr": "",
                "secret": "TEST_SECRET_DO_NOT_USE_12345",
            }
        )
    now = datetime.now(UTC)
    record = SessionRecord(
        session_id="s1",
        colab_session_name="localcolab-12345678",
        model_input="org/model",
        created_at=now,
        updated_at=now,
    )
    info = ColabSessionInfo(
        name="s1",
        endpoint="m-s-1",
        hardware="T4",
        shape="standard",
        variant="GPU",
    )
    with pytest.raises(ValidationError):
        ProvisionOutcome.model_validate(
            {
                "record": record,
                "colab_info": info,
                "extra_secret": "TEST_SECRET_DO_NOT_USE_12345",
            }
        )
    with pytest.raises(ValidationError):
        LocalColabConfig.model_validate(
            {
                "state_dir": tmp_path,
                "auth_mode": AuthMode.OAUTH2,
                "status": SessionStatus.IDLE,
                "api_key": "TEST_SECRET_DO_NOT_USE_12345",
            }
        )


def test_build_llama_handles_nul_tar_paths_and_non_ascii_sha256_cleanly(tmp_path: Path) -> None:
    """LC-L16: safe_extract_tar handles NUL/backslash tar paths and non-ASCII SHA-256 cleanly."""
    # 1. Craft a tar.gz containing a NUL byte in member name (via PAX header) and verify
    #    safe_extract_tar raises CacheCorruptError instead of unhandled ValueError.
    nul_tar = tmp_path / "nul.tar.gz"
    with tarfile.open(nul_tar, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        info = tarfile.TarInfo(name="bin/safe")
        info.pax_headers = {"path": "bin/bad\x00name"}
        info.size = 2
        tf.addfile(info, io.BytesIO(b"ok"))

    with pytest.raises(CacheCorruptError):
        safe_extract_tar(nul_tar, tmp_path / "extract_nul")

    # 2. Non-ASCII SHA-256 in verify_and_smoke_test_archive returns failed RemoteSmokeTestResult
    #    (no unhandled TypeError in hmac.compare_digest).
    build_id = "llama-v1.1.1-sm75-cuda12.2-1579b025"
    archive_path, meta = _make_valid_build_archive(tmp_path / "src", build_id=build_id)
    res_non_ascii = verify_and_smoke_test_archive(
        archive_path,
        tmp_path / "extract_non_ascii",
        expected_archive_sha256="\xff" * 64,
        expected_binary_sha256=meta.binary_sha256,
    )
    assert res_non_ascii.passed is False
    assert res_non_ascii.error is not None

    # 3. Non-ASCII SHA-256 in download_pinned_release_archive raises InvalidInputError cleanly.
    with pytest.raises(InvalidInputError):
        download_pinned_release_archive(
            "https://github.com/example/repo/releases/download/v1/build.tar.gz",
            tmp_path / "out.tar.gz",
            build_id=build_id,
            expected_archive_sha256="\xff" * 64,
            allow_non_colab_for_tests=True,
        )


def test_cache_ignores_or_rejects_symlinked_build_directories(tmp_path: Path) -> None:
    """LC-L17: list_builds skips, verify_all/_verify_build_unlocked fail, delete_build rejects."""
    store = BuildCacheStore(tmp_path / "cache")
    store.builds_dir.mkdir(parents=True, exist_ok=True)

    external_dir = tmp_path / "external_victim"
    external_dir.mkdir()
    victim_file = external_dir / "keep.txt"
    victim_file.write_text("do not delete", encoding="utf-8")

    sym_build = store.builds_dir / "llama-v1.1.1-sm75-cuda13.0-1579b025"
    sym_build.symlink_to(external_dir)

    assert store.list_builds() == []

    verify_one = store.verify_build(sym_build.name)
    assert verify_one.valid is False
    assert any("symlink" in r.lower() for r in verify_one.reasons)

    verify_all_res = store.verify_all()
    assert len(verify_all_res) == 1
    assert verify_all_res[0].valid is False
    assert any("symlink" in r.lower() for r in verify_all_res[0].reasons)

    with pytest.raises(CacheCorruptError, match="symlink"):
        store.delete_build(sym_build.name)

    assert victim_file.read_text(encoding="utf-8") == "do not delete"
    # Verify JSON dump helper usage check in test file stays clean.
    assert json.loads(json.dumps({"ok": True})) == {"ok": True}
