"""Unit tests for pinned GitHub release download, verification, and build orchestration."""

from __future__ import annotations

import hashlib
import io
import ssl
import tarfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from localcolab.agent.build_llama import download_pinned_release_archive
from localcolab.agent.main import build_control_handler
from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.build_orchestrator import BuildCacheOrchestrator, find_pinned_release
from localcolab.cache import BuildCacheStore
from localcolab.errors import BuildFailureError, CacheCorruptError, InvalidInputError
from localcolab.models import CommandResult
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_BUILD_RELEASES,
    PINNED_LLAMA_CPP_COMMIT,
    AgentArtifactManifest,
    BuildProfile,
    BuildTransferMode,
    BuildTransferPath,
    CacheEntryMetadata,
    ReleaseDownloadResult,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
    generate_control_secret,
)
from localcolab.ssh_forward import AgentHttpsClient


def _make_archive_bytes(binary_bytes: bytes = b"fake-llama-server-elf") -> tuple[bytes, str, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name="bin/llama-server")
        info.size = len(binary_bytes)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(binary_bytes))
    archive_bytes = buf.getvalue()
    archive_sha = hashlib.sha256(archive_bytes).hexdigest()
    binary_sha = hashlib.sha256(binary_bytes).hexdigest()
    return archive_bytes, archive_sha, binary_sha


def _t4_cuda13_runtime(
    *,
    cuda_version: str = "13.0",
    glibc_version: str = "2.39",
) -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name="Tesla T4",
        gpu_compute_capability="7.5",
        cuda_arch="75",
        vram_total_mib=15360,
        vram_free_mib=15000,
        driver_version="580.82.07",
        cuda_version=cuda_version,
        glibc_version=glibc_version,
    )


def _l4_cuda13_runtime(
    *,
    gpu_name: str = "NVIDIA L4",
    gpu_compute_capability: str = "8.9",
    cuda_arch: str = "89",
    cuda_version: str = "13.0",
    glibc_version: str = "2.39",
) -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name=gpu_name,
        gpu_compute_capability=gpu_compute_capability,
        cuda_arch=cuda_arch,
        vram_total_mib=23034,
        vram_free_mib=22800,
        driver_version="580.82.07",
        cuda_version=cuda_version,
        glibc_version=glibc_version,
    )


@contextmanager
def _https_release_server(
    tmp_path: Path,
    routes: dict[str, tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[int, ssl.SSLContext, list[dict[str, str]]]]:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "rel_certs")
    recorded_headers: list[dict[str, str]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            recorded_headers.append({k.lower(): v for k, v in self.headers.items()})
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            status, headers, body = entry
            self.send_response(status)
            for key, val in headers.items():
                self.send_header(key, val)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    server.socket = server_ctx.wrap_socket(server.socket, server_side=True)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client_ctx = ssl.create_default_context(cadata=cert_pem)
    try:
        yield int(server.server_address[1]), client_ctx, recorded_headers
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_download_pinned_release_enforces_colab_and_https_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    monkeypatch.setattr("localcolab.agent.build_llama.Path.is_dir", lambda self: False)

    with pytest.raises(BuildFailureError, match="outside a Google Colab"):
        download_pinned_release_archive(
            "https://example.invalid/build.tar.gz",
            tmp_path / "out.tar.gz",
            build_id="b1",
            expected_archive_sha256="a" * 64,
        )

    for bad_url in (
        "",
        "http://example.com/b.tar.gz",
        "file:///etc/passwd",
        "https://u@h/b.tar.gz",
    ):
        with pytest.raises(InvalidInputError):
            download_pinned_release_archive(
                bad_url,
                tmp_path / "out.tar.gz",
                build_id="b1",
                expected_archive_sha256="a" * 64,
                allow_non_colab_for_tests=True,
            )


def test_download_pinned_release_archive_happy_path_and_redirect(tmp_path: Path) -> None:
    payload, archive_sha, _ = _make_archive_bytes(b"binary-content-" * 8000)

    with _https_release_server(
        tmp_path,
        routes={
            "/release/build.tar.gz": (
                302,
                {"Location": "/cdn/build.tar.gz"},
                b"",
            ),
            "/cdn/build.tar.gz": (
                200,
                {"Content-Type": "application/gzip"},
                payload,
            ),
        },
    ) as (port, client_ctx, headers_log):
        dest = tmp_path / "builds" / "pinned.tar.gz"
        res = download_pinned_release_archive(
            f"https://127.0.0.1:{port}/release/build.tar.gz",
            dest,
            build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
            expected_archive_sha256=archive_sha,
            expected_size_bytes=len(payload),
            ssl_context=client_ctx,
            allow_non_colab_for_tests=True,
        )

    assert res.verified is True
    assert res.archive_sha256 == archive_sha
    assert res.archive_size_bytes == len(payload)
    assert dest.read_bytes() == payload
    assert not (dest.parent / f".{dest.name}.tmp").exists()
    assert all("authorization" not in h for h in headers_log)


def test_download_pinned_release_archive_rejects_errors_and_mismatches(tmp_path: Path) -> None:
    payload, archive_sha, _ = _make_archive_bytes(b"real-payload")

    with _https_release_server(
        tmp_path,
        routes={
            "/ok.tar.gz": (200, {}, payload),
        },
    ) as (port, client_ctx, _):
        dest_404 = tmp_path / "missing.tar.gz"
        with pytest.raises(BuildFailureError) as exc_404:
            download_pinned_release_archive(
                f"https://127.0.0.1:{port}/not-found.tar.gz",
                dest_404,
                build_id="b-404",
                expected_archive_sha256=archive_sha,
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )
        assert "--build-transfer ssh-upload" in exc_404.value.suggested_fix
        assert not dest_404.exists()
        assert not (tmp_path / f".{dest_404.name}.tmp").exists()

        dest_size = tmp_path / "bad_size.tar.gz"
        with pytest.raises(CacheCorruptError, match="size mismatch"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{port}/ok.tar.gz",
                dest_size,
                build_id="b-size",
                expected_archive_sha256=archive_sha,
                expected_size_bytes=len(payload) + 10,
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )
        assert not dest_size.exists()
        assert not (tmp_path / f".{dest_size.name}.tmp").exists()

        dest_hash = tmp_path / "bad_hash.tar.gz"
        with pytest.raises(CacheCorruptError, match="SHA-256 mismatch"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{port}/ok.tar.gz",
                dest_hash,
                build_id="b-hash",
                expected_archive_sha256="f" * 64,
                expected_size_bytes=len(payload),
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )
        assert not dest_hash.exists()
        assert not (tmp_path / f".{dest_hash.name}.tmp").exists()


def test_agent_handler_downloads_release_and_passes_7_point_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload, archive_sha, binary_sha = _make_archive_bytes(b"#!/bin/sh\necho llama-server v1.1.1\n")
    build_id = "llama-v1.1.1-sm75-cuda13.0-1579b025"

    class _FakeVerifyRunner:
        def run(self, args: Any, **kwargs: Any) -> CommandResult:
            _ = kwargs
            if args[0] == "ldd":
                return CommandResult(
                    args=tuple(args),
                    returncode=0,
                    stdout="libc.so.6 => /lib/libc.so.6\n",
                    stderr="",
                )
            return CommandResult(
                args=tuple(args),
                returncode=0,
                stdout="version: v1.1.1\n",
                stderr="",
            )

    monkeypatch.setattr(
        "localcolab.agent.build_llama.AgentSubprocessRunner",
        lambda: _FakeVerifyRunner(),
    )

    with _https_release_server(
        tmp_path,
        routes={f"/{build_id}.tar.gz": (200, {}, payload)},
    ) as (rel_port, rel_ctx, _):
        work_dir = tmp_path / "agent_work"
        builds_dir = work_dir / "builds"
        cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(work_dir / "certs")
        secret = generate_control_secret()
        shutdown_event = threading.Event()
        handler = build_control_handler(
            work_dir=work_dir,
            builds_dir=builds_dir,
            shutdown_event=shutdown_event,
            allow_non_colab_for_tests=True,
            release_ssl_context=rel_ctx,
        )

        with AgentHttpsServer(
            control_secret=secret,
            builds_dir=builds_dir,
            cert_path=cert_path,
            key_path=key_path,
            control_handler=handler,
            host="127.0.0.1",
            port=0,
        ) as agent_srv:
            client = AgentHttpsClient(
                port=agent_srv.port,
                control_secret=secret,
                server_cert_pem=cert_pem,
            )
            dl_res = client.download_release_build(
                build_id,
                url=f"https://127.0.0.1:{rel_port}/{build_id}.tar.gz",
                expected_archive_sha256=archive_sha,
                expected_size_bytes=len(payload),
            )
            assert dl_res.verified is True
            assert (builds_dir / f"{build_id}.tar.gz").is_file()

            smoke = client.verify_cached_build(
                build_id,
                expected_archive_sha256=archive_sha,
                expected_binary_sha256=binary_sha,
            )
            assert smoke.passed is True
            assert smoke.binary_sha256 == binary_sha


def test_find_pinned_release_matching_rules(tmp_path: Path) -> None:
    assert (
        find_pinned_release(_t4_cuda13_runtime(cuda_version="13.0", glibc_version="2.39"))
        == PINNED_BUILD_RELEASES[0]
    )
    assert (
        find_pinned_release(_t4_cuda13_runtime(cuda_version="13.2", glibc_version="2.40"))
        == PINNED_BUILD_RELEASES[0]
    )
    assert (
        find_pinned_release(_t4_cuda13_runtime(cuda_version="12.4", glibc_version="2.39")) is None
    )
    assert (
        find_pinned_release(_t4_cuda13_runtime(cuda_version="14.0", glibc_version="2.39")) is None
    )
    assert (
        find_pinned_release(_t4_cuda13_runtime(cuda_version="13.0", glibc_version="2.35")) is None
    )

    l4_runtime = _l4_cuda13_runtime(cuda_version="13.0", glibc_version="2.39")
    assert find_pinned_release(l4_runtime) == PINNED_BUILD_RELEASES[1]
    assert (
        find_pinned_release(_l4_cuda13_runtime(cuda_version="13.2", glibc_version="2.40"))
        == PINNED_BUILD_RELEASES[1]
    )
    assert (
        find_pinned_release(_l4_cuda13_runtime(cuda_version="12.4", glibc_version="2.39")) is None
    )
    assert (
        find_pinned_release(_l4_cuda13_runtime(cuda_version="14.0", glibc_version="2.39")) is None
    )
    assert (
        find_pinned_release(_l4_cuda13_runtime(cuda_version="13.0", glibc_version="2.35")) is None
    )

    # Wrong GPU architectures and mismatched CC/arch pairs must never match
    assert (
        find_pinned_release(
            _l4_cuda13_runtime(
                gpu_name="NVIDIA A100-SXM4-40GB",
                gpu_compute_capability="8.0",
                cuda_arch="80",
            )
        )
        is None
    )
    assert (
        find_pinned_release(
            _l4_cuda13_runtime(
                gpu_name="NVIDIA H100 80GB HBM3",
                gpu_compute_capability="9.0",
                cuda_arch="90",
            )
        )
        is None
    )
    assert (
        find_pinned_release(_l4_cuda13_runtime(gpu_compute_capability="7.5", cuda_arch="89"))
        is None
    )
    assert (
        find_pinned_release(_l4_cuda13_runtime(gpu_compute_capability="8.9", cuda_arch="75"))
        is None
    )

    # BuildCacheStore.check_compatibility agrees with pinned release selection
    store = BuildCacheStore(tmp_path / "cache")
    t4_meta = PINNED_BUILD_RELEASES[0].to_cache_metadata()
    l4_meta = PINNED_BUILD_RELEASES[1].to_cache_metadata()
    assert find_pinned_release(l4_runtime, cache_store=store) == PINNED_BUILD_RELEASES[1]
    assert store.check_compatibility(l4_meta, l4_runtime).compatible is True
    assert store.check_compatibility(t4_meta, l4_runtime).compatible is False
    assert store.check_compatibility(l4_meta, _t4_cuda13_runtime()).compatible is False
    assert (
        store.check_compatibility(
            l4_meta, _l4_cuda13_runtime(cuda_version="12.4", glibc_version="2.39")
        ).compatible
        is False
    )
    assert (
        store.check_compatibility(
            l4_meta, _l4_cuda13_runtime(cuda_version="13.0", glibc_version="2.35")
        ).compatible
        is False
    )


class _FakeAdapter:
    pass


class _FakeDeployer:
    def deploy_and_verify(self, adapter: Any, session_name: str) -> AgentArtifactManifest:
        _ = (adapter, session_name)
        return AgentArtifactManifest(
            agent_version="0.1.0",
            filename="localcolab-agent-0.1.0.pyz",
            sha256="a" * 64,
            size_bytes=128,
        )


class _FakeReleaseAgentClient:
    def __init__(
        self,
        runtime_info: RuntimeEnvironmentInfo,
        *,
        download_error: Exception | None = None,
        smoke_result: RemoteSmokeTestResult | None = None,
        built_archive: tuple[Path, CacheEntryMetadata] | None = None,
    ) -> None:
        self.runtime_info = runtime_info
        self.download_error = download_error
        self.smoke_result = smoke_result
        self.built_archive = built_archive
        self.release_calls: list[str] = []
        self.verify_calls: list[str] = []
        self.upload_calls: list[str] = []
        self.build_calls = 0

    def health(self) -> dict[str, Any]:
        return {"ok": True}

    def inspect_runtime(self) -> RuntimeEnvironmentInfo:
        return self.runtime_info

    def download_release_build(
        self,
        build_id: str,
        *,
        url: str,
        expected_archive_sha256: str,
        expected_size_bytes: int | None = None,
    ) -> ReleaseDownloadResult:
        self.release_calls.append(build_id)
        if self.download_error is not None:
            raise self.download_error
        return ReleaseDownloadResult(
            build_id=build_id,
            url=url,
            archive_sha256=expected_archive_sha256,
            archive_size_bytes=expected_size_bytes or 100,
            elapsed_seconds=0.5,
            verified=True,
        )

    def verify_cached_build(
        self,
        build_id: str,
        *,
        expected_archive_sha256: str,
        expected_binary_sha256: str,
    ) -> RemoteSmokeTestResult:
        _ = expected_archive_sha256
        self.verify_calls.append(build_id)
        if self.smoke_result is not None:
            return self.smoke_result
        return RemoteSmokeTestResult(
            passed=True,
            binary_sha256=expected_binary_sha256,
            version_output="v1.1.1",
        )

    def upload_build(self, build_id: str, archive_path: Path, *, expected_sha256: str) -> None:
        _ = (archive_path, expected_sha256)
        self.upload_calls.append(build_id)

    def build_llama(self, *, work_dir: str | None = None) -> CacheEntryMetadata:
        _ = work_dir
        self.build_calls += 1
        assert self.built_archive is not None
        return self.built_archive[1]

    def download_build(self, build_id: str, dest_path: Path, *, expected_sha256: str) -> Path:
        _ = (build_id, expected_sha256)
        assert self.built_archive is not None
        dest_path.write_bytes(self.built_archive[0].read_bytes())
        return dest_path

    def upload_to_drive(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unexpected")

    def shutdown(self) -> None:
        pass


def test_orchestrator_uses_github_release_without_ssh_upload_or_build(tmp_path: Path) -> None:
    store = BuildCacheStore(tmp_path / "cache")
    orch = BuildCacheOrchestrator(store)
    client = _FakeReleaseAgentClient(_t4_cuda13_runtime())

    res = orch.prepare_llama_build(
        "lc-rel",
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        deployer=_FakeDeployer(),
        agent_client=client,  # type: ignore[arg-type]
        staging_dir=tmp_path / "staging",
        transfer_mode=BuildTransferMode.AUTO,
    )

    assert res.transfer_path == BuildTransferPath.GITHUB_RELEASE
    assert res.reused_cache is True
    assert res.entry.build_id == PINNED_BUILD_RELEASES[0].build_id
    assert client.release_calls == [PINNED_BUILD_RELEASES[0].build_id]
    assert client.verify_calls == [PINNED_BUILD_RELEASES[0].build_id]
    assert client.upload_calls == []
    assert client.build_calls == 0


def test_orchestrator_never_silently_falls_back_on_release_errors(tmp_path: Path) -> None:
    store = BuildCacheStore(tmp_path / "cache")
    orch = BuildCacheOrchestrator(store)

    # 1. Explicit GITHUB_RELEASE when no release matches -> BuildFailureError
    client_no_match = _FakeReleaseAgentClient(_t4_cuda13_runtime(cuda_version="12.4"))
    with pytest.raises(BuildFailureError, match="No pinned GitHub release"):
        orch.prepare_llama_build(
            "lc-nomatch",
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
            deployer=_FakeDeployer(),
            agent_client=client_no_match,  # type: ignore[arg-type]
            staging_dir=tmp_path / "staging",
            transfer_mode=BuildTransferMode.GITHUB_RELEASE,
        )
    assert client_no_match.upload_calls == []
    assert client_no_match.build_calls == 0

    # 2. Download error in AUTO mode -> propagates without SSH upload or rebuild
    client_dl_fail = _FakeReleaseAgentClient(
        _t4_cuda13_runtime(),
        download_error=BuildFailureError(summary="HTTPS 503", suggested_fix="Retry."),
    )
    with pytest.raises(BuildFailureError, match="HTTPS 503"):
        orch.prepare_llama_build(
            "lc-dl-fail",
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
            deployer=_FakeDeployer(),
            agent_client=client_dl_fail,  # type: ignore[arg-type]
            staging_dir=tmp_path / "staging",
            transfer_mode=BuildTransferMode.AUTO,
        )
    assert client_dl_fail.upload_calls == []
    assert client_dl_fail.build_calls == 0

    # 3. 7-point verification failure in AUTO mode -> CacheCorruptError without fallback
    client_smoke_fail = _FakeReleaseAgentClient(
        _t4_cuda13_runtime(),
        smoke_result=RemoteSmokeTestResult(
            passed=False,
            missing_shared_libs=["libcudart.so.13"],
            error="ldd failed",
        ),
    )
    with pytest.raises(CacheCorruptError, match="libcudart.so.13"):
        orch.prepare_llama_build(
            "lc-smoke-fail",
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
            deployer=_FakeDeployer(),
            agent_client=client_smoke_fail,  # type: ignore[arg-type]
            staging_dir=tmp_path / "staging",
            transfer_mode=BuildTransferMode.AUTO,
        )
    assert client_smoke_fail.upload_calls == []
    assert client_smoke_fail.build_calls == 0


def test_orchestrator_ssh_upload_mode_bypasses_github_release(tmp_path: Path) -> None:
    store = BuildCacheStore(tmp_path / "cache")
    bin_bytes = b"local-cached-bin"
    binary_sha = hashlib.sha256(bin_bytes).hexdigest()
    embedded = CacheEntryMetadata(
        build_id="local-t4-cuda13",
        created_at=datetime.now(UTC),
        archive_filename="build.tar.gz",
        archive_sha256="",
        archive_size_bytes=0,
        binary_sha256=binary_sha,
        profile=BuildProfile(
            build_profile_version=BUILD_PROFILE_VERSION,
            llama_cpp_commit=PINNED_LLAMA_CPP_COMMIT,
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="13.0",
            driver_version="580.82.07",
            glibc_version="2.39",
        ),
        smoke_test_passed=True,
    )
    meta_bytes = embedded.model_dump_json(indent=2).encode("utf-8")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        b_info = tarfile.TarInfo(name="bin/llama-server")
        b_info.size = len(bin_bytes)
        b_info.mode = 0o755
        tar.addfile(b_info, io.BytesIO(bin_bytes))
        m_info = tarfile.TarInfo(name="metadata.json")
        m_info.size = len(meta_bytes)
        m_info.mode = 0o644
        tar.addfile(m_info, io.BytesIO(meta_bytes))
    archive_bytes = buf.getvalue()
    archive_path = tmp_path / "local.tar.gz"
    archive_path.write_bytes(archive_bytes)
    meta = embedded.model_copy(
        update={
            "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "archive_size_bytes": len(archive_bytes),
        }
    )
    store.store_build(archive_path, meta)

    orch = BuildCacheOrchestrator(store)
    client = _FakeReleaseAgentClient(_t4_cuda13_runtime())
    res = orch.prepare_llama_build(
        "lc-ssh-mode",
        adapter=_FakeAdapter(),  # type: ignore[arg-type]
        deployer=_FakeDeployer(),
        agent_client=client,  # type: ignore[arg-type]
        staging_dir=tmp_path / "staging",
        transfer_mode=BuildTransferMode.SSH_UPLOAD,
    )

    assert res.transfer_path == BuildTransferPath.SSH_LOOPBACK_UPLOAD
    assert res.reused_cache is True
    assert client.release_calls == []
    assert client.upload_calls == ["local-t4-cuda13"]
