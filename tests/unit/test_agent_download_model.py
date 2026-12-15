"""Unit tests for `localcolab.agent.download_model`."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localcolab.agent.download_model import (
    DownloadJobManager,
    assert_colab_download_environment,
    cleanup_model_dir,
    download_model_files,
    is_colab_runtime,
)
from localcolab.errors import (
    GatedModelAccessError,
    InsufficientResourcesError,
    InvalidInputError,
    ModelDownloadError,
)
from localcolab.protocol import (
    DownloadFileSpec,
    DownloadJobState,
    ModelDownloadManifest,
    ModelDownloadStatus,
)


@dataclass
class _RouteBehavior:
    payload: bytes = b""
    status: int = 200
    advertised_content_length: int | None = None
    truncate_after_bytes: int | None = None
    delay_per_chunk_seconds: float = 0.0
    chunk_size: int = 16384


@dataclass
class _RecordedRequest:
    path: str
    authorization: str | None


@dataclass
class _StubModelServer:
    server: ThreadingHTTPServer
    base_url: str
    routes: dict[str, _RouteBehavior] = field(default_factory=dict)
    requests: list[_RecordedRequest] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


@contextmanager
def _running_model_server(routes: dict[str, _RouteBehavior]) -> Iterator[_StubModelServer]:
    state = _StubModelServer(
        server=None,  # type: ignore[arg-type]
        base_url="",
        routes=routes,
    )

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            with state.lock:
                state.requests.append(
                    _RecordedRequest(
                        path=self.path,
                        authorization=self.headers.get("Authorization"),
                    )
                )
                route = state.routes.get(self.path)

            if route is None:
                body = b"Not Found"
                self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if route.status != 200:
                body = f"Error {route.status}".encode("ascii")
                self.send_response(route.status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            declared_len = (
                route.advertised_content_length
                if route.advertised_content_length is not None
                else len(route.payload)
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(declared_len))
            self.end_headers()

            data = (
                route.payload[: route.truncate_after_bytes]
                if route.truncate_after_bytes is not None
                else route.payload
            )
            offset = 0
            while offset < len(data):
                chunk = data[offset : offset + route.chunk_size]
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError:
                    break
                offset += len(chunk)
                if route.delay_per_chunk_seconds > 0:
                    time.sleep(route.delay_per_chunk_seconds)

            if route.truncate_after_bytes is not None:
                self.close_connection = True

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    state.server = httpd
    host, port = httpd.server_address[:2]
    state.base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5.0)


def _fake_gguf_bytes(size: int, *, magic: bytes = b"GGUF") -> bytes:
    assert size >= len(magic)
    if magic == b"GGUF" and size >= 24:
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
        return header + os.urandom(size - len(header))
    return magic + os.urandom(size - len(magic))


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_non_colab_guard_rejects_outside_colab(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    monkeypatch.setattr("localcolab.agent.download_model.Path.is_dir", lambda self: False)

    assert is_colab_runtime() is False

    with pytest.raises(ModelDownloadError) as exc_info:
        assert_colab_download_environment()
    assert exc_info.value.runtime_may_be_active is False

    manifest = ModelDownloadManifest(
        download_id="dl-guard",
        repo_id="org/model",
        revision="main",
        quant_name="Q4_K_M",
        primary_file_relative_path="model.gguf",
        files=[
            DownloadFileSpec(
                repo_path="model.gguf",
                relative_dest="model.gguf",
                url="http://127.0.0.1:9/model.gguf",
                expected_size_bytes=16,
            )
        ],
        total_size_bytes=16,
    )
    with pytest.raises(ModelDownloadError) as dl_exc:
        download_model_files(manifest, tmp_path / "models")
    assert dl_exc.value.runtime_may_be_active is False

    manager = DownloadJobManager(tmp_path / "models")
    with pytest.raises(ModelDownloadError) as mgr_exc:
        manager.start_download(manifest)
    assert mgr_exc.value.runtime_may_be_active is False

    # Explicit test override and Colab env var both permit execution.
    assert_colab_download_environment(allow_non_colab_for_tests=True)
    monkeypatch.setenv("COLAB_GPU", "Tesla T4")
    assert is_colab_runtime() is True
    assert_colab_download_environment()


def test_single_file_download_with_progress_and_no_auth_header(tmp_path: Path) -> None:
    payload = _fake_gguf_bytes(140_000)
    sha256 = _sha256_hex(payload)
    models_root = tmp_path / "models"

    # Pre-seed stale partial state to verify clean-start (no inter-session cache).
    stale_dir = models_root / "dl-single"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "stale.gguf.part").write_bytes(b"stale")
    (stale_dir / "old-model.gguf").write_bytes(b"GGUFstale")

    with _running_model_server({"/model.gguf": _RouteBehavior(payload=payload)}) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-single",
            repo_id="org/single-gguf",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf",
                    relative_dest="model.gguf",
                    url=f"{srv.base_url}/model.gguf",
                    expected_size_bytes=len(payload),
                    expected_sha256=sha256,
                )
            ],
            total_size_bytes=len(payload),
        )
        events: list[ModelDownloadStatus] = []
        status = download_model_files(
            manifest,
            models_root,
            allow_non_colab_for_tests=True,
            on_progress=events.append,
        )

    assert status.state == DownloadJobState.DONE
    assert status.completed_files == 1
    assert status.total_files == 1
    assert status.downloaded_bytes == len(payload)
    assert status.total_bytes == len(payload)
    assert status.speed_bytes_per_sec > 0.0
    assert status.model_dir == str(stale_dir)
    assert status.primary_model_path == str(stale_dir / "model.gguf")
    assert status.mmproj_path is None
    assert status.verified_files == ["model.gguf"]

    assert (stale_dir / "model.gguf").read_bytes() == payload
    assert not (stale_dir / "model.gguf.part").exists()
    assert not (stale_dir / "stale.gguf.part").exists()
    assert not (stale_dir / "old-model.gguf").exists()

    assert len(srv.requests) == 1
    assert srv.requests[0].authorization is None

    running_events = [e for e in events if e.state == DownloadJobState.RUNNING]
    assert len(running_events) >= 3  # start + multiple 64KiB chunks + file done
    downloaded_seq = [e.downloaded_bytes for e in running_events]
    assert downloaded_seq == sorted(downloaded_seq)
    assert events[-1].state == DownloadJobState.DONE


def test_split_gguf_shards_and_mmproj_download(tmp_path: Path) -> None:
    shard1 = _fake_gguf_bytes(70_000)
    shard2 = _fake_gguf_bytes(50_000)
    mmproj = _fake_gguf_bytes(32_000)
    total_size = len(shard1) + len(shard2) + len(mmproj)
    models_root = tmp_path / "models"

    routes = {
        "/Q4_K_M/model-00001-of-00002.gguf": _RouteBehavior(payload=shard1),
        "/Q4_K_M/model-00002-of-00002.gguf": _RouteBehavior(payload=shard2),
        "/mmproj-f16.gguf": _RouteBehavior(payload=mmproj),
    }

    with _running_model_server(routes) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-split-vlm",
            repo_id="org/vision-gguf",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="Q4_K_M/model-00001-of-00002.gguf",
            mmproj_relative_path="mmproj-f16.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="Q4_K_M/model-00001-of-00002.gguf",
                    relative_dest="Q4_K_M/model-00001-of-00002.gguf",
                    url=f"{srv.base_url}/Q4_K_M/model-00001-of-00002.gguf",
                    expected_size_bytes=len(shard1),
                    expected_sha256=_sha256_hex(shard1),
                ),
                DownloadFileSpec(
                    repo_path="Q4_K_M/model-00002-of-00002.gguf",
                    relative_dest="Q4_K_M/model-00002-of-00002.gguf",
                    url=f"{srv.base_url}/Q4_K_M/model-00002-of-00002.gguf",
                    expected_size_bytes=len(shard2),
                    expected_sha256=_sha256_hex(shard2),
                ),
                DownloadFileSpec(
                    repo_path="mmproj-f16.gguf",
                    relative_dest="mmproj-f16.gguf",
                    url=f"{srv.base_url}/mmproj-f16.gguf",
                    expected_size_bytes=len(mmproj),
                    expected_sha256=_sha256_hex(mmproj),
                ),
            ],
            total_size_bytes=total_size,
        )
        status = download_model_files(
            manifest,
            models_root,
            allow_non_colab_for_tests=True,
        )

    target_dir = models_root / "dl-split-vlm"
    assert status.state == DownloadJobState.DONE
    assert status.completed_files == 3
    assert status.total_files == 3
    assert status.downloaded_bytes == total_size
    assert status.primary_model_path == str(target_dir / "Q4_K_M/model-00001-of-00002.gguf")
    assert status.mmproj_path == str(target_dir / "mmproj-f16.gguf")
    assert status.verified_files == [
        "Q4_K_M/model-00001-of-00002.gguf",
        "Q4_K_M/model-00002-of-00002.gguf",
        "mmproj-f16.gguf",
    ]
    assert (target_dir / "Q4_K_M/model-00001-of-00002.gguf").read_bytes() == shard1
    assert (target_dir / "Q4_K_M/model-00002-of-00002.gguf").read_bytes() == shard2
    assert (target_dir / "mmproj-f16.gguf").read_bytes() == mmproj


def test_sha256_mismatch_cleans_up_all_partial_files(tmp_path: Path) -> None:
    shard1 = _fake_gguf_bytes(1024)
    shard2 = _fake_gguf_bytes(1024)
    models_root = tmp_path / "models"

    routes = {
        "/shard1.gguf": _RouteBehavior(payload=shard1),
        "/shard2.gguf": _RouteBehavior(payload=shard2),
    }

    with _running_model_server(routes) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-bad-sha",
            repo_id="org/bad-sha",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="shard1.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="shard1.gguf",
                    relative_dest="shard1.gguf",
                    url=f"{srv.base_url}/shard1.gguf",
                    expected_size_bytes=len(shard1),
                    expected_sha256=_sha256_hex(shard1),
                ),
                DownloadFileSpec(
                    repo_path="shard2.gguf",
                    relative_dest="shard2.gguf",
                    url=f"{srv.base_url}/shard2.gguf",
                    expected_size_bytes=len(shard2),
                    expected_sha256="0" * 64,
                ),
            ],
            total_size_bytes=len(shard1) + len(shard2),
        )
        with pytest.raises(ModelDownloadError, match="SHA-256"):
            download_model_files(manifest, models_root, allow_non_colab_for_tests=True)

    target_dir = models_root / "dl-bad-sha"
    assert not target_dir.exists()
    assert not (target_dir / "shard1.gguf").exists()
    assert not (target_dir / "shard2.gguf.part").exists()


def test_size_mismatch_cleans_up_partial_files(tmp_path: Path) -> None:
    payload = _fake_gguf_bytes(2048)
    models_root = tmp_path / "models"

    with _running_model_server({"/model.gguf": _RouteBehavior(payload=payload)}) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-bad-size",
            repo_id="org/bad-size",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf",
                    relative_dest="model.gguf",
                    url=f"{srv.base_url}/model.gguf",
                    expected_size_bytes=4096,
                    expected_sha256=_sha256_hex(payload),
                )
            ],
            total_size_bytes=4096,
        )
        with pytest.raises(ModelDownloadError, match="size mismatch"):
            download_model_files(manifest, models_root, allow_non_colab_for_tests=True)

    assert not (models_root / "dl-bad-size").exists()


def test_invalid_gguf_magic_header_cleans_up_partial_files(tmp_path: Path) -> None:
    bad_payload = _fake_gguf_bytes(2048, magic=b"HTML")
    models_root = tmp_path / "models"

    with _running_model_server({"/model.gguf": _RouteBehavior(payload=bad_payload)}) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-bad-magic",
            repo_id="org/bad-magic",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf",
                    relative_dest="model.gguf",
                    url=f"{srv.base_url}/model.gguf",
                    expected_size_bytes=len(bad_payload),
                    expected_sha256=_sha256_hex(bad_payload),
                )
            ],
            total_size_bytes=len(bad_payload),
        )
        with pytest.raises(ModelDownloadError, match="GGUF"):
            download_model_files(manifest, models_root, allow_non_colab_for_tests=True)

    assert not (models_root / "dl-bad-magic").exists()


def test_truncated_stream_cleans_up_partial_files(tmp_path: Path) -> None:
    full_payload = _fake_gguf_bytes(8192)
    models_root = tmp_path / "models"

    route = _RouteBehavior(
        payload=full_payload,
        advertised_content_length=8192,
        truncate_after_bytes=512,
    )
    with _running_model_server({"/model.gguf": route}) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-truncated",
            repo_id="org/truncated",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf",
                    relative_dest="model.gguf",
                    url=f"{srv.base_url}/model.gguf",
                    expected_size_bytes=0,  # Forces detection via Content-Length truncation
                )
            ],
            total_size_bytes=8192,
        )
        with pytest.raises(ModelDownloadError, match="Truncated"):
            download_model_files(manifest, models_root, allow_non_colab_for_tests=True)

    assert not (models_root / "dl-truncated").exists()


@pytest.mark.parametrize("status_code", [401, 403])
def test_gated_http_errors_map_without_leaking_hf_token(tmp_path: Path, status_code: int) -> None:
    secret_token = "hf_super_secret_token_never_leak"
    models_root = tmp_path / "models"

    with _running_model_server({"/gated.gguf": _RouteBehavior(status=status_code)}) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-gated",
            repo_id="org/gated-model",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="gated.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="gated.gguf",
                    relative_dest="gated.gguf",
                    url=f"{srv.base_url}/gated.gguf",
                    expected_size_bytes=1024,
                )
            ],
            total_size_bytes=1024,
            requires_auth=True,
        )
        with pytest.raises(GatedModelAccessError) as exc_info:
            download_model_files(
                manifest,
                models_root,
                hf_token=secret_token,
                allow_non_colab_for_tests=True,
            )

    assert len(srv.requests) == 1
    assert srv.requests[0].authorization == f"Bearer {secret_token}"
    assert secret_token not in srv.requests[0].path

    rendered = exc_info.value.format_user_message()
    assert secret_token not in rendered
    assert secret_token not in exc_info.value.summary
    assert secret_token not in (exc_info.value.cause or "")
    assert not (models_root / "dl-gated").exists()


def test_http_404_raises_model_download_error_and_cleans_dir(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    with _running_model_server({}) as srv:
        manifest = ModelDownloadManifest(
            download_id="dl-404",
            repo_id="org/missing",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="missing.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="missing.gguf",
                    relative_dest="missing.gguf",
                    url=f"{srv.base_url}/missing.gguf",
                    expected_size_bytes=1024,
                )
            ],
            total_size_bytes=1024,
        )
        with pytest.raises(ModelDownloadError, match="404"):
            download_model_files(manifest, models_root, allow_non_colab_for_tests=True)

    assert not (models_root / "dl-404").exists()


@pytest.mark.parametrize(
    "bad_dest",
    [
        "../escape.gguf",
        "sub/../../escape.gguf",
        "/abs/model.gguf",
        r"sub\model.gguf",
        "",
        ".",
        "sub//model.gguf",
    ],
)
def test_path_traversal_and_unsafe_dest_rejected(tmp_path: Path, bad_dest: str) -> None:
    models_root = tmp_path / "models"
    manifest = ModelDownloadManifest(
        download_id="dl-trav",
        repo_id="org/trav",
        revision="main",
        quant_name="Q4_K_M",
        primary_file_relative_path=bad_dest,
        files=[
            DownloadFileSpec(
                repo_path="model.gguf",
                relative_dest=bad_dest,
                url="http://127.0.0.1:9/model.gguf",
                expected_size_bytes=64,
            )
        ],
        total_size_bytes=64,
    )
    with pytest.raises(InvalidInputError):
        download_model_files(manifest, models_root, allow_non_colab_for_tests=True)

    assert not (models_root / "dl-trav").exists()


def test_invalid_download_id_and_url_scheme_rejected(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    bad_id_manifest = ModelDownloadManifest(
        download_id="../escape",
        repo_id="org/model",
        revision="main",
        quant_name="Q4_K_M",
        primary_file_relative_path="model.gguf",
        files=[
            DownloadFileSpec(
                repo_path="model.gguf",
                relative_dest="model.gguf",
                url="http://127.0.0.1:9/model.gguf",
                expected_size_bytes=64,
            )
        ],
        total_size_bytes=64,
    )
    with pytest.raises(InvalidInputError):
        download_model_files(bad_id_manifest, models_root, allow_non_colab_for_tests=True)

    bad_scheme_manifest = ModelDownloadManifest(
        download_id="dl-scheme",
        repo_id="org/model",
        revision="main",
        quant_name="Q4_K_M",
        primary_file_relative_path="model.gguf",
        files=[
            DownloadFileSpec(
                repo_path="model.gguf",
                relative_dest="model.gguf",
                url="file:///etc/hosts",
                expected_size_bytes=64,
            )
        ],
        total_size_bytes=64,
    )
    with pytest.raises(InvalidInputError):
        download_model_files(bad_scheme_manifest, models_root, allow_non_colab_for_tests=True)


def test_insufficient_disk_space_raises_before_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_root = tmp_path / "models"

    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: shutil._ntuple_diskusage(
            total=1024 * 1024 * 1024,
            used=900 * 1024 * 1024,
            free=100 * 1024 * 1024,
        ),
    )

    manifest = ModelDownloadManifest(
        download_id="dl-disk",
        repo_id="org/big-model",
        revision="main",
        quant_name="Q4_K_M",
        primary_file_relative_path="model.gguf",
        files=[
            DownloadFileSpec(
                repo_path="model.gguf",
                relative_dest="model.gguf",
                url="http://127.0.0.1:9/model.gguf",
                expected_size_bytes=1024,
            )
        ],
        total_size_bytes=1024,
    )

    with pytest.raises(InsufficientResourcesError):
        download_model_files(
            manifest,
            models_root,
            allow_non_colab_for_tests=True,
            disk_path=tmp_path,
        )
    assert not (models_root / "dl-disk").exists()


def test_cleanup_model_dir_removes_dirs_files_and_symlinks(tmp_path: Path) -> None:
    model_dir = tmp_path / "model-a"
    (model_dir / "nested").mkdir(parents=True)
    (model_dir / "nested" / "file.gguf").write_bytes(b"GGUF")
    cleanup_model_dir(model_dir)
    assert not model_dir.exists()

    # Symlink removal without touching symlink target
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "keep.txt").write_text("keep", encoding="utf-8")
    symlink_dir = tmp_path / "link-model"
    symlink_dir.symlink_to(real_dir)
    cleanup_model_dir(symlink_dir)
    assert not symlink_dir.exists()
    assert (real_dir / "keep.txt").is_file()

    # Non-existent path is a safe no-op
    cleanup_model_dir(tmp_path / "missing")


def test_download_job_manager_async_success_status_and_cleanup(tmp_path: Path) -> None:
    payload = _fake_gguf_bytes(90_000)
    secret_token = "hf_async_secret_token"
    models_root = tmp_path / "models"

    route = _RouteBehavior(payload=payload, chunk_size=15_000, delay_per_chunk_seconds=0.01)
    with _running_model_server({"/model.gguf": route}) as srv:
        manifest = ModelDownloadManifest(
            download_id="job-1",
            repo_id="org/async-model",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf",
                    relative_dest="model.gguf",
                    url=f"{srv.base_url}/model.gguf",
                    expected_size_bytes=len(payload),
                    expected_sha256=_sha256_hex(payload),
                )
            ],
            total_size_bytes=len(payload),
            requires_auth=True,
        )

        manager = DownloadJobManager(models_root)
        initial = manager.start_download(
            manifest,
            hf_token=secret_token,
            allow_non_colab_for_tests=True,
        )
        assert initial.download_id == "job-1"
        assert initial.state == DownloadJobState.RUNNING

        # Duplicate start while running returns current snapshot rather than spawning duplicate
        duplicate = manager.start_download(
            manifest,
            hf_token=secret_token,
            allow_non_colab_for_tests=True,
        )
        assert duplicate.download_id == "job-1"

        # Verify secret token is never stored on job state
        internal_job = manager._jobs["job-1"]
        assert not hasattr(internal_job, "hf_token")
        assert secret_token not in repr(internal_job)

        deadline = time.monotonic() + 5.0
        final_status = manager.get_status("job-1")
        while final_status.state == DownloadJobState.RUNNING and time.monotonic() < deadline:
            time.sleep(0.02)
            final_status = manager.get_status("job-1")

        assert final_status.state == DownloadJobState.DONE
        assert final_status.primary_model_path == str(models_root / "job-1" / "model.gguf")
        assert (models_root / "job-1" / "model.gguf").read_bytes() == payload
        assert srv.requests[0].authorization == f"Bearer {secret_token}"
        assert secret_token not in final_status.model_dump_json()

        with pytest.raises(InvalidInputError):
            manager.get_status("unknown-job")

        manager.cleanup_all()
        assert not (models_root / "job-1").exists()
        with pytest.raises(InvalidInputError):
            manager.get_status("job-1")


def test_download_job_manager_failure_and_cancellation_cleanup(tmp_path: Path) -> None:
    models_root = tmp_path / "models"

    # 1. Gated 403 transitions async job to FAILED without exposing token.
    secret_token = "hf_fail_secret_token"
    with _running_model_server({"/gated.gguf": _RouteBehavior(status=403)}) as srv:
        manifest = ModelDownloadManifest(
            download_id="job-fail",
            repo_id="org/gated",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="gated.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="gated.gguf",
                    relative_dest="gated.gguf",
                    url=f"{srv.base_url}/gated.gguf",
                    expected_size_bytes=512,
                )
            ],
            total_size_bytes=512,
            requires_auth=True,
        )
        manager = DownloadJobManager(models_root)
        manager.start_download(
            manifest,
            hf_token=secret_token,
            allow_non_colab_for_tests=True,
        )
        deadline = time.monotonic() + 5.0
        status = manager.get_status("job-fail")
        while status.state == DownloadJobState.RUNNING and time.monotonic() < deadline:
            time.sleep(0.02)
            status = manager.get_status("job-fail")

        assert status.state == DownloadJobState.FAILED
        assert status.error_message is not None
        assert secret_token not in status.error_message
        assert not (models_root / "job-fail").exists()
        manager.cleanup_all()

    # 2. cleanup_all cancels an active slow download and cleans up partial files.
    slow_payload = _fake_gguf_bytes(100_000)
    slow_route = _RouteBehavior(
        payload=slow_payload,
        chunk_size=4096,
        delay_per_chunk_seconds=0.05,
    )
    with _running_model_server({"/slow.gguf": slow_route}) as srv:
        slow_manifest = ModelDownloadManifest(
            download_id="job-cancel",
            repo_id="org/slow",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="slow.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="slow.gguf",
                    relative_dest="slow.gguf",
                    url=f"{srv.base_url}/slow.gguf",
                    expected_size_bytes=len(slow_payload),
                )
            ],
            total_size_bytes=len(slow_payload),
        )
        manager = DownloadJobManager(models_root)
        manager.start_download(slow_manifest, allow_non_colab_for_tests=True)
        time.sleep(0.08)
        manager.cleanup_all()
        assert not (models_root / "job-cancel").exists()
