"""Batch 8 security regression tests for GGUF, HF JSON, and download bounds (LC-M8/M24/M25)."""

from __future__ import annotations

import contextlib
import hashlib
import struct
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from localcolab.agent.download_model import download_model_files
from localcolab.errors import InvalidInputError, LocalColabError, ModelDownloadError
from localcolab.huggingface import HfHttpClient, UrllibHfHttpClient, inspect_hf_model
from localcolab.protocol import DownloadFileSpec, ModelDownloadManifest


def _make_gguf(*, version: int = 3, body_len: int = 0) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", version, 0, 0) + (b"\x00" * body_len)


@contextlib.contextmanager
def _http_bytes_server(
    routes: dict[str, tuple[int, dict[str, str], bytes]],
) -> Iterator[tuple[int, list[str]]]:
    requests: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            requests.append(self.path)
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(404)
                self.end_headers()
                return
            status, headers, body = entry
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            if "Content-Length" not in headers and body:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1]), requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@contextlib.contextmanager
def _streaming_oversized_server(
    *,
    total_chunks: int,
    chunk_size: int = 65536,
    omit_content_length: bool = True,
) -> Iterator[tuple[int, dict[str, int]]]:
    stats = {"chunks_sent": 0, "requests": 0}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            stats["requests"] += 1
            self.send_response(200)
            if not omit_content_length:
                self.send_header("Content-Length", str(total_chunks * chunk_size))
            self.end_headers()
            first = _make_gguf(version=3, body_len=chunk_size - 24)
            rest = b"A" * chunk_size
            for idx in range(total_chunks):
                try:
                    self.wfile.write(first if idx == 0 else rest)
                    self.wfile.flush()
                    stats["chunks_sent"] += 1
                except OSError:
                    break

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1]), stats
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_download_model_rejects_truncated_gguf_and_invalid_version(tmp_path: Path) -> None:
    """LC-M8: require .gguf extension, >=24-byte header, and little-endian version in {1,2,3}."""
    truncated_4 = b"GGUF"
    truncated_23 = b"GGUF" + struct.pack("<I", 3) + b"\x00" * 15
    bad_ver_0 = _make_gguf(version=0, body_len=32)
    bad_ver_max = _make_gguf(version=0xFFFFFFFF, body_len=32)
    valid_v2 = _make_gguf(version=2, body_len=32)

    routes = {
        "/t4.gguf": (200, {}, truncated_4),
        "/t23.gguf": (200, {}, truncated_23),
        "/v0.gguf": (200, {}, bad_ver_0),
        "/vmax.gguf": (200, {}, bad_ver_max),
        "/non_gguf.bin": (200, {}, valid_v2),
        "/ok.gguf": (200, {}, valid_v2),
    }

    with _http_bytes_server(routes) as (port, _):
        # 1. Truncated 4-byte, 23-byte, version=0, and version=0xFFFFFFFF GGUFs fail even when
        #    expected_size_bytes=0 and expected_sha256=None.
        for idx, path in enumerate(("/t4.gguf", "/t23.gguf", "/v0.gguf", "/vmax.gguf")):
            manifest = ModelDownloadManifest(
                download_id=f"dl-bad-{idx}",
                repo_id="org/model",
                revision="main",
                quant_name="Q4_K_M",
                primary_file_relative_path="model.gguf",
                files=[
                    DownloadFileSpec(
                        repo_path="model.gguf",
                        relative_dest="model.gguf",
                        url=f"http://127.0.0.1:{port}{path}",
                        expected_size_bytes=0,
                        expected_sha256=None,
                    )
                ],
                total_size_bytes=0,
            )
            with pytest.raises(ModelDownloadError):
                download_model_files(
                    manifest,
                    tmp_path / "models",
                    disk_path=tmp_path,
                    allow_non_colab_for_tests=True,
                )
            assert not (tmp_path / "models" / f"dl-bad-{idx}").exists()

        # 2. Non-.gguf filename is rejected.
        non_gguf_manifest = ModelDownloadManifest(
            download_id="dl-nongguf",
            repo_id="org/model",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.bin",
            files=[
                DownloadFileSpec(
                    repo_path="model.bin",
                    relative_dest="model.bin",
                    url=f"http://127.0.0.1:{port}/non_gguf.bin",
                    expected_size_bytes=len(valid_v2),
                    expected_sha256=hashlib.sha256(valid_v2).hexdigest(),
                )
            ],
            total_size_bytes=len(valid_v2),
        )
        with pytest.raises(InvalidInputError, match="extension"):
            download_model_files(
                non_gguf_manifest,
                tmp_path / "models",
                disk_path=tmp_path,
                allow_non_colab_for_tests=True,
            )

        # 3. Valid 24+ byte v2 GGUF passes.
        ok_manifest = ModelDownloadManifest(
            download_id="dl-ok",
            repo_id="org/model",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf",
                    relative_dest="model.gguf",
                    url=f"http://127.0.0.1:{port}/ok.gguf",
                    expected_size_bytes=len(valid_v2),
                    expected_sha256=hashlib.sha256(valid_v2).hexdigest(),
                )
            ],
            total_size_bytes=len(valid_v2),
        )
        status = download_model_files(
            ok_manifest,
            tmp_path / "models",
            disk_path=tmp_path,
            allow_non_colab_for_tests=True,
        )
        assert status.completed_files == 1


def test_hf_tree_parser_rejects_infinity_and_oversized_digit_sizes_cleanly() -> None:
    """LC-M24: reject non-finite JSON constants and oversized/unparseable tree size fields."""
    # 1. Raw JSON containing Infinity / NaN is rejected cleanly by UrllibHfHttpClient.
    raw_inf_json = b'[{"type":"file","path":"m-Q4_K_M.gguf","size":Infinity}]'
    with _http_bytes_server(
        {"/tree": (200, {"Content-Type": "application/json"}, raw_inf_json)}
    ) as (
        port,
        _,
    ):
        client = UrllibHfHttpClient(timeout=5.0)
        with pytest.raises(LocalColabError, match="malformed JSON"):
            client.get_json(f"http://127.0.0.1:{port}/tree")

    # 2. Custom client returning float("inf") or 5000-digit size string fails cleanly
    #    with LocalColabError (never OverflowError or silent size_bytes=0).
    class _DictClient(HfHttpClient):
        def __init__(self, tree_payload: Any) -> None:
            self._tree_payload = tree_payload

        def get_json(
            self, url: str, *, token: str | None = None
        ) -> tuple[int, Any, dict[str, str]]:
            _ = token
            if "/tree/" in url:
                return 200, self._tree_payload, {}
            if url.endswith("/api/models/org/m"):
                return 200, {}, {}
            return 404, None, {}

    with pytest.raises(LocalColabError, match="invalid file size"):
        inspect_hf_model(
            "org/m",
            http_client=_DictClient(
                [{"type": "file", "path": "m-Q4_K_M.gguf", "size": float("inf")}]
            ),
        )

    with pytest.raises(LocalColabError, match="invalid file size"):
        inspect_hf_model(
            "org/m",
            http_client=_DictClient(
                [{"type": "file", "path": "m-Q4_K_M.gguf", "size": "9" * 5000}]
            ),
        )

    with pytest.raises(LocalColabError, match="out-of-range file size"):
        inspect_hf_model(
            "org/m",
            http_client=_DictClient([{"type": "file", "path": "m-Q4_K_M.gguf", "size": -5}]),
        )


def test_download_model_rejects_negative_size_and_aborts_oversized_stream(
    tmp_path: Path,
) -> None:
    """LC-M25: reject negative expected_size_bytes and abort mid-stream when stream exceeds size."""
    # 1. Negative expected_size_bytes is rejected before any network request.
    neg_manifest = ModelDownloadManifest(
        download_id="dl-neg",
        repo_id="org/model",
        revision="main",
        quant_name="Q4_K_M",
        primary_file_relative_path="model.gguf",
        files=[
            DownloadFileSpec(
                repo_path="model.gguf",
                relative_dest="model.gguf",
                url="http://127.0.0.1:9/model.gguf",
                expected_size_bytes=-1,
            )
        ],
        total_size_bytes=0,
    )
    with pytest.raises(InvalidInputError, match="negative expected_size_bytes"):
        download_model_files(
            neg_manifest,
            tmp_path / "models",
            disk_path=tmp_path,
            allow_non_colab_for_tests=True,
        )

    # 2. Oversized stream without Content-Length aborts mid-stream and cleans .part.
    with _streaming_oversized_server(total_chunks=32, omit_content_length=True) as (port, stats):
        oversized_manifest = ModelDownloadManifest(
            download_id="dl-oversized",
            repo_id="org/model",
            revision="main",
            quant_name="Q4_K_M",
            primary_file_relative_path="model.gguf",
            files=[
                DownloadFileSpec(
                    repo_path="model.gguf",
                    relative_dest="model.gguf",
                    url=f"http://127.0.0.1:{port}/model.gguf",
                    expected_size_bytes=100,
                )
            ],
            total_size_bytes=100,
        )
        with pytest.raises(ModelDownloadError, match="exceeded expected size"):
            download_model_files(
                oversized_manifest,
                tmp_path / "models",
                disk_path=tmp_path,
                allow_non_colab_for_tests=True,
            )

    assert stats["requests"] == 1
    assert stats["chunks_sent"] < 32
    assert not (tmp_path / "models" / "dl-oversized").exists()
