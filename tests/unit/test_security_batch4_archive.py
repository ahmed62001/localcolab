"""Batch 4 security regression tests for archive bomb & release stream bounds (LC-M6, LC-M7)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import ssl
import tarfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localcolab.agent import build_llama as build_llama_mod
from localcolab.agent.build_llama import download_pinned_release_archive, safe_extract_tar
from localcolab.agent.transfer_server import generate_ephemeral_loopback_cert
from localcolab.errors import CacheCorruptError


def _make_tar_gz(path: Path, entries: list[tuple[str, bytes]]) -> Path:
    with tarfile.open(path, mode="w:gz") as tf:
        for name, data in entries:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))
    return path


@contextlib.contextmanager
def _streaming_https_server(
    tmp_path: Path,
    *,
    send_content_length: bool,
    total_chunks: int,
    chunk_size: int = 65536,
) -> Iterator[tuple[int, ssl.SSLContext, dict[str, int]]]:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "rel_certs")
    stats = {"chunks_sent": 0, "requests": 0}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:  # noqa: N802
            stats["requests"] += 1
            self.send_response(200)
            if send_content_length:
                self.send_header("Content-Length", str(total_chunks * chunk_size))
            self.end_headers()
            chunk = b"A" * chunk_size
            for _ in range(total_chunks):
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    stats["chunks_sent"] += 1
                except OSError:
                    break

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    server.socket = server_ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client_ctx = ssl.create_default_context(cadata=cert_pem)
    try:
        yield int(server.server_address[1]), client_ctx, stats
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_safe_extract_tar_rejects_decompression_bomb_over_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LC-M6: safe_extract_tar must enforce max member count and cumulative byte caps."""
    # 1. Cumulative uncompressed byte cap (highly compressible zero-filled bomb).
    bomb_archive = _make_tar_gz(
        tmp_path / "bomb.tar.gz",
        [("bin/llama-server", b"\x00" * (4 * 1024 * 1024))],
    )
    monkeypatch.setattr(build_llama_mod, "_MAX_ARCHIVE_UNCOMPRESSED_BYTES", 512 * 1024)
    dest_bomb = tmp_path / "extract_bomb"
    with pytest.raises(CacheCorruptError, match="uncompressed size limit"):
        safe_extract_tar(bomb_archive, dest_bomb)
    assert not (dest_bomb / "bin" / "llama-server").exists()

    # 2. Maximum member count cap.
    many_members = _make_tar_gz(
        tmp_path / "many.tar.gz",
        [(f"lib/f{i}.so", b"x") for i in range(12)],
    )
    monkeypatch.setattr(build_llama_mod, "_MAX_ARCHIVE_MEMBERS", 10)
    dest_many = tmp_path / "extract_many"
    with pytest.raises(CacheCorruptError, match="maximum member count"):
        safe_extract_tar(many_members, dest_many)
    assert not dest_many.exists()


def test_release_download_aborts_mid_stream_when_exceeding_expected_size(
    tmp_path: Path,
) -> None:
    """LC-M7: release download must abort mid-stream when bytes exceed expected_size_bytes."""
    expected_sha = hashlib.sha256(b"A" * 100).hexdigest()

    # Case 1: Streaming response without Content-Length (32 * 64 KiB = 2 MiB > 100 bytes).
    dest_stream = tmp_path / "out" / "release-stream.tar.gz"
    with _streaming_https_server(
        tmp_path / "srv1",
        send_content_length=False,
        total_chunks=32,
    ) as (port, client_ctx, stats):
        with pytest.raises(CacheCorruptError, match="exceeded expected size"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{port}/release.tar.gz",
                dest_stream,
                build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
                expected_archive_sha256=expected_sha,
                expected_size_bytes=100,
                ssl_context=client_ctx,
                allow_non_colab_for_tests=True,
            )

    assert stats["requests"] == 1
    assert stats["chunks_sent"] < 32
    assert not dest_stream.exists()
    assert not (dest_stream.parent / f".{dest_stream.name}.tmp").exists()

    # Case 2: Response with oversized Content-Length aborts immediately before streaming.
    dest_hdr = tmp_path / "out" / "release-hdr.tar.gz"
    with _streaming_https_server(
        tmp_path / "srv2",
        send_content_length=True,
        total_chunks=32,
    ) as (port2, client_ctx2, stats2):
        with pytest.raises(CacheCorruptError, match="Content-Length"):
            download_pinned_release_archive(
                f"https://127.0.0.1:{port2}/release.tar.gz",
                dest_hdr,
                build_id="llama-v1.1.1-sm75-cuda13.0-1579b025",
                expected_archive_sha256=expected_sha,
                expected_size_bytes=100,
                ssl_context=client_ctx2,
                allow_non_colab_for_tests=True,
            )

    assert stats2["requests"] == 1
    assert not dest_hdr.exists()
    assert not (dest_hdr.parent / f".{dest_hdr.name}.tmp").exists()
