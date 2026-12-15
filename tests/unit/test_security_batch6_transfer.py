"""Batch 6 security regression tests for LC-M17, LC-M27, LC-M29, LC-M30 (transfer), and LC-M31."""

from __future__ import annotations

import hashlib
import http.client
import os
import socket
import ssl
import stat
import time
from pathlib import Path

import pytest

from localcolab.agent.transfer_server import (
    AgentHttpsServer,
    generate_ephemeral_loopback_cert,
)
from localcolab.errors import InvalidInputError
from localcolab.protocol import (
    ARCHIVE_SHA256_HEADER,
    CONTROL_SECRET_HEADER,
    DEFAULT_MAX_REQUEST_BODY_BYTES,
    generate_control_secret,
)
from localcolab.ssh_forward import AgentHttpsClient


def test_generate_ephemeral_loopback_cert_enforces_0700_and_atomic_0600_key(
    tmp_path: Path,
) -> None:
    # 1. Under permissive umask(0o000), cert_dir=0o700, key.pem=0o600, cert.pem=0o644.
    cert_dir = tmp_path / "certs_umask"
    old_umask = os.umask(0o000)
    try:
        cert_path, key_path, _ = generate_ephemeral_loopback_cert(cert_dir)
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(cert_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(cert_path.stat().st_mode) == 0o644

    # 2. Pre-existing loose key.pem (0o644) is atomically replaced with a new 0o600 inode.
    loose_dir = tmp_path / "certs_loose"
    loose_dir.mkdir(mode=0o755)
    existing_key = loose_dir / "key.pem"
    existing_key.write_text("old-loose-key", encoding="utf-8")
    os.chmod(existing_key, 0o644)
    old_inode = existing_key.stat().st_ino

    _, new_key_path, _ = generate_ephemeral_loopback_cert(loose_dir)
    assert stat.S_IMODE(loose_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(new_key_path.stat().st_mode) == 0o600
    assert new_key_path.stat().st_ino != old_inode

    # 3. Symlinked cert_dir, key.pem, or cert.pem are rejected without touching targets.
    secret_target = tmp_path / "do_not_touch.txt"
    secret_target.write_text("sentinel", encoding="utf-8")
    os.chmod(secret_target, 0o644)

    sym_dir = tmp_path / "certs_symdir"
    sym_dir.symlink_to(tmp_path / "outside_dir")
    with pytest.raises(InvalidInputError, match="symlink"):
        generate_ephemeral_loopback_cert(sym_dir)

    sym_key_dir = tmp_path / "certs_symkey"
    sym_key_dir.mkdir(mode=0o700)
    (sym_key_dir / "key.pem").symlink_to(secret_target)
    with pytest.raises(InvalidInputError, match="symlink"):
        generate_ephemeral_loopback_cert(sym_key_dir)
    assert secret_target.read_text(encoding="utf-8") == "sentinel"
    assert stat.S_IMODE(secret_target.stat().st_mode) == 0o644

    sym_cert_dir = tmp_path / "certs_symcert"
    sym_cert_dir.mkdir(mode=0o700)
    (sym_cert_dir / "cert.pem").symlink_to(secret_target)
    with pytest.raises(InvalidInputError, match="symlink"):
        generate_ephemeral_loopback_cert(sym_cert_dir)
    assert secret_target.read_text(encoding="utf-8") == "sentinel"


def test_agent_https_server_stalled_tls_handshake_does_not_block_valid_clients(
    tmp_path: Path,
) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=tmp_path / "builds",
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
        connection_timeout_seconds=0.3,
    ) as server:
        # Open raw TCP sockets sending 0 bytes (never sending TLS ClientHello).
        stalled_sockets: list[socket.socket] = []
        try:
            for _ in range(3):
                sock = socket.create_connection(("127.0.0.1", server.port), timeout=2.0)
                stalled_sockets.append(sock)

            # Valid authenticated HTTPS client must succeed immediately without deadlocking.
            started = time.monotonic()
            client = AgentHttpsClient(
                port=server.port,
                control_secret=secret,
                server_cert_pem=cert_pem,
                timeout=2.0,
            )
            health = client.health()
            elapsed = time.monotonic() - started
            assert health["status"] == "ok"
            assert elapsed < 1.0

            # Stalled sockets time out and close cleanly after connection_timeout_seconds.
            time.sleep(0.45)
            for sock in stalled_sockets:
                assert sock.recv(1024) == b""
        finally:
            for sock in stalled_sockets:
                sock.close()


def test_transfer_server_rejects_symlinks_on_get_and_put(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    builds_dir = tmp_path / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)
    secret = generate_control_secret()

    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")
    outside_put_target = tmp_path / "outside_put_target.txt"
    outside_put_target.write_text("UNCHANGED", encoding="utf-8")

    # Symlinked archive, symlinked log outside allowlist, and pre-planted .tmp symlink.
    (builds_dir / "sym-arch.tar.gz").symlink_to(outside_secret)
    (builds_dir / "sym-log.build.log").symlink_to(outside_secret)
    (builds_dir / "put-tmp-sym.tar.gz.tmp").symlink_to(outside_put_target)
    (builds_dir / "put-final-sym.tar.gz").symlink_to(outside_put_target)

    # Allowlisted sibling build_work/build.log symlink continues to work.
    build_work = tmp_path / "build_work"
    build_work.mkdir(parents=True, exist_ok=True)
    work_log = build_work / "build.log"
    work_log.write_text("valid build log line\n", encoding="utf-8")
    (builds_dir / "valid-log.build.log").symlink_to(work_log)

    ssl_ctx = ssl.create_default_context(cadata=cert_pem)
    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=builds_dir,
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
    ) as server:
        conn = http.client.HTTPSConnection("127.0.0.1", server.port, context=ssl_ctx, timeout=5.0)
        try:
            # 1. GET archive symlink -> 403
            conn.request("GET", "/v1/builds/sym-arch", headers={CONTROL_SECRET_HEADER: secret})
            r1 = conn.getresponse()
            b1 = r1.read()
            assert r1.status == 403
            assert b"TOP_SECRET_OUTSIDE" not in b1

            # 2. GET log symlink pointing outside allowlisted build_work/build.log -> 403
            conn.request("GET", "/v1/builds/sym-log/log", headers={CONTROL_SECRET_HEADER: secret})
            r2 = conn.getresponse()
            b2 = r2.read()
            assert r2.status == 403
            assert b"TOP_SECRET_OUTSIDE" not in b2

            # 3. Allowlisted build_work/build.log symlink -> 200
            conn.request("GET", "/v1/builds/valid-log/log", headers={CONTROL_SECRET_HEADER: secret})
            r_ok = conn.getresponse()
            assert r_ok.status == 200
            assert r_ok.read() == b"valid build log line\n"

            # 4. PUT when final path is a symlink -> 403, outside target untouched
            payload = b"bad-archive-payload"
            digest = hashlib.sha256(payload).hexdigest()
            conn.request(
                "PUT",
                "/v1/builds/put-final-sym",
                body=payload,
                headers={
                    CONTROL_SECRET_HEADER: secret,
                    ARCHIVE_SHA256_HEADER: digest,
                    "Content-Length": str(len(payload)),
                },
            )
            r3 = conn.getresponse()
            _ = r3.read()
            assert r3.status == 403
            assert outside_put_target.read_text(encoding="utf-8") == "UNCHANGED"

            # 5. PUT when <id>.tar.gz.tmp is pre-planted symlink -> NamedTemporaryFile ignores it
            conn.request(
                "PUT",
                "/v1/builds/put-tmp-sym",
                body=payload,
                headers={
                    CONTROL_SECRET_HEADER: secret,
                    ARCHIVE_SHA256_HEADER: "0" * 64,
                    "Content-Length": str(len(payload)),
                },
            )
            r4 = conn.getresponse()
            _ = r4.read()
            assert r4.status == 422
            assert outside_put_target.read_text(encoding="utf-8") == "UNCHANGED"

            # 6. LC-M30 transfer side: "." and ".." build IDs rejected with 400.
            for bad_id in (".", ".."):
                conn.request(
                    "GET",
                    f"/v1/builds/{bad_id}",
                    headers={CONTROL_SECRET_HEADER: secret},
                )
                rd1 = conn.getresponse()
                _ = rd1.read()
                assert rd1.status == 400

                conn.request(
                    "GET",
                    f"/v1/builds/{bad_id}/log",
                    headers={CONTROL_SECRET_HEADER: secret},
                )
                rd2 = conn.getresponse()
                _ = rd2.read()
                assert rd2.status == 400

                conn.request(
                    "PUT",
                    f"/v1/builds/{bad_id}",
                    body=payload,
                    headers={
                        CONTROL_SECRET_HEADER: secret,
                        ARCHIVE_SHA256_HEADER: digest,
                        "Content-Length": str(len(payload)),
                    },
                )
                rd3 = conn.getresponse()
                _ = rd3.read()
                assert rd3.status == 400
        finally:
            conn.close()


def test_agent_https_rejects_oversized_control_post_with_413(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()
    ssl_ctx = ssl.create_default_context(cadata=cert_pem)

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=tmp_path / "builds",
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
        connection_timeout_seconds=0.3,
        max_upload_bytes=1024,
    ) as server:
        # 1. Oversized POST /v1/control (> DEFAULT_MAX_REQUEST_BODY_BYTES) -> 413 without reading.
        with ssl_ctx.wrap_socket(
            socket.create_connection(("127.0.0.1", server.port), timeout=2.0),
            server_hostname="127.0.0.1",
        ) as tls_sock:
            oversized_len = DEFAULT_MAX_REQUEST_BODY_BYTES + 1
            tls_sock.sendall(
                (
                    "POST /v1/control HTTP/1.1\r\n"
                    "Host: 127.0.0.1\r\n"
                    f"{CONTROL_SECRET_HEADER}: {secret}\r\n"
                    f"Content-Length: {oversized_len}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
            )
            resp = b""
            while chunk := tls_sock.recv(4096):
                resp += chunk
        assert b"413 " in resp
        assert b"request_too_large" in resp

        # 2. Oversized PUT /v1/builds/<id> (> max_upload_bytes) -> 413 without reading.
        with ssl_ctx.wrap_socket(
            socket.create_connection(("127.0.0.1", server.port), timeout=2.0),
            server_hostname="127.0.0.1",
        ) as tls_sock:
            tls_sock.sendall(
                (
                    "PUT /v1/builds/big-build HTTP/1.1\r\n"
                    "Host: 127.0.0.1\r\n"
                    f"{CONTROL_SECRET_HEADER}: {secret}\r\n"
                    f"{ARCHIVE_SHA256_HEADER}: {'a' * 64}\r\n"
                    "Content-Length: 2048\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
            )
            put_resp = b""
            while chunk := tls_sock.recv(4096):
                put_resp += chunk
        assert b"413 " in put_resp
        assert b"request_too_large" in put_resp

        # 3. Stalled partial POST body times out cleanly (408) via connection_timeout_seconds.
        with ssl_ctx.wrap_socket(
            socket.create_connection(("127.0.0.1", server.port), timeout=2.0),
            server_hostname="127.0.0.1",
        ) as tls_sock:
            tls_sock.sendall(
                (
                    "POST /v1/control HTTP/1.1\r\n"
                    "Host: 127.0.0.1\r\n"
                    f"{CONTROL_SECRET_HEADER}: {secret}\r\n"
                    "Content-Length: 100\r\n\r\n"
                    '{"partial":'
                ).encode("ascii")
            )
            timeout_resp = b""
            while chunk := tls_sock.recv(4096):
                timeout_resp += chunk
        assert b"408 " in timeout_resp
        assert b"request_timeout" in timeout_resp


def test_lc_m29_symlinked_builds_dir_rejected_by_agent_https_server(tmp_path: Path) -> None:
    cert_path, key_path, _ = generate_ephemeral_loopback_cert(tmp_path / "certs")
    outside_dir = tmp_path / "outside_builds"
    outside_dir.mkdir()
    sym_builds = tmp_path / "builds_link"
    sym_builds.symlink_to(outside_dir)

    with pytest.raises(InvalidInputError, match="symlink"):
        AgentHttpsServer(
            control_secret=generate_control_secret(),
            builds_dir=sym_builds,
            cert_path=cert_path,
            key_path=key_path,
            host="127.0.0.1",
            port=0,
        )


def test_lc_m31_duplicate_content_length_and_transfer_encoding_rejected(tmp_path: Path) -> None:
    cert_path, key_path, cert_pem = generate_ephemeral_loopback_cert(tmp_path / "certs")
    secret = generate_control_secret()
    ssl_ctx = ssl.create_default_context(cadata=cert_pem)

    with AgentHttpsServer(
        control_secret=secret,
        builds_dir=tmp_path / "builds",
        cert_path=cert_path,
        key_path=key_path,
        host="127.0.0.1",
        port=0,
        connection_timeout_seconds=1.0,
    ) as server:
        for raw_req in (
            (
                "POST /v1/control HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                f"{CONTROL_SECRET_HEADER}: {secret}\r\n"
                "Content-Length: 2\r\n"
                "Content-Length: 999999999\r\n"
                "Connection: close\r\n\r\n{}"
            ),
            (
                "PUT /v1/builds/b1 HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                f"{CONTROL_SECRET_HEADER}: {secret}\r\n"
                f"{ARCHIVE_SHA256_HEADER}: {'a' * 64}\r\n"
                "Content-Length: 2\r\n"
                "Content-Length: 2\r\n"
                "Connection: close\r\n\r\n{}"
            ),
            (
                "POST /v1/control HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                f"{CONTROL_SECRET_HEADER}: {secret}\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Content-Length: 2\r\n"
                "Connection: close\r\n\r\n{}"
            ),
        ):
            with ssl_ctx.wrap_socket(
                socket.create_connection(("127.0.0.1", server.port), timeout=2.0),
                server_hostname="127.0.0.1",
            ) as tls_sock:
                tls_sock.sendall(raw_req.encode("ascii"))
                resp = b""
                while chunk := tls_sock.recv(4096):
                    resp += chunk
            assert b"400 " in resp
