"""Batch 6 security regression tests for Agent build_id path confinement (LC-M30)."""

from __future__ import annotations

import io
import tarfile
import threading
from pathlib import Path

import pytest

from localcolab.agent.main import (
    _resolve_verified_llama_binary,
    _resolve_verify_dir,
    _validate_build_id,
    build_control_handler,
)
from localcolab.errors import ErrorCategory, InvalidInputError
from localcolab.protocol import ControlAction, ControlRequest


def _make_dummy_archive(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, mode="w:gz") as tf:
        data = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo(name="bin/llama-server")
        info.size = len(data)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(data))


def test_agent_rejects_dot_and_dotdot_build_ids(tmp_path: Path) -> None:
    """LC-M30: Agent must reject '.' and '..' build_ids before accessing verify/ or builds/."""
    work_dir = tmp_path / "work"
    builds_dir = work_dir / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)

    # Plant archives named '..tar.gz' and '...tar.gz' to simulate PUT /v1/builds/. or ..
    _make_dummy_archive(builds_dir / "..tar.gz")
    _make_dummy_archive(builds_dir / "...tar.gz")

    for bad_id in (".", ".."):
        with pytest.raises(InvalidInputError):
            _validate_build_id(bad_id)
        with pytest.raises(InvalidInputError):
            _resolve_verify_dir(work_dir, bad_id)
        with pytest.raises(InvalidInputError):
            _resolve_verified_llama_binary(bad_id, work_dir=work_dir, builds_dir=builds_dir)

    handler = build_control_handler(
        work_dir=work_dir,
        builds_dir=builds_dir,
        shutdown_event=threading.Event(),
    )

    actions_and_payloads: list[tuple[ControlAction, dict[str, object]]] = [
        (
            ControlAction.VERIFY_CACHED_BUILD,
            {
                "expected_archive_sha256": "a" * 64,
                "expected_binary_sha256": "b" * 64,
            },
        ),
        (ControlAction.START_SERVER, {}),
        (ControlAction.BUILD_STATUS, {}),
        (ControlAction.BUILD_LOG, {}),
        (ControlAction.UPLOAD_DRIVE, {"drive_mount_dir": str(tmp_path / "drive")}),
        (
            ControlAction.DOWNLOAD_RELEASE_BUILD,
            {
                "url": "https://github.com/example/repo/releases/download/v1/build.tar.gz",
                "expected_archive_sha256": "a" * 64,
            },
        ),
    ]

    for bad_id in (".", ".."):
        for action, extra_payload in actions_and_payloads:
            payload = {"build_id": bad_id, **extra_payload}
            resp = handler(
                ControlRequest(
                    request_id=f"req-{action.value}-{bad_id}",
                    action=action,
                    payload=payload,
                )
            )
            assert resp.ok is False
            assert resp.error_category == ErrorCategory.INVALID_INPUT.value

    # Verify nothing was extracted into work_dir or work_dir/verify.
    assert not (work_dir / "bin").exists()
    assert not (work_dir / "verify").exists()
