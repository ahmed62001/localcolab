"""Unit tests for `localcolab.agent.drive`."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from localcolab.agent.build_llama import compute_file_sha256
from localcolab.agent.drive import copy_build_to_drive
from localcolab.errors import DriveUploadError
from localcolab.protocol import BuildProfile, CacheEntryMetadata


def _make_metadata(
    archive_path: Path,
    *,
    build_id: str = "llama-v1.1.1-sm75-cuda12.4-1579b025",
    archive_sha256: str | None = None,
    archive_filename: str = "build.tar.gz",
) -> CacheEntryMetadata:
    sha = archive_sha256 if archive_sha256 is not None else compute_file_sha256(archive_path)
    return CacheEntryMetadata(
        build_id=build_id,
        created_at=datetime.now(UTC),
        archive_filename=archive_filename,
        archive_sha256=sha,
        archive_size_bytes=archive_path.stat().st_size,
        binary_sha256="a" * 64,
        profile=BuildProfile(
            gpu_name="Tesla T4",
            gpu_compute_capability="7.5",
            cuda_arch="75",
            cuda_version="12.4",
            driver_version="550.54.15",
        ),
        smoke_test_passed=True,
    )


def test_copy_build_to_drive_happy_path(tmp_path: Path) -> None:
    archive = tmp_path / "build.tar.gz"
    archive.write_bytes(b"fake-archive-content-12345")
    metadata = _make_metadata(archive)

    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)

    result = copy_build_to_drive(archive, metadata, drive_mount_dir=drive_mount)

    expected_dir = drive_mount / "MyDrive" / "LocalColab" / "builds" / metadata.build_id
    expected_archive = expected_dir / "build.tar.gz"
    expected_meta = expected_dir / "metadata.json"

    assert result.uploaded is True
    assert result.verified is True
    assert result.skipped is False
    assert result.build_id == metadata.build_id
    assert result.remote_path == str(expected_archive)
    assert result.sha256 == metadata.archive_sha256
    assert expected_archive.is_file()
    assert expected_meta.is_file()
    assert compute_file_sha256(expected_archive) == metadata.archive_sha256


def test_copy_build_to_drive_fails_when_drive_not_mounted(tmp_path: Path) -> None:
    archive = tmp_path / "build.tar.gz"
    archive.write_bytes(b"archive-data")
    metadata = _make_metadata(archive)

    with pytest.raises(DriveUploadError) as exc_info:
        copy_build_to_drive(archive, metadata, drive_mount_dir=tmp_path / "unmounted")
    assert "not mounted" in exc_info.value.summary.lower()


def test_copy_build_to_drive_deletes_file_on_sha256_mismatch(tmp_path: Path) -> None:
    archive = tmp_path / "build.tar.gz"
    archive.write_bytes(b"actual-archive-bytes")
    metadata = _make_metadata(archive, archive_sha256="0" * 64)

    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)

    with pytest.raises(DriveUploadError) as exc_info:
        copy_build_to_drive(archive, metadata, drive_mount_dir=drive_mount)

    assert "SHA-256" in exc_info.value.summary
    dest_archive = (
        drive_mount / "MyDrive" / "LocalColab" / "builds" / metadata.build_id / "build.tar.gz"
    )
    assert not dest_archive.exists()


def test_copy_build_to_drive_rejects_unsafe_build_id(tmp_path: Path) -> None:
    archive = tmp_path / "build.tar.gz"
    archive.write_bytes(b"archive-data")
    metadata = _make_metadata(archive, build_id="../escape")

    drive_mount = tmp_path / "drive"
    (drive_mount / "MyDrive").mkdir(parents=True)

    with pytest.raises(DriveUploadError):
        copy_build_to_drive(archive, metadata, drive_mount_dir=drive_mount)
