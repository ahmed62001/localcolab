"""Optional Google Drive copy and post-transfer verification helper for Colab."""

from __future__ import annotations

import hmac
import re
import shutil
from pathlib import Path

from localcolab.agent.build_llama import compute_file_sha256
from localcolab.errors import DriveUploadError
from localcolab.protocol import CacheEntryMetadata, DriveTransferResult

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def copy_build_to_drive(
    archive_path: Path,
    metadata: CacheEntryMetadata,
    drive_mount_dir: Path = Path("/content/drive"),
) -> DriveTransferResult:
    """Copy a verified build archive and metadata to mounted Google Drive and re-verify SHA-256."""
    if not archive_path.is_file():
        raise DriveUploadError(
            summary=f"Build archive not found for Drive upload: {archive_path}.",
            cause=f"Missing local archive file at {archive_path}",
            runtime_may_be_active=True,
        )

    my_drive_dir = drive_mount_dir / "MyDrive"
    if not drive_mount_dir.is_dir() or not my_drive_dir.is_dir():
        raise DriveUploadError(
            summary="Google Drive is not mounted inside the Colab runtime.",
            cause=f"Expected mounted Google Drive directory at {my_drive_dir}.",
            suggested_fix=(
                "Mount Google Drive with official `colab drivemount`, or skip Drive upload "
                "(`--skip`); LocalColab works normally using the local cache alone."
            ),
            runtime_may_be_active=True,
        )

    if not _SAFE_ID_RE.fullmatch(metadata.build_id):
        raise DriveUploadError(
            summary=f"Invalid build identifier for Drive upload: {metadata.build_id!r}.",
            cause="build_id contains forbidden path characters.",
            runtime_may_be_active=True,
        )

    raw_filename = metadata.archive_filename
    archive_filename = Path(raw_filename).name
    if (
        not raw_filename
        or archive_filename in {"", ".", ".."}
        or "/" in raw_filename
        or "\\" in raw_filename
        or archive_filename != raw_filename
    ):
        raise DriveUploadError(
            summary=f"Invalid archive filename for Drive upload: {metadata.archive_filename!r}.",
            cause="archive_filename must be a plain filename without path separators.",
            runtime_may_be_active=True,
        )

    dest_dir = my_drive_dir / "LocalColab" / "builds" / metadata.build_id
    dest_archive = dest_dir / archive_filename
    dest_metadata = dest_dir / "metadata.json"

    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive_path, dest_archive)
    except OSError as exc:
        raise DriveUploadError(
            summary="Failed to copy build archive to Google Drive.",
            cause=str(exc),
            runtime_may_be_active=True,
        ) from exc

    try:
        observed_sha256 = compute_file_sha256(dest_archive)
    except OSError as exc:
        dest_archive.unlink(missing_ok=True)
        raise DriveUploadError(
            summary="Failed to verify build archive after copying to Google Drive.",
            cause=str(exc),
            recovery_attempted=f"Removed unverified Drive file {dest_archive}.",
            runtime_may_be_active=True,
        ) from exc

    if not hmac.compare_digest(observed_sha256.lower(), metadata.archive_sha256.lower()):
        dest_archive.unlink(missing_ok=True)
        raise DriveUploadError(
            summary="Post-transfer SHA-256 verification failed for Google Drive upload.",
            cause=(
                f"Expected {metadata.archive_sha256}, observed {observed_sha256} at {dest_archive}."
            ),
            recovery_attempted=f"Deleted mismatched file at {dest_archive}.",
            runtime_may_be_active=True,
        )

    try:
        dest_metadata.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    except OSError as exc:
        raise DriveUploadError(
            summary="Failed to write build metadata.json to Google Drive.",
            cause=str(exc),
            runtime_may_be_active=True,
        ) from exc

    return DriveTransferResult(
        build_id=metadata.build_id,
        skipped=False,
        uploaded=True,
        remote_path=str(dest_archive),
        sha256=observed_sha256,
        verified=True,
        message=f"Uploaded and verified {metadata.build_id} on Google Drive at {dest_archive}.",
    )
