"""Unit tests for local `llama.cpp` build cache storage and verification."""

from __future__ import annotations

import hashlib
import io
import stat
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from localcolab.cache import (
    BuildCacheStore,
    compute_file_sha256,
    inspect_archive_safety_and_binary_hash,
    validate_build_id,
)
from localcolab.errors import CacheCorruptError, InvalidInputError
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_LLAMA_CPP_COMMIT,
    BuildProfile,
    CacheEntryMetadata,
    RuntimeEnvironmentInfo,
)


def _create_tar_gz(
    path: Path,
    files: dict[str, bytes],
    *,
    extra_members: list[tarfile.TarInfo] | None = None,
) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755 if name.endswith("llama-server") else 0o644
            tar.addfile(info, io.BytesIO(data))
        for member in extra_members or []:
            tar.addfile(member)
    return path


def _make_runtime(**overrides: object) -> RuntimeEnvironmentInfo:
    defaults: dict[str, object] = {
        "gpu_name": "Tesla T4",
        "gpu_compute_capability": "7.5",
        "cuda_arch": "75",
        "vram_total_mib": 15360,
        "vram_free_mib": 15000,
        "driver_version": "550.54.15",
        "cuda_version": "12.4",
        "glibc_version": "2.35",
    }
    defaults.update(overrides)
    return RuntimeEnvironmentInfo.model_validate(defaults)


def _make_profile(**overrides: object) -> BuildProfile:
    defaults: dict[str, object] = {
        "build_profile_version": BUILD_PROFILE_VERSION,
        "llama_cpp_commit": PINNED_LLAMA_CPP_COMMIT,
        "gpu_name": "Tesla T4",
        "gpu_compute_capability": "7.5",
        "cuda_arch": "75",
        "cuda_version": "12.2",
        "driver_version": "550.54.15",
        "glibc_version": "2.35",
    }
    defaults.update(overrides)
    return BuildProfile.model_validate(defaults)


def _make_valid_build(
    tmp_path: Path,
    *,
    build_id: str = "t4-cuda12-001",
    binary_bytes: bytes = b"ELF-fake-llama-server-binary",
    created_at: datetime | None = None,
    smoke_test_passed: bool = True,
    profile_overrides: dict[str, object] | None = None,
    member_prefix: str = "",
) -> tuple[Path, CacheEntryMetadata]:
    archive_path = tmp_path / f"{build_id}.tar.gz"
    binary_sha = hashlib.sha256(binary_bytes).hexdigest()
    profile = _make_profile(**(profile_overrides or {}))
    ts = created_at or datetime.now(UTC)
    embedded = CacheEntryMetadata(
        build_id=build_id,
        created_at=ts,
        archive_filename="build.tar.gz",
        archive_sha256="",
        archive_size_bytes=0,
        binary_sha256=binary_sha,
        profile=profile,
        smoke_test_passed=smoke_test_passed,
    )
    _create_tar_gz(
        archive_path,
        {
            f"{member_prefix}bin/llama-server": binary_bytes,
            f"{member_prefix}lib/libllama.so": b"fake-so-bytes",
            f"{member_prefix}metadata.json": embedded.model_dump_json(indent=2).encode("utf-8"),
        },
    )
    archive_sha = compute_file_sha256(archive_path)
    metadata = embedded.model_copy(
        update={
            "archive_sha256": archive_sha,
            "archive_size_bytes": archive_path.stat().st_size,
        }
    )
    return archive_path, metadata


class TestBuildIdValidation:
    @pytest.mark.parametrize("good_id", ["abc123", "t4_sm75-cuda12.2", "v1.0.0"])
    def test_valid_build_ids(self, good_id: str) -> None:
        assert validate_build_id(good_id) == good_id

    @pytest.mark.parametrize(
        "bad_id",
        ["", ".", "..", "../etc", "a/b", "a\\b", "bad id", "build;rm", "foo\nbar"],
    )
    def test_invalid_build_ids_rejected(self, bad_id: str) -> None:
        with pytest.raises(InvalidInputError):
            validate_build_id(bad_id)


class TestHashingAndArchiveInspection:
    def test_compute_file_sha256_streaming(self, tmp_path: Path) -> None:
        payload = b"x" * (65536 * 2 + 123)
        target = tmp_path / "large.bin"
        target.write_bytes(payload)
        assert compute_file_sha256(target) == hashlib.sha256(payload).hexdigest()

    def test_inspect_valid_archive_and_dot_slash_prefix(self, tmp_path: Path) -> None:
        binary = b"llama-server-bin"
        archive = _create_tar_gz(
            tmp_path / "ok.tar.gz",
            {"./bin/llama-server": binary, "./README.txt": b"hi"},
        )
        is_safe, binary_sha, issues = inspect_archive_safety_and_binary_hash(archive)
        assert is_safe is True
        assert issues == []
        assert binary_sha == hashlib.sha256(binary).hexdigest()

    def test_inspect_rejects_absolute_path(self, tmp_path: Path) -> None:
        archive = _create_tar_gz(
            tmp_path / "abs.tar.gz",
            {"/etc/passwd": b"root:x:0:0", "bin/llama-server": b"bin"},
        )
        is_safe, _, issues = inspect_archive_safety_and_binary_hash(archive)
        assert is_safe is False
        assert any("absolute path" in issue for issue in issues)

    def test_inspect_rejects_path_traversal(self, tmp_path: Path) -> None:
        archive = _create_tar_gz(
            tmp_path / "trav.tar.gz",
            {"../escape.txt": b"bad", "bin/llama-server": b"bin"},
        )
        is_safe, _, issues = inspect_archive_safety_and_binary_hash(archive)
        assert is_safe is False
        assert any("traversal" in issue for issue in issues)

    def test_inspect_rejects_symlink(self, tmp_path: Path) -> None:
        sym = tarfile.TarInfo(name="bin/link")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/shadow"
        archive = _create_tar_gz(
            tmp_path / "sym.tar.gz",
            {"bin/llama-server": b"bin"},
            extra_members=[sym],
        )
        is_safe, _, issues = inspect_archive_safety_and_binary_hash(archive)
        assert is_safe is False
        assert any("symlink" in issue for issue in issues)

    def test_inspect_rejects_hardlink(self, tmp_path: Path) -> None:
        lnk = tarfile.TarInfo(name="bin/hard")
        lnk.type = tarfile.LNKTYPE
        lnk.linkname = "bin/llama-server"
        archive = _create_tar_gz(
            tmp_path / "lnk.tar.gz",
            {"bin/llama-server": b"bin"},
            extra_members=[lnk],
        )
        is_safe, _, issues = inspect_archive_safety_and_binary_hash(archive)
        assert is_safe is False
        assert any("hardlink" in issue for issue in issues)

    def test_inspect_rejects_fifo_and_device(self, tmp_path: Path) -> None:
        fifo = tarfile.TarInfo(name="bin/pipe")
        fifo.type = tarfile.FIFOTYPE
        dev = tarfile.TarInfo(name="bin/chrdev")
        dev.type = tarfile.CHRTYPE
        archive = _create_tar_gz(
            tmp_path / "special.tar.gz",
            {"bin/llama-server": b"bin"},
            extra_members=[fifo, dev],
        )
        is_safe, _, issues = inspect_archive_safety_and_binary_hash(archive)
        assert is_safe is False
        assert any("FIFO" in issue for issue in issues)
        assert any("device" in issue for issue in issues)

    def test_inspect_rejects_missing_binary(self, tmp_path: Path) -> None:
        archive = _create_tar_gz(tmp_path / "nobin.tar.gz", {"README.txt": b"only readme"})
        is_safe, binary_sha, issues = inspect_archive_safety_and_binary_hash(archive)
        assert is_safe is False
        assert binary_sha is None
        assert any("bin/llama-server" in issue for issue in issues)

    def test_inspect_rejects_corrupt_gzip(self, tmp_path: Path) -> None:
        bad = tmp_path / "corrupt.tar.gz"
        bad.write_bytes(b"not a gzip archive at all")
        is_safe, binary_sha, issues = inspect_archive_safety_and_binary_hash(bad)
        assert is_safe is False
        assert binary_sha is None
        assert len(issues) == 1


class TestBuildCacheStore:
    def test_store_permissions_get_list_delete(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _make_valid_build(tmp_path, build_id="build-a")

        stored = store.store_build(archive, meta)
        assert stored.verified_at is not None

        # Verify directory permissions (0o700) and file permissions (0o600)
        build_dir = store.builds_dir / "build-a"
        assert stat.S_IMODE(store.cache_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(store.builds_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(build_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE((build_dir / "build.tar.gz").stat().st_mode) == 0o600
        assert stat.S_IMODE((build_dir / "metadata.json").stat().st_mode) == 0o600

        fetched = store.get_build("build-a")
        assert fetched is not None
        assert fetched.build_id == "build-a"
        assert store.get_build("nonexistent") is None
        assert store.archive_path_for(fetched) == build_dir / "build.tar.gz"

        assert store.delete_build("build-a") is True
        assert store.delete_build("build-a") is False
        assert not build_dir.exists()

    def test_store_rejects_tampered_archive_without_touching_cache(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _make_valid_build(tmp_path, build_id="tampered-1")

        # Tamper archive SHA-256 in metadata
        bad_hash_meta = meta.model_copy(update={"archive_sha256": "0" * 64})
        with pytest.raises(CacheCorruptError):
            store.store_build(archive, bad_hash_meta)
        assert not (store.builds_dir / "tampered-1").exists()

        # Tamper binary SHA-256 in metadata
        bad_bin_meta = meta.model_copy(update={"binary_sha256": "f" * 64})
        with pytest.raises(CacheCorruptError):
            store.store_build(archive, bad_bin_meta)
        assert not (store.builds_dir / "tampered-1").exists()

        # Tamper archive size in metadata
        bad_size_meta = meta.model_copy(update={"archive_size_bytes": meta.archive_size_bytes + 1})
        with pytest.raises(CacheCorruptError):
            store.store_build(archive, bad_size_meta)
        assert not (store.builds_dir / "tampered-1").exists()

    def test_store_rejects_unsafe_archive(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive = _create_tar_gz(
            tmp_path / "unsafe.tar.gz",
            {"../evil": b"x", "bin/llama-server": b"bin"},
        )
        meta = CacheEntryMetadata(
            build_id="unsafe-build",
            created_at=datetime.now(UTC),
            archive_sha256=compute_file_sha256(archive),
            archive_size_bytes=archive.stat().st_size,
            binary_sha256=hashlib.sha256(b"bin").hexdigest(),
            profile=_make_profile(),
            smoke_test_passed=True,
        )
        with pytest.raises(CacheCorruptError):
            store.store_build(archive, meta)
        assert not (store.builds_dir / "unsafe-build").exists()

    def test_list_builds_orders_newest_first_and_skips_corrupt_metadata(
        self, tmp_path: Path
    ) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        now = datetime.now(UTC)
        a1, m1 = _make_valid_build(tmp_path, build_id="older", created_at=now - timedelta(hours=2))
        a2, m2 = _make_valid_build(tmp_path, build_id="newer", created_at=now)
        store.store_build(a1, m1)
        store.store_build(a2, m2)

        corrupt_dir = store.builds_dir / "corrupt-entry"
        corrupt_dir.mkdir(parents=True)
        (corrupt_dir / "metadata.json").write_text("{not valid json", encoding="utf-8")

        builds = store.list_builds()
        assert [b.build_id for b in builds] == ["newer", "older"]

        all_results = {r.build_id: r for r in store.verify_all()}
        assert set(all_results.keys()) == {"older", "newer", "corrupt-entry"}
        assert all_results["older"].valid is True
        assert all_results["newer"].valid is True
        assert all_results["corrupt-entry"].valid is False
        assert any("Corrupted metadata.json" in r for r in all_results["corrupt-entry"].reasons)

    def test_verify_build_detects_post_store_tampering_and_pin_mismatch(
        self, tmp_path: Path
    ) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _make_valid_build(tmp_path, build_id="verify-me")
        store.store_build(archive, meta)
        assert store.verify_build("verify-me").valid is True

        # Tamper archive bytes on disk
        cached_archive = store.builds_dir / "verify-me" / "build.tar.gz"
        cached_archive.write_bytes(cached_archive.read_bytes() + b"corrupted")
        res = store.verify_build("verify-me")
        assert res.valid is False
        assert any("size mismatch" in r for r in res.reasons)
        assert any("Archive SHA-256 mismatch" in r for r in res.reasons)

        # Store a build with wrong commit & profile version directly on disk
        a_old, m_old = _make_valid_build(
            tmp_path,
            build_id="old-pin",
            profile_overrides={
                "build_profile_version": BUILD_PROFILE_VERSION + 1,
                "llama_cpp_commit": "deadbeef" * 5,
            },
        )
        old_dir = store.builds_dir / "old-pin"
        old_dir.mkdir(parents=True, exist_ok=True)
        (old_dir / m_old.archive_filename).write_bytes(a_old.read_bytes())
        (old_dir / "metadata.json").write_text(m_old.model_dump_json(indent=2), encoding="utf-8")
        pin_res = store.verify_build("old-pin")
        assert pin_res.valid is False
        assert any("build_profile_version" in r for r in pin_res.reasons)
        assert any("llama_cpp_commit" in r for r in pin_res.reasons)

    def test_check_compatibility_all_rules(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        runtime = _make_runtime(
            cuda_arch="75",
            gpu_compute_capability="7.5",
            cuda_version="12.4",
            glibc_version="2.35",
        )

        # Compatible: runtime CUDA 12.4 >= build 12.2, glibc 2.35 >= 2.31
        _, ok_meta = _make_valid_build(
            tmp_path,
            build_id="ok",
            profile_overrides={"cuda_version": "12.2", "glibc_version": "2.31"},
        )
        res = store.check_compatibility(ok_meta, runtime)
        assert res.compatible is True
        assert res.reasons == []

        # Wrong profile version
        _, bad_pv = _make_valid_build(
            tmp_path,
            build_id="bad-pv",
            profile_overrides={"build_profile_version": BUILD_PROFILE_VERSION + 9},
        )
        assert not store.check_compatibility(bad_pv, runtime).compatible

        # Wrong commit
        _, bad_commit = _make_valid_build(
            tmp_path,
            build_id="bad-commit",
            profile_overrides={"llama_cpp_commit": "0" * 40},
        )
        assert not store.check_compatibility(bad_commit, runtime).compatible

        # Wrong GPU arch & compute capability
        _, bad_gpu = _make_valid_build(
            tmp_path,
            build_id="bad-gpu",
            profile_overrides={"cuda_arch": "80", "gpu_compute_capability": "8.0"},
        )
        gpu_res = store.check_compatibility(bad_gpu, runtime)
        assert not gpu_res.compatible
        assert any("cuda_arch" in r for r in gpu_res.reasons)
        assert any("gpu_compute_capability" in r for r in gpu_res.reasons)

        # CUDA major mismatch
        _, bad_cuda_major = _make_valid_build(
            tmp_path,
            build_id="bad-cuda-major",
            profile_overrides={"cuda_version": "11.8"},
        )
        assert not store.check_compatibility(bad_cuda_major, runtime).compatible

        # Runtime CUDA minor older than build CUDA minor
        _, bad_cuda_minor = _make_valid_build(
            tmp_path,
            build_id="bad-cuda-minor",
            profile_overrides={"cuda_version": "12.6"},
        )
        assert not store.check_compatibility(bad_cuda_minor, runtime).compatible

        # Runtime glibc older than build glibc
        _, bad_glibc = _make_valid_build(
            tmp_path,
            build_id="bad-glibc",
            profile_overrides={"glibc_version": "2.39"},
        )
        assert not store.check_compatibility(bad_glibc, runtime).compatible

        # Smoke test did not pass
        _, bad_smoke = _make_valid_build(
            tmp_path,
            build_id="bad-smoke",
            smoke_test_passed=False,
        )
        assert not store.check_compatibility(bad_smoke, runtime).compatible

    def test_find_compatible_builds_orders_compatible_first_newest_first(
        self, tmp_path: Path
    ) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        now = datetime.now(UTC)
        a_incompat, m_incompat = _make_valid_build(
            tmp_path,
            build_id="a100-newest",
            created_at=now,
            profile_overrides={"cuda_arch": "80", "gpu_compute_capability": "8.0"},
        )
        a_compat_old, m_compat_old = _make_valid_build(
            tmp_path,
            build_id="t4-old",
            created_at=now - timedelta(hours=3),
        )
        a_compat_new, m_compat_new = _make_valid_build(
            tmp_path,
            build_id="t4-new",
            created_at=now - timedelta(hours=1),
        )
        store.store_build(a_incompat, m_incompat)
        store.store_build(a_compat_old, m_compat_old)
        store.store_build(a_compat_new, m_compat_new)

        ranked = store.find_compatible_builds(_make_runtime())
        assert [entry.build_id for entry, _ in ranked] == ["t4-new", "t4-old", "a100-newest"]
        assert [compat.compatible for _, compat in ranked] == [True, True, False]

    def test_record_drive_upload_updates_metadata_atomically(self, tmp_path: Path) -> None:
        store = BuildCacheStore(tmp_path / "cache")
        archive, meta = _make_valid_build(tmp_path, build_id="drive-build")
        store.store_build(archive, meta)

        updated = store.record_drive_upload(
            "drive-build",
            "/content/drive/MyDrive/localcolab/drive-build.tar.gz",
            meta.archive_sha256,
        )
        assert updated.drive_remote_path == "/content/drive/MyDrive/localcolab/drive-build.tar.gz"
        assert updated.drive_sha256 == meta.archive_sha256

        reloaded = store.get_build("drive-build")
        assert reloaded is not None
        assert reloaded.drive_remote_path == updated.drive_remote_path
        assert reloaded.drive_sha256 == updated.drive_sha256
        meta_file = store.builds_dir / "drive-build" / "metadata.json"
        assert stat.S_IMODE(meta_file.stat().st_mode) == 0o600
