"""Batch 4 security regression tests for LC-H2, LC-M21, LC-M22, and LC-M23."""

from __future__ import annotations

import hashlib
import io
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from localcolab.agent.build_llama import package_llama_build
from localcolab.build_orchestrator import BuildCacheOrchestrator
from localcolab.cache import (
    BuildCacheStore,
    compute_file_sha256,
    inspect_archive_safety_and_binary_hash,
)
from localcolab.errors import CacheCorruptError, InvalidInputError
from localcolab.protocol import (
    BUILD_PROFILE_VERSION,
    PINNED_LLAMA_CPP_COMMIT,
    AgentArtifactManifest,
    BuildProfile,
    BuildTransferMode,
    CacheEntryMetadata,
    CompatibilityResult,
    RemoteSmokeTestResult,
    RuntimeEnvironmentInfo,
)


def _make_runtime(*, cuda_arch: str = "75", cc: str = "7.5") -> RuntimeEnvironmentInfo:
    return RuntimeEnvironmentInfo(
        gpu_name="Tesla T4" if cuda_arch == "75" else "NVIDIA L4",
        gpu_compute_capability=cc,
        cuda_arch=cuda_arch,
        vram_total_mib=15360,
        vram_free_mib=15000,
        driver_version="550.54.15",
        cuda_version="12.4",
        glibc_version="2.35",
    )


def _make_profile(
    *,
    cuda_arch: str = "75",
    cc: str = "7.5",
    commit: str = PINNED_LLAMA_CPP_COMMIT,
    profile_version: int = BUILD_PROFILE_VERSION,
) -> BuildProfile:
    return BuildProfile(
        build_profile_version=profile_version,
        llama_cpp_commit=commit,
        gpu_name="Tesla T4" if cuda_arch == "75" else "NVIDIA L4",
        gpu_compute_capability=cc,
        cuda_arch=cuda_arch,
        cuda_version="12.2",
        driver_version="550.54.15",
        glibc_version="2.35",
    )


def _make_archive_and_meta(
    tmp_path: Path,
    *,
    build_id: str,
    cuda_arch: str = "75",
    cc: str = "7.5",
    commit: str = PINNED_LLAMA_CPP_COMMIT,
    profile_version: int = BUILD_PROFILE_VERSION,
    smoke_test_passed: bool = True,
    embed_meta: CacheEntryMetadata | None = None,
    raw_embedded_json: bytes | None = None,
) -> tuple[Path, CacheEntryMetadata]:
    binary_bytes = f"fake-llama-server-{build_id}".encode()
    archive_path = tmp_path / f"{build_id}.tar.gz"
    profile = _make_profile(
        cuda_arch=cuda_arch,
        cc=cc,
        commit=commit,
        profile_version=profile_version,
    )
    binary_sha = hashlib.sha256(binary_bytes).hexdigest()

    created_at = datetime.now(UTC)
    meta_template = CacheEntryMetadata(
        build_id=build_id,
        created_at=created_at,
        archive_filename="build.tar.gz",
        archive_sha256="",
        archive_size_bytes=0,
        binary_sha256=binary_sha,
        profile=profile,
        smoke_test_passed=smoke_test_passed,
    )

    with tarfile.open(archive_path, "w:gz") as tar:
        info = tarfile.TarInfo(name="bin/llama-server")
        info.size = len(binary_bytes)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(binary_bytes))
        if raw_embedded_json is not None:
            meta_info = tarfile.TarInfo(name="metadata.json")
            meta_info.size = len(raw_embedded_json)
            meta_info.mode = 0o644
            tar.addfile(meta_info, io.BytesIO(raw_embedded_json))
        else:
            effective_embed = embed_meta if embed_meta is not None else meta_template
            raw = effective_embed.model_dump_json(indent=2).encode("utf-8")
            meta_info = tarfile.TarInfo(name="metadata.json")
            meta_info.size = len(raw)
            meta_info.mode = 0o644
            tar.addfile(meta_info, io.BytesIO(raw))

    meta = meta_template.model_copy(
        update={
            "archive_sha256": compute_file_sha256(archive_path),
            "archive_size_bytes": archive_path.stat().st_size,
        }
    )
    return archive_path, meta


class _FakeAdapter:
    pass


class _FakeDeployer:
    def deploy_and_verify(self, adapter: Any, session_name: str) -> AgentArtifactManifest:
        _ = (adapter, session_name)
        return AgentArtifactManifest(
            agent_version="0.1.0",
            filename="agent.pyz",
            sha256="a" * 64,
            size_bytes=128,
        )


def test_list_builds_and_orchestrator_reject_cross_dir_build_id_aliasing(tmp_path: Path) -> None:
    store = BuildCacheStore(tmp_path / "cache")

    # Store a legitimate sm_89 build.
    legit_archive, legit_meta = _make_archive_and_meta(
        tmp_path,
        build_id="legit-sm89",
        cuda_arch="89",
        cc="8.9",
    )
    store.store_build(legit_archive, legit_meta)

    # Plant a poisoned directory whose metadata.json aliases build_id="legit-sm89" with sm_75.
    poison_dir = store.builds_dir / "poisoned-alias"
    poison_dir.mkdir(parents=True, exist_ok=True)
    poison_src = tmp_path / "poison_src"
    poison_src.mkdir(exist_ok=True)
    poison_archive, poison_meta = _make_archive_and_meta(
        poison_src,
        build_id="poisoned-alias",
        cuda_arch="75",
        cc="7.5",
    )
    aliased_meta = poison_meta.model_copy(update={"build_id": "legit-sm89"})
    (poison_dir / "build.tar.gz").write_bytes(poison_archive.read_bytes())
    (poison_dir / "metadata.json").write_text(
        aliased_meta.model_dump_json(indent=2),
        encoding="utf-8",
    )

    listed = store.list_builds()
    assert [e.build_id for e in listed] == ["legit-sm89"]

    # Also verify BuildCacheOrchestrator enforces verification.entry == entry even if
    # find_compatible_builds yields a mismatched/aliased entry.
    class _AliasedStore(BuildCacheStore):
        def find_compatible_builds(
            self, runtime_info: RuntimeEnvironmentInfo
        ) -> list[tuple[CacheEntryMetadata, CompatibilityResult]]:
            _ = runtime_info
            return [(aliased_meta, CompatibilityResult(compatible=True, reasons=[]))]

    class _SpyAgentClient:
        def __init__(self) -> None:
            self.uploaded: list[str] = []

        def inspect_runtime(self) -> RuntimeEnvironmentInfo:
            return _make_runtime(cuda_arch="75", cc="7.5")

        def upload_build(self, build_id: str, archive_path: Path, *, expected_sha256: str) -> None:
            _ = (archive_path, expected_sha256)
            self.uploaded.append(build_id)

        def verify_cached_build(self, *args: Any, **kwargs: Any) -> RemoteSmokeTestResult:
            _ = (args, kwargs)
            return RemoteSmokeTestResult(passed=True)

    aliased_store = _AliasedStore(tmp_path / "cache")
    orch = BuildCacheOrchestrator(aliased_store)
    client = _SpyAgentClient()
    with pytest.raises(CacheCorruptError):
        orch.prepare_llama_build(
            "lc-alias",
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
            deployer=_FakeDeployer(),
            agent_client=client,  # type: ignore[arg-type]
            staging_dir=tmp_path / "staging",
            allow_rebuild=False,
            transfer_mode=BuildTransferMode.SSH_UPLOAD,
        )
    assert client.uploaded == []


def test_inspect_archive_safety_rejects_decompression_bomb(tmp_path: Path) -> None:
    # 1. Single zero-filled 4 MiB member compressed into a tiny .tar.gz exceeding 1 MiB cap.
    bomb_archive = tmp_path / "bomb.tar.gz"
    big_zeros = b"\x00" * (4 * 1024 * 1024)
    with tarfile.open(bomb_archive, "w:gz") as tar:
        info = tarfile.TarInfo(name="bin/llama-server")
        info.size = len(big_zeros)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(big_zeros))

    assert bomb_archive.stat().st_size < 64 * 1024
    is_safe, binary_sha, issues = inspect_archive_safety_and_binary_hash(
        bomb_archive,
        max_total_bytes=1024 * 1024,
    )
    assert is_safe is False
    assert binary_sha is None
    assert any("uncompressed byte limit" in issue for issue in issues)

    # 2. Excessive member count exceeds max_members cap.
    many_archive = tmp_path / "many.tar.gz"
    with tarfile.open(many_archive, "w:gz") as tar:
        for idx in range(10):
            info = tarfile.TarInfo(name=f"extra/f{idx}.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        srv = tarfile.TarInfo(name="bin/llama-server")
        srv.size = 3
        tar.addfile(srv, io.BytesIO(b"bin"))

    is_safe_m, _, issues_m = inspect_archive_safety_and_binary_hash(many_archive, max_members=5)
    assert is_safe_m is False
    assert any("maximum member count" in issue for issue in issues_m)


def test_prepare_llama_build_rejects_traversal_in_agent_archive_filename(tmp_path: Path) -> None:
    store = BuildCacheStore(tmp_path / "cache")
    staging_dir = tmp_path / "staging"
    victim = tmp_path / "victim.tar.gz"
    victim.write_bytes(b"do-not-clobber-or-unlink")

    _, valid_meta = _make_archive_and_meta(tmp_path, build_id="t4-trav")

    for bad_filename in ("../victim.tar.gz", "x/../../victim.tar.gz", "sub/evil.tar.gz"):
        bad_meta = valid_meta.model_copy(update={"archive_filename": bad_filename})

        class _HostileBuildAgent:
            def __init__(self, meta: CacheEntryMetadata) -> None:
                self._meta = meta
                self.download_called = False

            def inspect_runtime(self) -> RuntimeEnvironmentInfo:
                return _make_runtime()

            def build_llama(self, **kwargs: Any) -> CacheEntryMetadata:
                _ = kwargs
                return self._meta

            def download_build(self, *args: Any, **kwargs: Any) -> Path:
                _ = (args, kwargs)
                self.download_called = True
                raise AssertionError("download_build must not be called on traversal filename")

        client = _HostileBuildAgent(bad_meta)
        orch = BuildCacheOrchestrator(store)
        with pytest.raises(InvalidInputError, match="archive filename"):
            orch.prepare_llama_build(
                "lc-trav",
                adapter=_FakeAdapter(),  # type: ignore[arg-type]
                deployer=_FakeDeployer(),
                agent_client=client,  # type: ignore[arg-type]
                staging_dir=staging_dir,
                transfer_mode=BuildTransferMode.SSH_UPLOAD,
            )
        assert client.download_called is False
        assert victim.read_bytes() == b"do-not-clobber-or-unlink"


def test_cache_store_and_verify_enforce_pinned_commit_profile_and_smoke_passed(
    tmp_path: Path,
) -> None:
    store = BuildCacheStore(tmp_path / "cache")

    # 1. store_build rejects wrong commit, wrong profile version, and smoke_test_passed=False.
    a_commit, m_commit = _make_archive_and_meta(
        tmp_path,
        build_id="bad-commit",
        commit="0" * 40,
    )
    with pytest.raises(CacheCorruptError) as commit_exc:
        store.store_build(a_commit, m_commit)
    assert "llama_cpp_commit" in (commit_exc.value.cause or "")

    a_pv, m_pv = _make_archive_and_meta(
        tmp_path,
        build_id="bad-pv",
        profile_version=BUILD_PROFILE_VERSION + 1,
    )
    with pytest.raises(CacheCorruptError) as pv_exc:
        store.store_build(a_pv, m_pv)
    assert "build_profile_version" in (pv_exc.value.cause or "")

    a_smoke, m_smoke = _make_archive_and_meta(
        tmp_path,
        build_id="bad-smoke",
        smoke_test_passed=False,
    )
    with pytest.raises(CacheCorruptError) as smoke_exc:
        store.store_build(a_smoke, m_smoke)
    assert "smoke_test_passed" in (smoke_exc.value.cause or "")

    # 2. store_build rejects embedded metadata.json mismatch or corruption.
    _, base_meta = _make_archive_and_meta(tmp_path, build_id="mismatched-embed")
    wrong_embed = base_meta.model_copy(update={"build_id": "other-build"})
    a_embed_bad, m_embed_bad = _make_archive_and_meta(
        tmp_path,
        build_id="mismatched-embed",
        embed_meta=wrong_embed,
    )
    with pytest.raises(CacheCorruptError) as embed_exc:
        store.store_build(a_embed_bad, m_embed_bad)
    assert "Embedded metadata" in (embed_exc.value.cause or "")

    a_embed_corrupt, m_embed_corrupt = _make_archive_and_meta(
        tmp_path,
        build_id="corrupt-embed",
        raw_embedded_json=b"{not json",
    )
    with pytest.raises(CacheCorruptError) as corrupt_exc:
        store.store_build(a_embed_corrupt, m_embed_corrupt)
    assert "metadata.json" in (corrupt_exc.value.cause or "")

    # 3. verify_build rejects smoke_test_passed=False and embedded metadata mismatches on disk.
    smoke_dir = store.builds_dir / "disk-smoke-false"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    (smoke_dir / "build.tar.gz").write_bytes(a_smoke.read_bytes())
    (smoke_dir / "metadata.json").write_text(
        m_smoke.model_copy(update={"build_id": "disk-smoke-false"}).model_dump_json(indent=2),
        encoding="utf-8",
    )
    smoke_verify = store.verify_build("disk-smoke-false")
    assert smoke_verify.valid is False
    assert any("smoke_test_passed" in r for r in smoke_verify.reasons)

    embed_dir = store.builds_dir / "disk-embed-mismatch"
    embed_dir.mkdir(parents=True, exist_ok=True)
    (embed_dir / "build.tar.gz").write_bytes(a_embed_bad.read_bytes())
    (embed_dir / "metadata.json").write_text(
        m_embed_bad.model_copy(update={"build_id": "disk-embed-mismatch"}).model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )
    embed_verify = store.verify_build("disk-embed-mismatch")
    assert embed_verify.valid is False
    assert any("Embedded metadata" in r for r in embed_verify.reasons)

    # 4. Valid package_llama_build archive passes store_build and verify_build cleanly.
    bin_dir = tmp_path / "pkg_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "llama-server").write_bytes(b"real-packaged-binary")
    pkg_archive, pkg_meta = package_llama_build(
        bin_dir,
        tmp_path / "good.tar.gz",
        build_id="good-packaged",
        profile=_make_profile(),
        smoke_test_passed=True,
    )
    stored = store.store_build(pkg_archive, pkg_meta)
    assert stored.build_id == "good-packaged"
    assert store.verify_build("good-packaged").valid is True


def test_lc_m23_shared_lib_tamper_and_missing_embedded_metadata_rejected(tmp_path: Path) -> None:
    store = BuildCacheStore(tmp_path / "cache")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "llama-server").write_bytes(b"real-server-elf")
    (bin_dir / "libllama.so").write_bytes(b"real-libllama-so")

    archive, meta = package_llama_build(
        bin_dir,
        tmp_path / "pkg.tar.gz",
        build_id="lib-check-build",
        profile=_make_profile(),
        smoke_test_passed=True,
    )
    assert "bin/libllama.so" in meta.shared_lib_sha256s
    store.store_build(archive, meta)
    assert store.verify_build("lib-check-build").valid is True

    # 1. Tamper bin/libllama.so + omit embedded metadata.json + update outer archive_sha256.
    tampered_archive = tmp_path / "tampered.tar.gz"
    with tarfile.open(tampered_archive, "w:gz") as tar:
        for member_name, data in (
            ("bin/llama-server", b"real-server-elf"),
            ("bin/libllama.so", b"evil-libllama-so"),
        ):
            info = tarfile.TarInfo(name=member_name)
            info.size = len(data)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))

    tampered_meta = meta.model_copy(
        update={
            "build_id": "tampered-no-embed",
            "archive_sha256": compute_file_sha256(tampered_archive),
            "archive_size_bytes": tampered_archive.stat().st_size,
        }
    )
    with pytest.raises(CacheCorruptError) as exc_info:
        store.store_build(tampered_archive, tampered_meta)
    cause = exc_info.value.cause or ""
    assert "shared library" in cause.lower() or "metadata.json" in cause.lower()

    # 2. Same tampered archive planted on disk must fail verify_build().
    disk_dir = store.builds_dir / "tampered-no-embed"
    disk_dir.mkdir(parents=True, exist_ok=True)
    (disk_dir / tampered_meta.archive_filename).write_bytes(tampered_archive.read_bytes())
    (disk_dir / "metadata.json").write_text(
        tampered_meta.model_dump_json(indent=2), encoding="utf-8"
    )
    verify_res = store.verify_build("tampered-no-embed")
    assert verify_res.valid is False
    assert any(
        "shared library" in reason.lower() or "metadata.json" in reason.lower()
        for reason in verify_res.reasons
    )
