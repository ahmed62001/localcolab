from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from app.config import settings
from app.core.security import validate_gguf_file
from app.services.build_manager import PINNED_COMMIT

_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,79}$")

#: Pinned llama.cpp commit used when no ref is specified; kept in sync with build_manager.PINNED_COMMIT.
DEFAULT_LLAMA_CPP_REF = PINNED_COMMIT


class AgentScriptBuilder:
    def build(
        self,
        repo_id: str,
        filename: str,
        upload_build_to_drive: bool,
        cached_archive_sha256: str = "",
        cached_arch: str = "",
        context_size: str = "AUTO",
        parallel_requests: str = "AUTO",
        pinned_release: dict[str, Any] | None = None,
        use_cached_fallback: bool = False,
        prompt_caching: bool = True,
        usage_preset: str = "agent",
        mmproj_filename: str | None = None,
        mmproj_size_bytes: int | None = None,
    ) -> Path:
        template = Path(__file__).with_name("bootstrap_template.py").read_text("utf-8")
        llama_cpp_ref = os.getenv("LOCALCOLAB_LLAMA_CPP_REF", "").strip() or DEFAULT_LLAMA_CPP_REF
        if llama_cpp_ref and (not _GIT_REF_RE.fullmatch(llama_cpp_ref) or ".." in llama_cpp_ref):
            raise ValueError("Invalid LOCALCOLAB_LLAMA_CPP_REF value.")
        cleaned_mmproj = ""
        cleaned_mmproj_size = 0
        if mmproj_filename:
            validated_mmproj = validate_gguf_file(mmproj_filename)
            if validated_mmproj == "__auto__":
                raise ValueError("mmproj_filename cannot be '__auto__'.")
            cleaned_mmproj = validated_mmproj
            if isinstance(mmproj_size_bytes, (int, float)) and not isinstance(mmproj_size_bytes, bool) and mmproj_size_bytes > 0:
                cleaned_mmproj_size = int(mmproj_size_bytes)
        pinned_payload = None
        if pinned_release is not None:
            pinned_payload = {
                "arch": str(pinned_release.get("arch") or "").strip().lower(),
                "url": str(pinned_release.get("url") or "").strip(),
                "size": int(pinned_release.get("size") or 0),
                "sha256": str(pinned_release.get("sha256") or "").strip().lower(),
            }
        config = {
            "repo_id": repo_id,
            "filename": filename,
            "mmproj_filename": cleaned_mmproj,
            "mmproj_size_bytes": cleaned_mmproj_size,
            "cached_archive": "/content/llama-build-cache.tar.gz" if cached_archive_sha256 else "",
            "cached_archive_sha256": cached_archive_sha256,
            "cached_arch": cached_arch,
            "pinned_release": pinned_payload,
            "use_cached_fallback": bool(use_cached_fallback),
            "llama_cpp_ref": llama_cpp_ref,
            "upload_build_to_drive": bool(upload_build_to_drive),
            "context_size": str(context_size or "AUTO"),
            "parallel_requests": str(parallel_requests or "AUTO"),
            "prompt_caching": bool(prompt_caching),
            "usage_preset": str(usage_preset or "agent"),
        }
        # JSON is encoded as one Python string literal; model identifiers never enter a shell.
        encoded = repr(json.dumps(config, ensure_ascii=True))
        rendered = template.replace("__CONFIG_JSON__", encoded)
        settings.jobs_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = settings.jobs_dir / "bootstrap.py"
        path.write_text(rendered, encoding="utf-8")
        path.chmod(0o600)
        return path

    @staticmethod
    def status_script() -> Path:
        return Path(__file__).with_name("remote_status.py")


class AgentOutputParser:
    @staticmethod
    def parse_line(line: str) -> dict[str, Any] | None:
        if line.startswith("LOCALCOLAB_EVENT="):
            try:
                return json.loads(line.split("=", 1)[1])
            except json.JSONDecodeError:
                return None
        if line.startswith("LOCALCOLAB_RESULT="):
            try:
                return {"result": json.loads(line.split("=", 1)[1])}
            except json.JSONDecodeError:
                return None
        if line.startswith("REMOTE_LOG="):
            return {"remote_log": line.split("=", 1)[1]}
        return None
