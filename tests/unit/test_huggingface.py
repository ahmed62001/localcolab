"""Unit tests for Hugging Face parsing, GGUF discovery, and manifest building."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from localcolab.errors import (
    ErrorCategory,
    GatedModelAccessError,
    IncompleteSplitGgufError,
    InvalidInputError,
    InvalidModelUrlError,
    LocalColabError,
    NoGgufFilesError,
)
from localcolab.huggingface import (
    UrllibHfHttpClient,
    build_download_manifest,
    inspect_hf_model,
    parse_hf_input,
    resolve_hf_token,
)
from localcolab.protocol import HfInputKind

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64
_SHA_M = "d" * 64


class _FakeHfHttpClient:
    """In-memory fake `HfHttpClient` recording all requested URLs and tokens."""

    def __init__(
        self,
        responses: dict[str, tuple[int, Any, dict[str, str]] | tuple[int, Any]],
    ) -> None:
        self._responses = responses
        self.calls: list[tuple[str, str | None]] = []

    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        self.calls.append((url, token))
        if url not in self._responses:
            return 404, {"error": "Not Found"}, {}
        entry = self._responses[url]
        if len(entry) == 2:
            status, payload = entry
            return status, payload, {}
        return entry


class _ErroringHfHttpClient:
    """Fake `HfHttpClient` raising `LocalColabError(NETWORK_ERROR)`."""

    def get_json(self, url: str, *, token: str | None = None) -> tuple[int, Any, dict[str, str]]:
        del url, token
        raise LocalColabError(
            category=ErrorCategory.NETWORK_ERROR,
            summary="Simulated network error.",
            cause="Connection timed out.",
            suggested_fix="Retry.",
            runtime_may_be_active=False,
        )


class TestParseHfInput:
    def test_repo_id_and_optional_revision(self) -> None:
        parsed = parse_hf_input("Qwen/Qwen2.5-7B-Instruct-GGUF")
        assert parsed.kind == HfInputKind.REPO_ID
        assert parsed.repo_id == "Qwen/Qwen2.5-7B-Instruct-GGUF"
        assert parsed.revision == "main"
        assert parsed.subfolder is None
        assert parsed.filename is None

        parsed_rev = parse_hf_input("bartowski/Llama-3.2-3B-Instruct-GGUF@v1.0")
        assert parsed_rev.kind == HfInputKind.REPO_ID
        assert parsed_rev.repo_id == "bartowski/Llama-3.2-3B-Instruct-GGUF"
        assert parsed_rev.revision == "v1.0"

    def test_repo_urls_supported_hosts_and_query_fragment(self) -> None:
        for url in (
            "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF",
            "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/",
            "https://www.huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF?tab=files#readme",
            "https://hf.co/Qwen/Qwen2.5-7B-Instruct-GGUF",
            "huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF",
        ):
            parsed = parse_hf_input(url)
            assert parsed.kind == HfInputKind.REPO_URL
            assert parsed.repo_id == "Qwen/Qwen2.5-7B-Instruct-GGUF"
            assert parsed.revision == "main"
            assert parsed.subfolder is None
            assert parsed.filename is None

    def test_tree_urls_and_encoded_revisions(self) -> None:
        root_tree = parse_hf_input("https://huggingface.co/owner/repo/tree/main")
        assert root_tree.kind == HfInputKind.TREE_URL
        assert root_tree.repo_id == "owner/repo"
        assert root_tree.revision == "main"
        assert root_tree.subfolder is None

        sub_tree = parse_hf_input("https://huggingface.co/owner/repo/tree/main/sub/dir")
        assert sub_tree.kind == HfInputKind.TREE_URL
        assert sub_tree.revision == "main"
        assert sub_tree.subfolder == "sub/dir"

        pr_tree = parse_hf_input("https://huggingface.co/owner/repo/tree/refs%2Fpr%2F12")
        assert pr_tree.kind == HfInputKind.TREE_URL
        assert pr_tree.revision == "refs/pr/12"
        assert pr_tree.subfolder is None

        pr_sub = parse_hf_input("https://huggingface.co/owner/repo/tree/refs%2Fpr%2F12/sub/dir")
        assert pr_sub.kind == HfInputKind.TREE_URL
        assert pr_sub.revision == "refs/pr/12"
        assert pr_sub.subfolder == "sub/dir"

    def test_direct_gguf_file_urls(self) -> None:
        for action in ("blob", "resolve", "raw"):
            parsed = parse_hf_input(
                f"https://huggingface.co/owner/repo/{action}/refs%2Fpr%2F7/Q4_K_M/model-Q4_K_M.gguf?download=true"
            )
            assert parsed.kind == HfInputKind.FILE_URL
            assert parsed.repo_id == "owner/repo"
            assert parsed.revision == "refs/pr/7"
            assert parsed.filename == "Q4_K_M/model-Q4_K_M.gguf"
            assert parsed.subfolder is None

    @pytest.mark.parametrize(
        "bad_input",
        [
            "",
            "   ",
            "just-a-repo",
            "owner/repo/extra",
            "/owner/repo",
            "owner/repo/",
            "owner/repo@",
            "owner/repo@a@b",
            "https://example.com/owner/repo",
            "https://evilhuggingface.co/owner/repo",
            "ftp://huggingface.co/owner/repo",
            "//huggingface.co/owner/repo",
            "https://huggingface.co/owner",
            "https://huggingface.co/datasets/owner/repo",
            "https://huggingface.co/spaces/owner/repo",
            "https://huggingface.co/owner/repo/commits/main",
            "https://huggingface.co/owner/repo/tree/",
            "https://huggingface.co/owner/repo/blob/main",
            "https://huggingface.co/owner/repo/blob/main/README.md",
            "https://huggingface.co/owner/repo/resolve/main/config.json",
            "https://huggingface.co/owner/../repo",
            "https://huggingface.co/owner/repo/blob/main/../../secret.gguf",
            "https://huggingface.co/owner/repo/tree/main/%2e%2e/secret",
            "https://huggingface.co/owner/repo/blob/main/a\\b.gguf",
            "https://user@huggingface.co/owner/repo",
            "https://huggingface.co:8443/owner/repo",
            "https://huggingface.co/owner/repo with space",
        ],
    )
    def test_invalid_inputs_rejected(self, bad_input: str) -> None:
        with pytest.raises(InvalidModelUrlError):
            parse_hf_input(bad_input)


class TestResolveHfToken:
    def test_none_returns_none(self) -> None:
        assert resolve_hf_token(None) is None

    def test_reads_named_env_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LOCALCOLAB_TEST_HF_TOKEN", "  hf_abc1234567890  ")
        assert resolve_hf_token("LOCALCOLAB_TEST_HF_TOKEN") == "hf_abc1234567890"

    def test_missing_or_empty_env_var_raises_gated_error_without_secrets(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("MISSING_HF_VAR", raising=False)
        with pytest.raises(GatedModelAccessError) as exc_info:
            resolve_hf_token("MISSING_HF_VAR")
        assert "MISSING_HF_VAR" in exc_info.value.summary

        monkeypatch.setenv("EMPTY_HF_VAR", "   ")
        with pytest.raises(GatedModelAccessError) as exc_info_empty:
            resolve_hf_token("EMPTY_HF_VAR")
        assert "EMPTY_HF_VAR" in exc_info_empty.value.summary

    def test_blank_env_var_name_raises_invalid_input(self) -> None:
        with pytest.raises(InvalidInputError):
            resolve_hf_token("   ")


class TestInspectHfModel:
    def test_discovers_variants_mmproj_and_architecture(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/vl-model": (
                    200,
                    {
                        "id": "org/vl-model",
                        "private": False,
                        "gated": False,
                        "sha": "commit123",
                        "safetensors": {"total": 7_500_000_000},
                    },
                ),
                "https://huggingface.co/api/models/org/vl-model/tree/main?recursive=1": (
                    200,
                    [
                        {
                            "type": "file",
                            "path": "model-Q4_K_M.gguf",
                            "size": 4_200_000_000,
                            "lfs": {"oid": _SHA_A, "size": 4_200_000_000},
                        },
                        {
                            "type": "file",
                            "path": "model-IQ4_XS.gguf",
                            "size": 3_800_000_000,
                            "lfs": {"oid": _SHA_B, "size": 3_800_000_000},
                        },
                        {
                            "type": "file",
                            "path": "mmproj-model-f16.gguf",
                            "size": 600_000_000,
                            "lfs": {"oid": _SHA_M, "size": 600_000_000},
                        },
                        {
                            "type": "file",
                            "path": "README.md",
                            "size": 1024,
                        },
                    ],
                ),
                "https://huggingface.co/org/vl-model/resolve/main/config.json": (
                    200,
                    {
                        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                        "text_config": {
                            "max_position_embeddings": 32768,
                            "num_hidden_layers": 28,
                            "num_attention_heads": 28,
                            "num_key_value_heads": 4,
                            "hidden_size": 3584,
                        },
                        "vision_config": {"depth": 32},
                    },
                ),
                "https://huggingface.co/org/vl-model/resolve/main/tokenizer_config.json": (
                    200,
                    {
                        "chat_template": "{% if tools %}use tool_calls{% endif %}",
                    },
                ),
            }
        )

        descriptor = inspect_hf_model("org/vl-model", http_client=client)
        assert descriptor.repo_id == "org/vl-model"
        assert descriptor.revision == "main"
        assert descriptor.commit_sha == "commit123"
        assert descriptor.requires_token is False
        assert descriptor.selected_variant_hint is None
        assert len(descriptor.variants) == 2
        assert descriptor.incomplete_variants == []
        assert len(descriptor.mmproj_files) == 1
        assert descriptor.mmproj_files[0].precision_hint == "f16"

        by_quant = {v.quant_name: v for v in descriptor.variants}
        assert set(by_quant) == {"Q4_K_M", "IQ4_XS"}
        assert by_quant["Q4_K_M"].files[0].sha256 == _SHA_A
        assert by_quant["Q4_K_M"].mmproj is not None
        assert by_quant["Q4_K_M"].mmproj.path == "mmproj-model-f16.gguf"

        arch = descriptor.architecture
        assert arch.architecture == "Qwen2_5_VLForConditionalGeneration"
        assert arch.context_length == 32768
        assert arch.num_hidden_layers == 28
        assert arch.num_attention_heads == 28
        assert arch.num_key_value_heads == 4
        assert arch.embedding_length == 3584
        assert arch.head_dim == 128
        assert arch.parameter_count == 7_500_000_000
        assert arch.has_tool_use_template is True
        assert arch.is_vision_model is True

    def test_split_gguf_grouping_complete_and_incomplete(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/big": (200, {"private": False}),
                "https://huggingface.co/api/models/org/big/tree/main?recursive=1": (
                    200,
                    [
                        {
                            "type": "file",
                            "path": "big-Q4_K_M-00002-of-00002.gguf",
                            "lfs": {"oid": _SHA_B, "size": 2000},
                        },
                        {
                            "type": "file",
                            "path": "big-Q4_K_M-00001-of-00002.gguf",
                            "lfs": {"oid": _SHA_A, "size": 1000},
                        },
                        {
                            "type": "file",
                            "path": "big-Q8_0-00001-of-00003.gguf",
                            "lfs": {"oid": _SHA_C, "size": 3000},
                        },
                    ],
                ),
            }
        )

        descriptor = inspect_hf_model("https://hf.co/org/big", http_client=client)
        assert len(descriptor.variants) == 1
        complete = descriptor.variants[0]
        assert complete.quant_name == "Q4_K_M"
        assert complete.is_split is True
        assert complete.is_complete is True
        assert complete.total_size_bytes == 3000
        assert complete.primary_file_path == "big-Q4_K_M-00001-of-00002.gguf"
        assert [f.shard_index for f in complete.files] == [1, 2]

        assert len(descriptor.incomplete_variants) == 1
        incomplete = descriptor.incomplete_variants[0]
        assert incomplete.quant_name == "Q8_0"
        assert incomplete.is_complete is False
        assert incomplete.missing_shards == [2, 3]

    def test_direct_file_url_resolves_entire_split_group_and_manifest(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/split": (200, {"gated": "manual"}),
                "https://huggingface.co/api/models/org/split/tree/refs%2Fpr%2F9?recursive=1": (
                    200,
                    [
                        {
                            "type": "file",
                            "path": "Q4_K_M/model-Q4_K_M-00002-of-00002.gguf",
                            "lfs": {"oid": _SHA_B, "size": 2048},
                        },
                        {
                            "type": "file",
                            "path": "Q4_K_M/model-Q4_K_M-00001-of-00002.gguf",
                            "lfs": {"oid": _SHA_A, "size": 1024},
                        },
                        {
                            "type": "file",
                            "path": "Q8_0/model-Q8_0.gguf",
                            "lfs": {"oid": _SHA_C, "size": 4096},
                        },
                        {
                            "type": "file",
                            "path": "mmproj-BF16.gguf",
                            "lfs": {"oid": _SHA_M, "size": 512},
                        },
                    ],
                ),
            }
        )

        # User points to shard 2 directly!
        url = (
            "https://huggingface.co/org/split/resolve/refs%2Fpr%2F9/"
            "Q4_K_M/model-Q4_K_M-00002-of-00002.gguf"
        )
        descriptor = inspect_hf_model(url, hf_token="hf_secret_value_1234", http_client=client)
        assert descriptor.is_gated is True
        assert descriptor.requires_token is True
        assert descriptor.selected_variant_hint == "Q4_K_M"
        assert len(descriptor.variants) == 1
        variant = descriptor.variants[0]
        assert [f.shard_index for f in variant.files] == [1, 2]
        assert variant.total_size_bytes == 3072
        assert variant.mmproj is not None
        assert variant.mmproj.precision_hint == "bf16"

        manifest = build_download_manifest(descriptor, variant, download_id="dl-1")
        assert manifest.download_id == "dl-1"
        assert manifest.requires_auth is True
        assert manifest.primary_file_relative_path == "Q4_K_M/model-Q4_K_M-00001-of-00002.gguf"
        assert manifest.mmproj_relative_path == "mmproj-BF16.gguf"
        assert manifest.total_size_bytes == 3584
        assert [f.repo_path for f in manifest.files] == [
            "Q4_K_M/model-Q4_K_M-00001-of-00002.gguf",
            "Q4_K_M/model-Q4_K_M-00002-of-00002.gguf",
            "mmproj-BF16.gguf",
        ]
        assert "hf_secret_value_1234" not in manifest.model_dump_json()

    def test_direct_file_url_incomplete_split_raises(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/broken": (200, {}),
                "https://huggingface.co/api/models/org/broken/tree/main?recursive=1": (
                    200,
                    [
                        {
                            "type": "file",
                            "path": "model-Q4_K_M-00001-of-00002.gguf",
                            "size": 1000,
                        }
                    ],
                ),
            }
        )
        with pytest.raises(IncompleteSplitGgufError):
            inspect_hf_model(
                "https://huggingface.co/org/broken/blob/main/model-Q4_K_M-00001-of-00002.gguf",
                http_client=client,
            )

    def test_only_incomplete_splits_raises(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/only-incomplete": (200, {}),
                "https://huggingface.co/api/models/org/only-incomplete/tree/main?recursive=1": (
                    200,
                    [
                        {
                            "type": "file",
                            "path": "model-Q5_K_M-00001-of-00002.gguf",
                            "size": 1000,
                        }
                    ],
                ),
            }
        )
        with pytest.raises(IncompleteSplitGgufError):
            inspect_hf_model("org/only-incomplete", http_client=client)

    def test_tree_subfolder_filters_files(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/sub": (200, {}),
                "https://huggingface.co/api/models/org/sub/tree/main?recursive=1": (
                    200,
                    [
                        {"type": "file", "path": "Q4_K_M/m-Q4_K_M.gguf", "size": 1000},
                        {"type": "file", "path": "Q8_0/m-Q8_0.gguf", "size": 2000},
                    ],
                ),
            }
        )
        descriptor = inspect_hf_model(
            "https://huggingface.co/org/sub/tree/main/Q4_K_M",
            http_client=client,
        )
        assert [v.quant_name for v in descriptor.variants] == ["Q4_K_M"]

    def test_no_gguf_files_raises(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/safetensors-only": (200, {}),
                "https://huggingface.co/api/models/org/safetensors-only/tree/main?recursive=1": (
                    200,
                    [
                        {"type": "file", "path": "model.safetensors", "size": 5000},
                        {"type": "file", "path": "mmproj-f16.gguf", "size": 500},
                    ],
                ),
            }
        )
        with pytest.raises(NoGgufFilesError):
            inspect_hf_model("org/safetensors-only", http_client=client)

    def test_http_401_403_404_and_5xx_mapping(self) -> None:
        secret = "hf_super_secret_token_999"
        client_401 = _FakeHfHttpClient(
            {"https://huggingface.co/api/models/org/gated": (401, {"error": "Unauthorized"})}
        )
        with pytest.raises(GatedModelAccessError) as exc_401:
            inspect_hf_model("org/gated", hf_token=secret, http_client=client_401)
        assert secret not in exc_401.value.format_user_message()

        client_403 = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/gated": (200, {"gated": "auto"}),
                "https://huggingface.co/api/models/org/gated/tree/main?recursive=1": (
                    403,
                    {"error": "Forbidden"},
                ),
            }
        )
        with pytest.raises(GatedModelAccessError):
            inspect_hf_model("org/gated", http_client=client_403)

        client_404 = _FakeHfHttpClient({})
        with pytest.raises(InvalidModelUrlError):
            inspect_hf_model("org/missing", http_client=client_404)

        client_502 = _FakeHfHttpClient(
            {"https://huggingface.co/api/models/org/err": (502, {"error": "Bad Gateway"})}
        )
        with pytest.raises(LocalColabError) as exc_502:
            inspect_hf_model("org/err", http_client=client_502)
        assert exc_502.value.category == ErrorCategory.NETWORK_ERROR

        with pytest.raises(LocalColabError) as exc_net:
            inspect_hf_model("org/err", http_client=_ErroringHfHttpClient())
        assert exc_net.value.category == ErrorCategory.NETWORK_ERROR

    def test_optional_config_404_is_ignored(self) -> None:
        client = _FakeHfHttpClient(
            {
                "https://huggingface.co/api/models/org/minimal": (200, {}),
                "https://huggingface.co/api/models/org/minimal/tree/main?recursive=1": (
                    200,
                    [{"type": "file", "path": "model-Q5_0.gguf", "size": 1234}],
                ),
            }
        )
        descriptor = inspect_hf_model("org/minimal", http_client=client)
        assert descriptor.variants[0].quant_name == "Q5_0"
        assert descriptor.architecture.context_length is None
        assert descriptor.architecture.has_tool_use_template is False


class TestUrllibHfHttpClient:
    def test_bearer_header_and_error_handling_without_leaking_token(self) -> None:
        captured_auth_headers: list[str | None] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                captured_auth_headers.append(self.headers.get("Authorization"))
                if self.path == "/ok":
                    body = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = json.dumps({"error": "Forbidden"}).encode("utf-8")
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            client = UrllibHfHttpClient(timeout=5.0)
            status, payload, _ = client.get_json(f"http://127.0.0.1:{port}/ok")
            assert status == 200
            assert payload == {"ok": True}

            secret = "hf_local_test_secret_xyz"
            status_403, payload_403, _ = client.get_json(
                f"http://127.0.0.1:{port}/forbidden",
                token=secret,
            )
            assert status_403 == 403
            assert payload_403 == {"error": "Forbidden"}
            assert captured_auth_headers == [None, f"Bearer {secret}"]
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
