import pytest

from app.core.security import (
    ValidationError,
    redact,
    validate_gguf_file,
    validate_google_auth_url,
    validate_host_header,
    validate_repo_id,
    verify_api_key,
)


def test_valid_repo_and_gguf_path():
    assert validate_repo_id("Qwen/Qwen3-Next-GGUF") == "Qwen/Qwen3-Next-GGUF"
    assert validate_gguf_file("Q4_K_M/model.gguf") == "Q4_K_M/model.gguf"


@pytest.mark.parametrize("repo", ["", "owner", "owner/model/extra", "../owner/model", "owner/../../x", "owner/model;id"])
def test_invalid_repo_rejected(repo):
    with pytest.raises(ValidationError):
        validate_repo_id(repo)


@pytest.mark.parametrize("filename", ["", "../model.gguf", "/tmp/model.gguf", "folder/../../x.gguf", "model.bin", "folder\\model.gguf"])
def test_invalid_gguf_file_rejected(filename):
    with pytest.raises(ValidationError):
        validate_gguf_file(filename)


def test_api_key_compare_is_exact():
    assert verify_api_key("secret", "secret")
    assert not verify_api_key("secret", "Secret")
    assert not verify_api_key("secret", None)


@pytest.mark.parametrize("url", [
    "https://accounts.google.com/o/oauth2/auth?client_id=abc",
    "https://accounts.google.com:443/o/oauth2/v2/auth",
])
def test_valid_google_auth_url(url):
    assert validate_google_auth_url(url) == url


@pytest.mark.parametrize("url", [
    "http://accounts.google.com/o/oauth2/auth",
    "https://accounts.google.com.evil.example/o/oauth2/auth",
    "https://evil.example/?next=accounts.google.com",
    "https://user@accounts.google.com/o/oauth2/auth",
    "https://accounts.google.com:8443/o/oauth2/auth",
    "javascript:alert(1)",
])
def test_invalid_google_auth_url_rejected(url):
    assert validate_google_auth_url(url) is None


@pytest.mark.parametrize("raw,expected", [
    ("127.0.0.1:8765", ("127.0.0.1", "127.0.0.1:8765")),
    ("LOCALHOST", ("localhost", "localhost")),
    ("[::1]:8765", ("::1", "[::1]:8765")),
])
def test_valid_host_header(raw, expected):
    assert validate_host_header(raw) == expected


@pytest.mark.parametrize("raw", [
    "",
    "foo@127.0.0.1:8765",
    "127.0.0.1:8765/evil",
    "127.0.0.1?a=b",
    "127.0.0.1#frag",
    "127.0.0.1\\evil",
    "127.0.0.1:99999",
])
def test_invalid_host_header_rejected(raw):
    assert validate_host_header(raw) is None


def test_redact_masks_json_and_provider_secrets():
    raw = (
        '{"access_token": "tok123", "refresh_token": "1//0gABCDEF"} '
        'token=hf_AbCdEfGhIjKlMn client_secret=GOCSPX-secretValue '
        'key=AIzaSyDummyKey1234567890 api_key=lc-abcdefghijklmnopqrstuv '
        'https://accounts.google.com/cb?code=4/0AfJohX_secret&state=xyz'
    )
    redacted = redact(raw)
    for leaked in ("tok123", "1//0gABCDEF", "hf_AbCdEfGhIjKlMn", "GOCSPX-secretValue",
                   "AIzaSyDummyKey1234567890", "lc-abcdefghijklmnopqrstuv", "4/0AfJohX_secret", "state=xyz"):
        assert leaked not in redacted
