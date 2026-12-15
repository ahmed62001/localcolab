# LocalColab Release Checklist

Complete every item below before tagging, pushing, or publishing a LocalColab release.

## 1. Automated Quality Gates

- [ ] Run full offline test suite (`uv run pytest`) — all unit, integration, and contract tests pass with no skipped/relaxed assertions.
- [ ] Run linter (`uv run ruff check src tests`) — zero errors.
- [ ] Run formatter check (`uv run ruff format --check src tests`) — zero formatting diffs.
- [ ] Run type checker (`uv run mypy src/localcolab`) — zero errors.

## 2. Security & Secret Scan

- [ ] Scan repository, docs, scripts, tests, and logs to confirm zero committed secrets, API keys, Hugging Face tokens, SSH private keys, or user credentials.
- [ ] Verify zero `shell=True` subprocess calls, zero non-loopback listener bindings, zero public tunnel/relay integrations, and zero broad process-name killers (`pkill`).
- [ ] Verify `SessionRecord` and all shared Pydantic contracts enforce `extra="forbid"` and exclude secret fields.

## 3. Clean Linux Installer Verification (`uv` & `pipx`)

- [ ] Run `bash -n install.sh`.
- [ ] Run `./install.sh --dry-run` and verify output explains all steps without modifying files or shell profiles.
- [ ] Test isolated `uv` install on Linux (`UV_TOOL_DIR=/tmp/... UV_TOOL_BIN_DIR=/tmp/... ./install.sh --method uv --from .`) and verify `localcolab --version` and `localcolab --help`.
- [ ] Test isolated `pipx` install on Linux (`PIPX_HOME=/tmp/... PIPX_BIN_DIR=/tmp/... ./install.sh --method pipx --from .`) and verify `localcolab --version` and `localcolab --help`.
- [ ] Clean up temporary test directories in `/tmp`.

## 4. Supply Chain & Pinned Artifact Verification

- [ ] Confirm `pyproject.toml` dependencies and `requires-python = ">=3.12"` match verified `google-colab-cli >= 0.8.1`.
- [ ] Confirm pinned `llama.cpp` revision (`v1.1.1`, commit `1579b02545274244eb159d204218d8dfab37baf0`) in `src/localcolab/protocol.py` and docs.
- [ ] Verify every entry in `PINNED_BUILD_RELEASES` (`build_id`, release `url`, `archive_size_bytes`, `archive_sha256`, `binary_sha256`, and `BuildProfile`) against the published release asset.
- [ ] Verify deterministic Agent `.pyz` build (`agent_bundle.py`) and pre-execution SHA-256 + version checks.
- [ ] Verify built wheel/sdist packaging permissions contain no group/world-writable modes (`0755` directories, `0644` files) prior to build/publish.

## 5. License, Disclaimers, Terms & Packaging Audit

- [ ] Confirm `LICENSE` contains the full MIT License text and `pyproject.toml` declares `license = "MIT"` and `license-files = ["LICENSE"]`.
- [ ] Confirm `README.md` and CLI root help prominently state:
  - LocalColab is an independent open-source project and is **not** an official Google product or endorsed by Google.
  - No claims of public API access, guaranteed GPU availability, or guaranteed compliance with Google Colab Terms.
  - Personal interactive use notice instructing users to review current Google Colab Terms of Service.
- [ ] Check GitHub organization/repository and PyPI package name availability for `LocalColab` / `localcolab` immediately before publication (Spec Section 17.8).
- [ ] Confirm `CHANGELOG.md`, `pyproject.toml` version, and `src/localcolab/__init__.py` `__version__` match.

## 6. Owner Approval Gate (Mandatory)

- [ ] **Obtain explicit owner approval** before creating a public repository, tagging a release, pushing to a remote, reserving a PyPI package name, publishing packages, or uploading release artifacts (Spec Section 0 Rule 7).
