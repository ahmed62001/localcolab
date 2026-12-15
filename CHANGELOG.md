# Changelog

All notable changes to LocalColab will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-12-15

### Fixed

- **Isolated tool-environment `colab` CLI discovery (`colab_cli_missing`):**
  - Updated `ColabCliAdapter._resolve_binary()` in `src/localcolab/colab_cli.py` to fall back to checking for an executable `colab` binary next to `sys.executable` and next to the running `localcolab` entry point when `colab` is not on `PATH` (as occurs with `uv tool install` and `pipx install` isolated virtual environments).
  - Updated `install.sh` to verify `colab` resolves on `PATH` or beside the installed `localcolab` binary after installation.

## [1.0.0] - 2026-12-13

### Added

- **Phase 1 — CLI Skeleton & Official `google-colab-cli` Integration:**
  - `localcolab` Typer CLI (`run`, `status`, `logs`, `restart`, `stop`, `cache`) with `requires-python >= 3.12` and `google-colab-cli >= 0.8.1`.
  - Sole `colab` adapter (`colab_cli.py`) supporting `--auth oauth2|adc`, provisioning, execution, file transfer, status, SSH proxy mode, and session stop (`shell=False`).
  - XDG-compliant configuration (`0o700` dirs), `FileLock`-protected atomic non-secret session state (`0o600`, `extra="forbid"`), secret-redacting rotating logs, and structured 5-field error reporting (`errors.py`).
- **Phase 2 — Agent, Pinned Build & Local Cache:**
  - Deterministic version-matched Agent `.pyz` packaging (`agent_bundle.py`) with pre-execution SHA-256, `agent_version`, and `protocol_version` verification.
  - Ephemeral pinned-TLS HTTPS Agent control/transfer endpoint over private SSH loopback forwarding (`ssh_forward.py`), plus in-Colab compilation of pinned `llama.cpp` (`v1.1.1`, commit `1579b02545274244eb159d204218d8dfab37baf0`).
  - Local build cache (`cache.py`) with 7-point integrity and compatibility checks, tar member safety validation, and optional Google Drive upload (`--skip` / explicit `--yes` confirmation + post-transfer SHA-256 verification).
- **Phase 3 — Model Selection, Download & Serving:**
  - Structured Hugging Face GGUF parser (`huggingface.py`) supporting repo IDs, repo/tree/file URLs, URL-encoded revisions, split GGUF completeness checks, `mmproj` pairing, and secret-safe `--hf-token-env` handling.
  - Automatic GPU tier planning & fallback (`T4 -> L4 -> A100 -> H100 -> G4`) and deterministic quant/context/KV-cache/parallelism selection (`quant_selection.py`, largest feasible context with parallelism reducing before context).
  - In-Colab streaming model download (`agent/download_model.py`) and `llama-server` lifecycle (`agent/serving.py`) with bounded OOM recovery and non-blocking tool-calling probes.
- **Phase 4 — Private Loopback API Gateway & Readiness:**
  - Dedicated `InferenceTunnel` and loopback-only (`127.0.0.1` / `::1`) OpenAI-compatible HTTP gateway (`gateway.py`) with fresh per-session Bearer API keys, `Authorization` stripping, bounded FIFO queue (`max_queue_size = 16`), admission cap (`4 req/s`), and incremental unbuffered SSE streaming.
  - 6-check readiness gate (`readiness.py`) verifying auth rejection, `/v1/models`, chat completion, tool calling, response speed, and streaming.
- **Phase 5 — Monitoring, Logs, Restart, Stop, Installer & Documentation:**
  - Pinned GitHub release direct in-Colab HTTPS build download path (`--build-transfer auto|github-release|ssh-upload`) with SHA-256, byte-size, and 7-point verification and explicit path reporting (no silent switching).
  - Hardened SSH forwarder cleanup (`PR_SET_PDEATHSIG`, exact PGID termination, `atexit`), runtime telemetry persistence (`telemetry.json`), in-Colab metrics (`agent/metrics.py`), full `localcolab status` reporting with explicit `measured` / `estimated` / `unavailable` labels, and periodic idle warnings without automatic stop.
  - Multi-source redacted chronological logs (`localcolab logs` across `[cli]`, `[agent]`, `[llama-server]` with `--source` and `--follow`), quick `localcolab restart` with diff reporting, and immediate `localcolab stop` with local/remote cleanup verification.
  - Transparent Linux one-command installer (`install.sh`) supporting isolated `uv` and `pipx` installs, plus full documentation (`README.md`, `docs/{architecture,security,troubleshooting,development,release-checklist}.md`).
