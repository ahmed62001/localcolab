# Changelog

All notable changes to LocalColab will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.1] - 2026-12-16

### Fixed & Improved

- **TUI quit guard while mutating commands are in flight (`src/localcolab/tui.py`):**
  - Routed all TUI quit paths (`Ctrl+Q`, `exit`, `quit`, panel `exit | quit`, and small-terminal quit/switch buttons) through `_request_exit()`, opening a confirmation modal naming any in-flight mutating command (`run`, `restart`, `stop`, `login`, `logout`, `update`, `cache delete`, `cache upload-drive`) instead of terminating a worker mid-provision or mid-update.
  - Displays half-updated installation warnings for `update`, compute-unit consumption warnings and active session ID/name/status for Colab operations, and the `localcolab status` / `localcolab stop` remedy before leaving.
- **Local-only header and status refresh (`src/localcolab/tui.py`):**
  - `refresh_status()` and `_format_header_text()` read strictly from local `SessionStore.get_active()` and local auth metadata, never polling the `colab` CLI, network, or OAuth on a timer.
- **TUI workers, explicit output sink, inert rendering, and cooperative cancellation (`src/localcolab/tui.py`, `src/localcolab/cli.py`):**
  - Long-running commands run inside Textual background workers with an explicit `TuiOutputSink` (`_TuiLineStream(io.StringIO)` and `emit=` callbacks on CLI helpers; zero global `redirect_stdout`/`redirect_stderr` or real-terminal prints while active, `login` suspend excepted), enforcing one mutating command at a time.
  - Renders model/log output as inert `rich.text.Text` plain text with ANSI/control characters (including `U+2028`/`U+2029`) stripped, adds `ConfirmActionModal` for `stop`/`restart`/`cache delete`, emits an exit-and-relaunch notice after successful `update`, cleans up cancelled `run` sessions automatically on `Ctrl+C`, and respects `NO_COLOR` and `TERM=dumb`.

## [1.3.0] - 2026-12-16

### Added

- **Full-screen Textual TUI (`src/localcolab/tui.py`):**
  - Replaced the default interactive TTY experience (`localcolab` with no subcommand, or `localcolab tui`) with a Textual TUI (`LocalColabTuiApp`) backed by the new `textual` runtime dependency (`>=8.0.0,<9.0.0`).
  - Live header bar showing LocalColab version, configured auth mode/safe account summary, and live session status (`none` / `provisioned` / `running`, model, GPU, and `Base URL` when ready), plus an in-TUI warning banner with `status`/`stop` remedy when a stale or `provisioned` session exists.
  - Always-visible `"Available commands"` left panel listing all 14 commands (`help`, `login`, `logout`, `status`, `run <model> [opts]`, `logs [opts]`, `chat [message]`, `restart`, `stop`, `cache <subcommand>`, `doctor`, `update`, `clear`, `exit | quit`) with mouse/keyboard selection that executes direct commands (`status`, `doctor`, `login`, `logout`, `restart`, `update`), prompts confirmation for `stop`, opens `F1` help, or pre-fills the input line for commands taking arguments (`run`, `logs`, `chat`, `cache`).
  - Scrollable output/log area rendering command results, errors, and non-ANSI v1.2.0 staged run progress (`StageProgressReporter`) with live elapsed time, plus an input bar with in-memory-only command history (never persisted to disk and never storing secrets) and command-name completion.
  - Footer key bindings (`Ctrl+C` interrupt running command without stopping Colab, `Ctrl+Q` quit TUI without stopping Colab, `Tab` switch panel focus, `F1` help overlay).
  - Clean `App.suspend()` around official `colab usage` OAuth2 `login`, `logout` refusal while a session is active/provisioned until `stop`, and small-terminal fallback (`< 80x20`) offering the plain shell (`localcolab shell --plain`).
  - Kept `localcolab shell` / `localcolab shell --plain` as the plain line-oriented fallback and preserved all existing one-shot CLI commands and non-TTY help behavior.

## [1.2.1] - 2026-12-16

### Added & Fixed

- **In-shell Google `login` / `logout` commands (`src/localcolab/colab_cli.py`, `src/localcolab/shell.py`):**
  - Added `login` and `logout` commands inside the interactive shell and auth mode display in the startup banner (`Auth: <mode>`).
  - Under `--auth oauth2`, `login` invokes the discovered `colab` binary with `usage` inheriting `stdin`/`stdout`/`stderr` so the official OAuth URL and authorization code paste work without capturing or logging codes or tokens (pointing to `logout` first when switching Google accounts).
  - `logout` invokes `colab logout`, and refuses while a Colab session is active or provisioned until `stop` (preventing loss of cached runtime proxy tokens needed to release the active runtime).
  - Under `--auth adc`, `login` and `logout` print `gcloud auth application-default login` / `revoke` guidance without claiming `colab logout` switches `gcloud` accounts or invoking `colab auth`.

## [1.2.0] - 2026-12-15

### Added

- **Interactive shell (`localcolab` / `localcolab shell`):**
  - Added `src/localcolab/shell.py` (`InteractiveShell`) launched automatically when `localcolab` is invoked with no subcommand on an interactive TTY or explicitly via `localcolab shell` (non-TTY no-args still prints help and exits 0), carrying `--auth`, `--verbose`, and `--colab-config`.
  - Startup banner shows version, configured auth mode (and safe account identifier if exposed), one-line session summary or `"no active session"`, and warns on stale/`provisioned` sessions with the `status`/`stop` remedy.
  - Uses `shlex` parsing, `localcolab> ` prompt, in-memory-only `readline` history (never written to disk), thin wrappers over existing CLI commands (`help`, `login`, `logout`, `status`, `run`, `logs`, `chat`, `restart`, `stop`, `cache`, `doctor`, `update`, `clear`, `exit`/`quit`/EOF), interactive `colab usage` OAuth2 sign-in / `colab logout` sign-out (refusing `logout` while a session is active until `stop`, and printing `gcloud` ADC guidance under `--auth adc`), and `Ctrl+C` interruption handling (returning to prompt on `logs --follow`, cleaning up or warning with session ID + `stop` remedy on interrupted `run`, never stopping active sessions on shell exit).
- **Staged run progress display (`src/localcolab/progress.py`):**
  - Added `StageProgressReporter` covering all 9 run/restart stages (`resolving model`, `provisioning runtime`, `deploying agent`, `downloading build`, `downloading model`, `starting llama-server`, `opening tunnels`, `readiness checks`, `ready`) with live elapsed timer, TTY spinner / percentage + byte progress bar, and plain non-TTY/verbose output with zero ANSI escapes.
- **Model precheck before provisioning (`--skip-model-check`, `--yes`):**
  - Validates Hugging Face metadata before any Colab runtime is provisioned: rejects image-generation and other non-LLM repositories (while allowing vision-language LLMs), reports clear VRAM no-fit errors with model size, target GPU VRAM, and quantization/GPU suggestions, requires explicit confirmation (`--yes` or TTY confirm) for borderline VRAM fits, and provides `--skip-model-check` for offline/metadata bypass.
- **Environment diagnostics (`localcolab doctor`):**
  - Added `src/localcolab/doctor.py` checking LocalColab version/location, `colab` discovery and `>= 0.8.1`, OpenSSH `ssh` and `ed25519`/`ecdsa` keys (failing with reason on RSA-only keys), `0o700` state directory permissions, stale/`provisioned` session warnings (`status`/`stop` remedy), and build cache summary without provisioning or printing secrets.
- **Explicit self-update (`localcolab update`):**
  - Added `src/localcolab/updater.py` detecting `uv tool`, `pipx`, `pip/venv`, system Python (PEP 668), or unknown installs; executes forced reinstall from GitHub for `uv tool` / `pipx` and prints exact manual instructions (with PEP 668 warning, never `--break-system-packages`) for `pip`/system/unknown installs.

### Fixed

- **SSH loopback tunnel reliability (`src/localcolab/ssh_forward.py`, `src/localcolab/serve_orchestrator.py`):**
  - Replaced `_open_live_agent_session`'s raw TCP wait with `establish_loopback_tunnel(...)` featuring premature-exit detection, bounded retry/backoff, automatic free local port fallback on collision (when auto-allocated), bounded endpoint probing, stderr preservation across `stop()`, secret redaction, and step-classified `SshForwardError` diagnostics (`connect`, `auth`, `forward`, `probe`) with full automatic runtime cleanup on failure.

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
