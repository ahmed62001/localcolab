# LocalColab

> **Disclaimer:** LocalColab is an independent open-source project and is **not** an official Google product, nor is it affiliated with or endorsed by Google. LocalColab does **not** claim public API access, does **not** guarantee Google Colab GPU availability or compute quota, and does **not** guarantee compliance with Google Colab Terms of Service. Google Colab compute-unit consumption and any associated quota or billing usage are solely the user's responsibility. It is intended solely for your own personal interactive sessions; review the current Google Colab Terms of Service and FAQ before use.

LocalColab is a Linux command-line tool that uses Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) to provision a Colab GPU runtime, run `llama.cpp` (`llama-server`) for a Hugging Face GGUF model, and expose an OpenAI-compatible API **strictly on your local loopback interface** (`127.0.0.1` or `::1`) over private SSH local port forwarding.

## Architecture Overview

```text
User / Local OpenAI Client
  |  http://127.0.0.1:<port>/v1  (Bearer per-session API key)
  v
LocalColab CLI & Local API Gateway (127.0.0.1 only)
  |-- Preflight HF GGUF & quant discovery + automatic GPU planning
  |-- Official google-colab-cli (`colab`) for auth, provisioning, exec, stop
  |-- Bounded FIFO queue (max 16) + admission cap (4 req/s) + unbuffered SSE
  |-- Telemetry persistence, idle warnings, redacted multi-source logs
  |
  v  Private SSH local port forwarding (`colab ssh --proxy-mode`, loopback only)
Google Colab Runtime
  |-- Verified LocalColab Agent (.pyz, SHA-256 & version checked before exec)
  |-- Build acquisition (explicitly reported, never silently switched):
  |     1. Pinned GitHub Release HTTPS download inside Colab (SHA-256 verified)
  |     2. Local cache SSH loopback upload fallback, or first-use build in Colab
  |-- GGUF model download inside Colab (never cached locally)
  |-- `llama-server` on runtime loopback (127.0.0.1:8081) + OOM recovery
```

### Build Transfer Paths

LocalColab supports two verified `llama.cpp` build transfer paths (controlled by `--build-transfer`):

1. **Pinned GitHub Release direct HTTPS download (`github-release`, preferred in `auto` when a pinned release matches the runtime profile):** The in-Colab Agent downloads the prebuilt release archive directly over HTTPS inside Colab, verifies the archive SHA-256, archive byte size, `llama-server` binary SHA-256, and compatibility checks before execution.
2. **Local cache SSH loopback upload / in-Colab build (`ssh-upload`, fallback in `auto` when no pinned release matches):** LocalColab verifies and uploads a compatible locally cached build over the private SSH loopback HTTPS channel, or compiles pinned `llama.cpp` (`v1.1.1`) inside Colab on first use and saves it to the local cache (`~/.cache/localcolab`).

The active transfer path is always reported explicitly and never silently switched mid-flight.

## Security Model Summary

- **Loopback-only network posture:** The local API gateway (`127.0.0.1` / `::1`), the in-Colab Agent control endpoint (`127.0.0.1`), and `llama-server` (`127.0.0.1:8081`) bind strictly to loopback interfaces. No public URLs or public relays are used.
- **Per-session cryptographic credentials:** Every session generates a fresh random API key (displayed once at startup, never persisted to session state or logs) and a fresh per-session Agent control secret (`X-LocalColab-Control-Secret`) over pinned ephemeral TLS.
- **Official authentication only:** Google authentication is delegated exclusively to official `google-colab-cli` (`oauth2` or `adc`). LocalColab never asks for or stores Google passwords or browser cookies.
- **Secret redaction & safe subprocesses:** All subprocess invocations use `shell=False` with argument arrays and exact child PID/process-group tracking (`PR_SET_PDEATHSIG` on Linux). Logs and error messages redact authorization headers, API keys, control secrets, and Hugging Face tokens.
- **Supply chain & artifact verification:** Dependencies, `llama.cpp` revision (`v1.1.1`, commit `1579b02545274244eb159d204218d8dfab37baf0`), and pinned release hashes are verified; the bundled Agent `.pyz` is SHA-256 and version-checked before execution.

See [Security Documentation](docs/security.md) for the full threat model and controls.

## Requirements

- **Operating System:** Linux (v1 target platform)
- **Python:** `>= 3.12` (required by `google-colab-cli >= 0.8.1`)
- **`google-colab-cli`:** `>= 0.8.1` (declared as a package dependency and installed automatically inside the isolated tool environment)
- **OpenSSH (`ssh`)** with an `ed25519` or `ecdsa` key pair (Colab rejects `ssh-rsa` keys)
- **Tool installer:** `uv` (recommended) or `pipx`
- **Google account with Colab access** and Google Colab Terms of Service accepted at `https://colab.research.google.com/`

## Installation

### Option 1: One-Command Installer (`install.sh`)

Clone the repository, inspect the script first, dry-run it, and install into an isolated tool environment without modifying shell profile files (`~/.bashrc`) or running as root:

```bash
git clone https://github.com/ahmed62001/localcolab.git
cd localcolab

# Preview planned commands without changing anything
./install.sh --dry-run

# Install using auto-detected backend (prefers uv, falls back to pipx)
./install.sh

# Explicitly select uv or pipx
./install.sh --method uv
./install.sh --method pipx

# Install from the repository URL or an explicit local path
./install.sh --from git+https://github.com/ahmed62001/localcolab.git
```

Run `./install.sh --help` or `./install.sh --version` to inspect all installer options.

### Option 2: Manual Installation (`uv` or `pipx`)

Using `uv` (recommended):

```bash
uv tool install --force --python ">=3.12" git+https://github.com/ahmed62001/localcolab.git
```

Or using `pipx` (verify `python3 --version` is `>= 3.12` first):

```bash
pipx install --force git+https://github.com/ahmed62001/localcolab.git
```

Verify installation:

```bash
localcolab --version
localcolab --help
```

`google-colab-cli` is declared as a package dependency and installed automatically inside the isolated tool environment.

## CLI Reference

### Global Options

Global options are passed before the subcommand (or before entering the interactive TUI or shell):

```bash
localcolab [--version] [--verbose | --debug] [--auth oauth2|adc] [--colab-config PATH] [command]
```

### Interactive TUI (`localcolab` / `localcolab tui`)

Running `localcolab` with no subcommand in an interactive terminal (or running `localcolab tui` explicitly) opens the full-screen Textual TUI:

- **Live header bar & stale-session banner:** Displays the LocalColab version, configured auth mode (and safe account identifier if exposed), and live session status (`none`, `provisioned`, or `running` with model, GPU, and `Base URL`), plus a warning banner with the `status`/`stop` remedy when a stale or `provisioned` session may still hold a Colab runtime.
- **Always-visible `"Available commands"` panel:** Lists all 14 commands (`help`, `login`, `logout`, `status`, `run <model> [opts]`, `logs [opts]`, `chat [message]`, `restart`, `stop`, `cache <subcommand>`, `doctor`, `update`, `clear`, `exit | quit`). Clicking or pressing `Enter` on a command either runs it directly (`status`, `doctor`, `login`, `logout`, `restart`, `update`), opens a confirmation modal (`stop`, `restart`, `cache delete`), clears output (`clear`), opens help (`help`), exits (`exit | quit`), or pre-fills the input line (`run`, `logs`, `chat`, `cache`).
- **Non-blocking workers & inert plain-text output:** Long-running commands (`run`, `restart`, `logs --follow`, `chat`, `update`, `doctor`) run in Textual background workers with an explicit output/progress sink (one mutating command at a time) so the UI stays responsive, and all model/log output is rendered as inert plain text with ANSI/control characters (including `U+2028`/`U+2029`) stripped. After a successful `update`, LocalColab instructs you to exit and relaunch to load the new version.
- **Input & key bindings:** Includes command-name completion, strictly in-memory command history (`Up`/`Down`, never written to disk, and never recording secrets), and footer bindings (`Ctrl+C` cooperatively cancels active commands and cleans up a cancelled `run` session without leaving a silent provisioned runtime, `Ctrl+Q` exits the TUI without stopping an active Colab session, `Tab` switches panel focus, `F1` toggles the help overlay).
- **Auth inside TUI:** `login` cleanly suspends the TUI so official `colab usage` OAuth2 URLs and code paste work on the real terminal, then resumes (`--auth adc` prints `gcloud` ADC guidance without suspending). `logout` runs `colab logout` and refuses while a session is active or provisioned until `stop`.
- **Small-terminal, `NO_COLOR`, `TERM=dumb`, and non-TTY fallback:** Respects `NO_COLOR` and falls back to the plain shell under `TERM=dumb`. Terminals smaller than `80x20` show a clear resize/plain-shell overlay (and recover automatically when resized back). Non-TTY invocations with no subcommand print help and exit `0`.

### Plain Interactive Shell (`localcolab shell` / `localcolab shell --plain`)

Use `localcolab shell --plain` (or `localcolab shell`) for the lightweight line-oriented REPL (`localcolab> `) with in-memory-only command history on small or plain terminals:

- Displays the version, auth mode, session status/stale warning, and supports the same interactive commands (`help`, `login`, `logout`, `status`, `run`, `logs`, `chat`, `restart`, `stop`, `cache`, `doctor`, `update`, `clear`, `exit`/`quit`).
- `Ctrl+C` re-prompts or interrupts `logs --follow`; exiting never stops an active Colab session.

### `localcolab run <model-url>`

Provision a Colab GPU runtime, prepare `llama.cpp`, download the GGUF model inside Colab, start `llama-server`, open the local loopback API gateway, and run 6 readiness checks while displaying live staged progress (TTY spinner/progress bar and elapsed time, or plain stage lines when non-TTY):

```bash
localcolab run bartowski/Llama-3.2-3B-Instruct-GGUF
localcolab run https://huggingface.co/owner/repo --gpu L4 --port 8080
localcolab run owner/gated-repo --hf-token-env HF_TOKEN --build-transfer auto
```

Before provisioning any Colab runtime, `localcolab run` validates Hugging Face metadata to reject image-generation or other non-LLM repositories and checks whether the quantization fits the target GPU VRAM.

Supported flags:

- `--gpu <TIER>`: Explicit GPU override (`T4`, `L4`, `G4`, `A100`, `H100`). When omitted, LocalColab automatically selects the smallest suitable GPU with fallback.
- `--port <PORT>`: Preferred local loopback port on `127.0.0.1` (default: `8080`).
- `--hf-token-env <ENV>`: Name of an environment variable holding a Hugging Face token for gated/private models (never persisted or logged).
- `--build-transfer <auto|github-release|ssh-upload>`: Controls `llama.cpp` build acquisition (`auto` by default).
- `--skip-model-check`: Bypass Hugging Face model type and VRAM preflight validation (useful when local metadata lookup is offline or blocked).
- `--yes` / `-y`: Confirm borderline VRAM fit warnings without prompting.

**Idle warnings without auto-stop:** If a session sits idle past the configured threshold (`LOCALCOLAB_IDLE_WARNING_SECONDS`, default `900s`), LocalColab emits periodic idle warnings reminding you that the Colab runtime may still consume compute units until you run `localcolab stop` (or `Ctrl+C`). LocalColab never automatically stops an idle session in v1.

### `localcolab status`

Display persisted and live runtime monitoring information, explicitly marking each metric as `measured`, `estimated`, or `unavailable`:

- Session state, Colab session/endpoint, requested vs. actual GPU, VRAM total/used
- Model, quantization, context length, parallel target, build ID and build transfer path
- Running/queued/total requests, prompt and generated token counts, generation speed, request latency
- Local Base URL, connection health, Agent & `llama-server` health, last activity, idle duration, and recent warnings/errors

### `localcolab logs`

Display redacted chronological logs across local CLI (`[cli]`), in-Colab Agent (`[agent]`), and `llama-server` (`[llama-server]`):

```bash
localcolab logs
localcolab logs --lines 200
localcolab logs --source agent --follow
```

### `localcolab restart`

Quick-restart the active or most recent session using preserved non-secret settings, reusing a verified build where compatible, generating a fresh per-session API key, and reporting any GPU, quantization, context, or parallelism differences if the new Colab runtime differs.

### `localcolab stop`

Immediately close the local API gateway and SSH tunnel, attempt best-effort remote `llama-server` and Agent shutdown, release the Colab runtime via official `colab stop -s <name>`, verify local process cleanup, and clear active session state only after confirmed remote release (otherwise reporting the exact next action).

### `localcolab cache`

Manage locally cached `llama.cpp` builds:

```bash
localcolab cache list [--verbose]
localcolab cache verify [BUILD_ID]
localcolab cache delete <BUILD_ID>
localcolab cache upload-drive [BUILD_ID] [--skip | --yes]
```

Google Drive is strictly optional and never required for normal operation. Note that standalone `localcolab cache upload-drive` is not wired to an active Colab Agent tunnel and raises `DriveUploadError` (it requires an active Agent-connected session, or pass `--skip`).

### `localcolab doctor`

Verify your local setup without provisioning any Colab runtime or printing secrets: checks LocalColab version/location, `colab` discovery and `>= 0.8.1`, OpenSSH `ssh` and `ed25519`/`ecdsa` keys (failing on RSA-only setups), secure `0o700` state directory permissions, stale/`provisioned` sessions, and cached builds.

### `localcolab update`

Explicitly update LocalColab from GitHub when installed via `uv tool` or `pipx`, or print exact manual update commands (including PEP 668 externally-managed Python guidance on Debian/Kali) for virtualenv, system, or unknown installations without modifying anything automatically.

## Known Limitations

- **Linux only (v1):** Tested and supported on Linux; Windows is unsupported.
- **Single active session & single model:** One model per Colab session and one active LocalColab session per local state directory.
- **No between-session model caching:** GGUF models are downloaded inside Colab for each session and are not cached on your local machine.
- **Colab limits, GPU availability & compute-unit consumption:** GPU allocation, session timeouts, and quotas depend entirely on your Google Colab account and backend availability. All Colab compute-unit consumption incurred by running sessions (including idle sessions before you run `localcolab stop`) is solely the user's responsibility.
- **SSH key requirement:** Google Colab rejects `ssh-rsa` keys; use `ed25519` or `ecdsa`.
- **Tool calling:** Tool calling is probed during readiness; unsupported model templates emit a warning without blocking basic chat completions.
- **Tesla L4 runtime verification:** The pinned cross-compiled `sm89` release (`llama-v1.1.1-sm89-cuda13.0-1579b025`) is pinned and verified (archive/binary SHA-256 and metadata), but has not yet been live-tested on a real Tesla L4 GPU runtime.

## Quick Troubleshooting Pointers

- **OAuth / keyring errors:** Re-authenticate via `colab logout` and re-run, or switch to `--auth adc` after `gcloud auth application-default login`.
- **SSH tunnel failure (`Permission denied` / key rejected):** Generate an `ed25519` key (`ssh-keygen -t ed25519`) and avoid `ssh-rsa`.
- **Unconfirmed runtime stop:** Run `colab sessions` and `colab stop -s <session_name>` manually to confirm compute release.

See [Troubleshooting Guide](docs/troubleshooting.md) for full error diagnosis and recovery steps.

## Documentation

- [Architecture](docs/architecture.md)
- [Security](docs/security.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Development](docs/development.md)
- [Release Checklist](docs/release-checklist.md)
- [Official `google-colab-cli` Verification Record](docs/colab-cli-verification.md)
- [Changelog](CHANGELOG.md)

## Personal Interactive Use & Terms Notice

LocalColab is intended strictly for your own personal interactive sessions. Do not use it to sell access, share sessions with third parties, operate a public inference service, bypass Colab quotas/restrictions, or run abusive keepalive loops. LocalColab does **not** guarantee compliance with Google's terms; review the current Google Colab Terms of Service before use.

## License

LocalColab is licensed under the [MIT License](LICENSE). Dependency licenses remain governed by their own terms.
