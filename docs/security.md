# LocalColab Security Model

LocalColab is designed around least privilege, private loopback-only networking, strict secret hygiene, and deterministic process and artifact verification.

## 1. Threat Model

| Asset / Surface | Threat | Mitigation in LocalColab |
| --- | --- | --- |
| Local inference API | Unauthorized local or remote network clients invoking the model | Gateway binds strictly to `127.0.0.1` / `::1`; requires a fresh per-session random Bearer API key; rate/queue caps (`4 req/s`, queue max `16`). |
| Colab runtime control channel | Unauthorized control requests or MITM on control traffic | Agent HTTPS server binds to Colab runtime `127.0.0.1`, uses an ephemeral per-session TLS certificate pinned by the CLI, and requires `X-LocalColab-Control-Secret`. |
| Google account credentials | Exposure of Google passwords, OAuth tokens, or cookies | Official `google-colab-cli` handles Google OAuth2/ADC exclusively; LocalColab never requests, collects, stores, or transmits Google passwords or browser cookies. |
| Hugging Face tokens | Leakage via logs, CLI args, URLs, or persisted state | Read only from `--hf-token-env <ENV>`, registered in `SecretRegistry`, transmitted only via HTTPS `Authorization: Bearer` headers and authenticated loopback HTTPS control payload; never persisted or logged. |
| Compiled `llama.cpp` archives | Tampered downloads, path traversal, symlink attacks, or ABI mismatch | Pinned `llama.cpp` revision (`v1.1.1`), pinned GitHub release SHA-256 + byte-size verification, 7-point cache verification, tar member safety inspection (rejects `..`, absolute paths, symlinks, hardlinks, FIFOs, device nodes), and remote smoke test. |
| Bundled Agent `.pyz` | Running stale or tampered Agent code in Colab | Deterministic `.pyz` packaging; remote SHA-256, `agent_version`, and `protocol_version` are verified inside Colab **before** executing Agent code. |
| Local host files & logs | Other local users reading session metadata, cache, or logs | XDG directories created with `0o700`; state, telemetry, cache metadata, and log files written atomically with `0o600`; `SecretRegistry` + regex redaction applied to all logs and errors. |
| Child SSH processes | Orphaned SSH tunnels or killing unrelated processes | `shell=False` with argument arrays, `start_new_session=True`, Linux `PR_SET_PDEATHSIG`, exact PGID/PID termination, and `atexit` cleanup; broad process-name killers are forbidden. |

## 2. Secret Lifecycle & Redaction

LocalColab classifies five categories as secrets (Spec Section 11.1):

1. **Per-session API key** — Generated with `secrets.token_urlsafe(32)` (`generate_api_key()` in `src/localcolab/protocol.py`), displayed once to stdout at session startup, registered in `SecretRegistry`, held only in memory for the running gateway, and never written to `active_session.json`, `telemetry.json`, or logs.
2. **Per-session Agent control secret** — Generated with `secrets.token_urlsafe(32)` (`generate_control_secret()`), passed to the Agent via environment (`LOCALCOLAB_CONTROL_SECRET`) and `X-LocalColab-Control-Secret` header over pinned loopback TLS, registered in `SecretRegistry`, and discarded on shutdown.
3. **Hugging Face token** — Optional; read only from the environment variable named by `--hf-token-env`, registered in `SecretRegistry`, sent to Hugging Face strictly in `Authorization: Bearer` headers (never embedded in URLs or `llama-server` CLI args), and never saved to disk.
4. **Google authentication material** — Managed exclusively by `google-colab-cli` (`oauth2` OS keyring or `adc`).
5. **SSH private keys** — Managed by user's OpenSSH configuration (`~/.ssh/id_ed25519` or `id_ecdsa`); LocalColab never reads or copies private key material.

### Defense-in-Depth Redaction (`src/localcolab/logging.py`)

- `SecretRegistry` tracks dynamic runtime secrets longest-first.
- `SecretRedactingFilter` scrubs log messages, formatted arguments, exception tracebacks, and stack info before writing to `localcolab.log` or `remote.log`.
- `redact_secrets()` masks `Authorization: Bearer ...`, `X-LocalColab-Control-Secret`, `colab-runtime-proxy-token`, `X-Colab-Ssh-Pubkey`, known token formats, and sensitive key/value fields (`api_key`, `token`, `secret`, `password`, `authorization`).
- `read_redacted_logs()` / `read_combined_redacted_logs()` / `follow_redacted_logs()` re-apply `redact_secrets()` at read time.
- `SessionRecord` and all shared Pydantic models set `model_config = ConfigDict(extra="forbid")` so secret fields cannot be accidentally persisted.

## 3. Loopback-Only Network Posture

- **Local API gateway (`src/localcolab/gateway.py`):** `_validate_loopback_host` permits only `127.0.0.1` or `::1`. Non-loopback bind hosts raise `InvalidInputError`. `LocalApiGateway` also strips inbound `Authorization` and hop-by-hop headers before proxying upstream.
- **Private SSH forwarding (`src/localcolab/ssh_forward.py`):** Uses `ssh -N -L 127.0.0.1:<local>:127.0.0.1:<remote>` with `ExitOnForwardFailure=yes` and `ProxyCommand=colab ssh --proxy-mode ...` (isolating local SSH config via `-F /dev/null`, disabling `ClearAllForwardings`, `GatewayPorts`, `ForwardAgent`, and `PermitLocalCommand`).
  - **Accepted risk (`StrictHostKeyChecking=no`, `UserKnownHostsFile=/dev/null`):** Ephemeral Colab VMs regenerate SSH host keys on every runtime allocation, and `colab ssh --proxy-mode` already traverses Google-authenticated TLS/WSS transport; the Agent control channel additionally pins a per-session ephemeral TLS certificate (`server_cert_pem`).
- **In-Colab Agent (`src/localcolab/agent/transfer_server.py`):** `AgentHttpsServer` binds strictly to `127.0.0.1` inside the Colab runtime with an ephemeral self-signed SAN cert (`127.0.0.1`).
- **In-Colab `llama-server` (`src/localcolab/agent/serving.py`):** Enforces loopback-only `--host` (`127.0.0.1` or `::1`).

## 4. Process Execution Safety

- **Zero `shell=True`:** Every subprocess call in `colab_cli.py`, `ssh_forward.py`, and `agent/` passes explicit `argv` lists with `shell=False`.
- **Input validation:** `validate_build_id()` enforces `^[A-Za-z0-9._-]+$`; `_validate_archive_filename()` rejects path separators and `.` / `..`; Hugging Face parsing uses `urllib.parse` rather than fragile string splitting.
- **Exact PID & process-group lifecycle:** `SshLoopbackForwarder` spawns `ssh` with `start_new_session=True` and Linux `PR_SET_PDEATHSIG` (`SIGTERM` on parent exit), records the exact PID/PGID, cleans up via `os.killpg` and `atexit`, and reports any unconfirmed residual PIDs in `StopResult` without ever invoking broad pattern-based process killers.

## 5. Supply Chain Pinning & Artifact Verification

- **Pinned `llama.cpp` revision:** `https://github.com/ggml-org/llama.cpp.git` tag `v1.1.1`, commit `1579b02545274244eb159d204218d8dfab37baf0`.
- **Pinned GitHub release artifacts (`PINNED_BUILD_RELEASES` in `src/localcolab/protocol.py`):**
  - **Tesla T4 (`sm75`):**
    - `build_id`: `llama-v1.1.1-sm75-cuda13.0-1579b025`
    - `url`: `https://github.com/ahmed62001/localcolab-builds/releases/download/llama-v1.1.1-sm75-cuda13.0-1579b025/llama-v1.1.1-sm75-cuda13.0-1579b025.tar.gz`
    - `archive_sha256`: `c93c58b8a8f2c0efd3b2f06e331c57546daaf303860741a6ebf483775b6a35d5`
    - `archive_size_bytes`: `188585240`
    - `binary_sha256`: `c7897f950e0f671159928b0ccf849b750d93b30e017cfe1fdcf7d9d82d5d1ede`
    - `profile`: Tesla T4, Compute Capability `7.5`, CUDA arch `75`, CUDA `13.0`, Driver `580.82.07`, glibc `2.39`.
  - **Tesla L4 (`sm89`, cross-compiled; not yet live-tested on a real L4 GPU runtime):**
    - `build_id`: `llama-v1.1.1-sm89-cuda13.0-1579b025`
    - `url`: `https://github.com/ahmed62001/localcolab-builds/releases/download/llama-v1.1.1-sm89-cuda13.0-1579b025/llama-v1.1.1-sm89-cuda13.0-1579b025.tar.gz`
    - `archive_sha256`: `d04e28a9d6d08e5fa3b1ed1e727273c91d18d5608621b1cbb339009f90f61bef`
    - `archive_size_bytes`: `179289957`
    - `binary_sha256`: `c7897f950e0f671159928b0ccf849b750d93b30e017cfe1fdcf7d9d82d5d1ede`
    - `profile`: Tesla L4, Compute Capability `8.9`, CUDA arch `89`, CUDA `13.0`, Driver `none-cpu-cross-compile`, glibc `2.39`.
- **Agent pre-execution check (`src/localcolab/agent_bundle.py`):** Before running the uploaded `.pyz`, LocalColab verifies SHA-256 via `hmac.compare_digest`, `agent_version`, and `protocol_version`. On mismatch, the remote file is removed and startup aborts (`AgentMismatchError`).
- **7-point cache verification (`src/localcolab/cache.py`):** Verifies `build_profile_version`, `llama_cpp_commit`, archive SHA-256 & byte size, tar safety + `bin/llama-server` SHA-256, GPU compute capability / CUDA / glibc compatibility, required shared libraries, and remote smoke-test execution (`smoke_test_passed`).
- **Installer (`install.sh`):** Inspectable Bash script using `uv` or `pipx`; never executes remote `curl | sh` scripts and never modifies `~/.bashrc` or system files.

## 6. Explicitly Forbidden Features (v1)

Per Spec Section 16, LocalColab v1 strictly prohibits:

- Public API URLs, non-loopback listeners, or public tunnel/relay services.
- Browser automation, manual notebook/bootstrap fallback, or Google password/cookie extraction.
- Colab account/quota/limit bypassing or abusive keepalive mechanisms.
- Automatic shutdown of idle sessions (idle warnings are emitted instead).
- Multi-model serving, local model caching between sessions, or requiring Google Drive.
