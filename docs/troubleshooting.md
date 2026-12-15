# LocalColab Troubleshooting Guide

Every LocalColab error displays five structured fields (Spec Section 12): a plain-language summary, technical cause, recovery attempted, concrete suggested fix, and whether a Colab runtime may still be active. Add `--verbose` before the subcommand (e.g. `localcolab --verbose run ...`) to see full tracebacks during debugging.

## 1. Official `google-colab-cli` & Authentication Errors

### `colab_cli_missing` / `colab_cli_incompatible`
- **Symptom:** `Official google-colab-cli (colab) was not found` or incompatible version `< 0.8.1`.
- **Diagnosis:** The `colab` binary is missing from the tool environment or an outdated version is shadowed earlier in `PATH`.
- **Fix:** Reinstall LocalColab with `./install.sh` (or `uv tool install --force --python ">=3.12" ...`), or check `which -a colab` and `colab version`.

### `auth_failure` (OAuth2, Keyring, or ADC)
- **Symptom:** OAuth2 prompt fails in non-interactive mode, token refresh fails, or Linux SecretService keyring is locked.
- **Fix:**
  1. Run `colab logout` and trigger a fresh interactive sign-in (or run `colab new` once interactively to unlock/authorize).
  2. Ensure your Linux SecretService keyring is unlocked, or switch to Application Default Credentials:
     ```bash
     gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
     localcolab --auth adc run <model-url>
     ```

## 2. Provisioning, GPU, and Quota Errors

### `gpu_unavailable` / `quota_limit` / `provisioning_failure`
- **Symptom:** `Allocation refused (precondition failed)`, `Backend rejected accelerator`, `Backend returned HTTP 502/503/504`, or `Allocation request timed out`.
- **Diagnosis & Fix:**
  - **First-time HTTP 502/503/504:** Open `https://colab.research.google.com/` in a browser with your Google account and accept the Colab Terms of Service.
  - **Explicit `--gpu` unentitled or unavailable:** Omit `--gpu` so LocalColab automatically selects a compatible GPU with fallback, or pick an entitled tier (`T4`, `L4`, `G4`, `A100`, `H100`).
  - **Too many active sessions / quota limit:** Run `colab sessions` to inspect existing runtimes, stop unused ones with `colab stop -s <name>`, or wait for quota/capacity recovery.
  - **Provisioning timeout:** Check `colab sessions` to see if the backend still created the runtime after the client HTTP timeout, and release it with `colab stop -s <name>` if unused.

## 3. SSH Forwarding & Key Errors

### `ssh_forward_failure` (`ed25519` / `ecdsa` key requirement)
- **Symptom:** SSH tunnel exits immediately with `Permission denied (publickey)` or `ExitOnForwardFailure` failure.
- **Cause:** Google Colab servers **reject `ssh-rsa` keys** and limit runtimes to at most 5 concurrent SSH sessions (`HTTP 429`).
- **Fix:**
  1. Generate an `ed25519` key if you do not have one:
     ```bash
     ssh-keygen -t ed25519
     ```
  2. Verify `ssh -V` is installed and `~/.ssh/id_ed25519` (or `id_ecdsa`) has `0o600` permissions.
  3. If 5 stale SSH sessions accumulated on a runtime, stop and restart the session (`localcolab restart`) or use `colab ssh --force -s <session_name> -- true`.

## 4. Agent & Build Transfer Errors

### `agent_mismatch`
- **Symptom:** Remote Agent SHA-256, `agent_version`, or `protocol_version` check fails before execution.
- **Fix:** Reinstall LocalColab (`./install.sh`) so the CLI and bundled `.pyz` match, and re-run `localcolab run`. (LocalColab removes the mismatched remote `.pyz` automatically.)

### GitHub Release Download Failures / Hash Mismatch (`build_failure` / `cache_corrupt` / `network_error`)
- **Symptom:** Pinned GitHub release HTTPS download fails inside Colab (network timeout, HTTP error, byte-size mismatch, archive SHA-256 mismatch, or `llama-server` binary SHA-256 mismatch).
- **Important behavior:** LocalColab **never** ignores a hash mismatch or silently switches transfer paths on verification failure.
- **Fix:**
  - For transient GitHub download connectivity issues inside Colab, retry `localcolab run ...` or explicitly use the SSH upload / in-Colab build path:
    ```bash
    localcolab run <model-url> --build-transfer ssh-upload
    ```
  - If a pinned release hash mismatch persists, stop and verify the pinned release integrity before proceeding (see [Security Model](security.md)).

### `cache_corrupt`
- **Symptom:** Local cached build fails the 7-point verification (corrupted `.tar.gz`, tampered `metadata.json`, missing `bin/llama-server`, forbidden tar entry, or incompatible CUDA/glibc/compute capability).
- **Fix:**
  ```bash
  localcolab cache verify
  localcolab cache delete <build_id>
  ```
  Then re-run `localcolab run <model-url>` to download a pinned verified build or compile a fresh build inside Colab.

### `drive_upload_failure`
- **Symptom:** Optional Google Drive upload fails or post-transfer Drive SHA-256 check fails.
- **Fix:** Google Drive is strictly optional. Skip it with `localcolab cache upload-drive --skip` and continue using your local cache.

## 5. Model Discovery, Download, and Gated Models

### `invalid_model_url` / `no_gguf_files` / `incomplete_split_gguf`
- **Symptom:** Invalid Hugging Face input, repository contains no `.gguf` files, or split shards (`-00001-of-0000N.gguf`) are incomplete.
- **Fix:** Pass a valid repo ID (`owner/repo`), repo URL, `tree` subfolder URL, or direct `.gguf` file URL containing complete GGUF shards.

### `gated_model_access`
- **Symptom:** HTTP 401/403 from Hugging Face on a gated or private repository.
- **Fix:**
  1. Accept the model's license terms on Hugging Face in your browser.
  2. Export your Hugging Face read token in an environment variable (never pass the raw token as a CLI value):
     ```bash
     export HF_TOKEN="<your-token>"
     localcolab run <model-url> --hf-token-env HF_TOKEN
     ```

### `download_failure` / `insufficient_resources`
- **Symptom:** Colab disk/RAM/VRAM is insufficient for the model or download verification (`Content-Length`, SHA-256, `GGUF` magic bytes) fails.
- **Fix:** Choose a smaller model/quantization or request a larger GPU (`--gpu L4`, `--gpu A100`, `--gpu H100`, `--gpu G4`).

## 6. OOM Recovery, Server Startup & Readiness

### `no_suitable_quant` / `oom_exhausted` / `server_startup_failure`
- **Symptom:** Preflight finds no quant that fits GPU VRAM at minimum context (`2048`), or `llama-server` still OOMs after bounded recovery (reducing `parallel_slots` `4 -> 2 -> 1`, quantizing KV cache `f16 -> q8_0 -> q4_0` + `flash_attn` + smaller batches, then halving context down to `2048`).
- **Fix:** Run with a larger GPU (`--gpu L4`, `--gpu A100`, `--gpu H100`, `--gpu G4`) or choose a smaller model/quant. Check `localcolab logs --source llama-server` for server diagnostics.

### `api_test_failure`
- **Symptom:** One of the blocking readiness checks (`wrong_api_key_rejected`, `GET /v1/models`, `POST /v1/chat/completions`, or streaming) fails. (Note: `tool_calling` failures emit a warning only and do not block readiness.)
- **Fix:** Inspect `localcolab logs` across `[cli]`, `[agent]`, and `[llama-server]`, then retry `localcolab run`.

## 7. Local Port Conflicts, Disconnects & Cleanup

### `port_unavailable`
- **Symptom:** Preferred local loopback port (default `8080`) is already bound on `127.0.0.1`.
- **Fix:** Pass an available port with `--port <PORT>` (for example `--port 8081`).

### `runtime_disconnect`
- **Symptom:** Local gateway reports `Local API unavailable` / HTTP 503 `upstream_disconnected` after Colab preemption, idle timeout on Google's side, or SSH drop.
- **Fix:**
  - Quick-restart with preserved non-secret settings:
    ```bash
    localcolab restart
    ```
  - Or clean up explicitly:
    ```bash
    localcolab stop
    ```

### `cleanup_failure` (Unconfirmed Cleanup) & Checking for Orphaned Processes
- **Symptom:** `localcolab stop` reports `CLEANUP_UNKNOWN` / `cleanup_failure` because the remote Colab runtime could not be confirmed stopped.
- **Fix:**
  1. Check active backend sessions with the official CLI:
     ```bash
     colab sessions
     ```
  2. Manually stop the specific LocalColab session (never run `colab stop --all` if you have unrelated Colab sessions):
     ```bash
     colab stop -s <colab_session_name>
     ```
  3. Check locally for any orphaned SSH forwarder processes spawned for that session (inspecting exact PIDs without broad process-name killers):
     ```bash
     ps -ef | grep '[c]olab ssh --proxy-mode'
     ```
     If an exact stale PID belonging to your terminated LocalColab session remains, stop only that exact PID with `kill <PID>`.
