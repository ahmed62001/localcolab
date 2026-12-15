# Official `google-colab-cli` Verification Record

Verified against official upstream sources on **2026-12-10**:
- PyPI package metadata: `google-colab-cli` version `0.8.1` (`https://pypi.org/project/google-colab-cli/`)
- GitHub repository: `https://github.com/googlecolab/google-colab-cli`
- Google Colab FAQ / Terms of Service (`https://research.google.com/colaboratory/tos_v6.html`)

## 1. Package, Entrypoint, Python Version, and OS Support

- **Package name:** `google-colab-cli`
- **Verified latest version:** `0.8.1`
- **License:** `Apache-2.0`
- **CLI binary:** `colab` (`colab_cli.cli:main`)
- **Minimum Python version:** `requires-python = ">=3.12"` (LocalColab sets `requires-python = ">=3.12"` accordingly)
- **Supported operating systems:** Linux and macOS (Windows is officially unsupported)

## 2. Global Options (Must Precede Subcommand)

- `--auth {oauth2,adc}` (default: `oauth2`)
- `--config PATH` (custom session metadata JSON file; default: `~/.config/colab-cli/sessions.json`)
- `-c, --client-oauth-config PATH` (default: `~/.colab-cli-oauth-config.json`)
- `--logtostderr`
- `--public-api / --no-public-api` (default: `False`, safe): Does **not** expose any Colab runtime or user endpoint publicly; it only selects Google's authenticated control-plane backend (`https://colaboratory.googleapis.com/v1beta/runtimes`) vs. the legacy Colab tunnel API (`colab.research.google.com/tun/m/...`). Verified in `google-colab-cli 0.8.1` source:
  - `colab_cli/cli.py:88-95`: `public_api: Optional[bool] = None`, `envvar="COLAB_CLI_PUBLIC_API"`, help `"Use the Colab Public API (colaboratory.googleapis.com) instead of the legacy tunnel API."`
  - `colab_cli/common.py:52,85-95`: falls back to `self.settings_store.load().use_public_api` when CLI option is `None`.
  - `colab_cli/state.py:57`: `Settings.use_public_api: bool = False`.
  - `colab_cli/client.py:50,57,244,249,252,365-377`: `Client(..., use_public_api: bool = False)`, `public_api = "https://colaboratory.googleapis.com"`, switches control-plane calls between `_list_assignments_public` and `_list_assignments_tunnel`.

## 3. Supported Commands and Flags

| Operation | Official Command | Notes |
| --- | --- | --- |
| Version | `colab version` | Prints `Version: <semver>`; suppresses update banner |
| Provision | `colab new [-s NAME] [--gpu GPU] [--high-mem]` | Outputs `[colab] Creating session '<name>'...` and `[colab] Session READY.` |
| List backend sessions | `colab sessions` | Outputs `[name] endpoint \| Hardware: <HW> \| Shape: <SHAPE> \| Variant: <VARIANT>` or `[colab] No active sessions found on server.` |
| Session status | `colab status [-s NAME]` | Syncs with server; outputs `[name] endpoint \| Hardware: <HW> \| Shape: <SHAPE> \| Variant: <VARIANT> \| Status: IDLE\|BUSY (...)` or exits 1 (`[colab] Session '<name>' not found.`) |
| Stop runtime | `colab stop -s NAME` | Shuts down kernel best-effort, calls backend `unassign(endpoint)`, removes local entry. LocalColab MUST NEVER use `--all`. |
| Execute code | `colab exec [-s NAME] [-f FILE] [--timeout SEC] [--env KEY=VALUE]` | Reads stdin when `-f` is omitted; default timeout 30s (`0` for no limit) |
| One-shot SSH command | `colab ssh [-s NAME] [-i KEY] [--force] -- CMD [ARGS...]` | Runs on an existing session without auto-creating a runtime |
| SSH ProxyCommand bridge | `colab ssh --proxy-mode [-s NAME] [-i KEY] [--force]` | WebSocket-to-stdio bridge for OpenSSH `ProxyCommand` |
| File transfer | `colab upload`, `colab download`, `colab ls`, `colab rm` | Uses Jupyter Contents API (`PUT/GET/DELETE /api/contents/...`) |
| Sign out | `colab logout` | Clears cached local OAuth2 token from OS keyring |

## 4. GPU Names and Entitlement Behavior

- **Supported `--gpu` values:** `T4`, `L4`, `G4`, `A100`, `H100` (case-insensitive)
- **`--high-mem`:** Supported on `CPU`, `T4`, `A100` (requires Pro/Pro+); ignored on single-shape accelerators (`G4`, `L4`, `H100`, `v5e1`, `v6e1`).
- **Observed error outputs (`src/colab_cli/commands/session.py`):**
  - `Allocation refused (precondition failed)` -> `TooManyAssignmentsError`, active session limit, or temporary usage/capacity limit.
  - `Backend rejected accelerator` (HTTP 400) -> account lacks quota or entitlement for the requested GPU.
  - `Backend returned HTTP 502/503/504` -> first-time Colab Terms of Service acceptance needed at `https://colab.research.google.com/` or temporary capacity issue.
  - `Allocation request for <HW> timed out` -> `ReadTimeout`; assignment may still have succeeded on the server (`colab sessions` required to verify).
  - `unsupported value ... Supported: ...` (exit 2) -> unsupported GPU value.

## 5. Authentication Flow

- **OAuth2 (`--auth oauth2`, default):** Triggered automatically on first authenticated `colab` API call; stores credentials in the OS keyring (`service="google-colab-cli"`, `username="oauth_token"`). On Linux, a locked SecretService keyring triggers a warning.
- **Application Default Credentials (`--auth adc`):** Uses `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`.
- **Important distinction:** `colab auth [-s NAME]` authenticates the *remote VM* for GCP services (e.g., BigQuery/GCS), not the local Colab CLI user. Use `colab logout` to sign out locally.

## 6. SSH / Proxy Mode Limitations

- **RSA keys (`ssh-rsa`) are rejected server-side.** Only `ed25519` or `ecdsa` keys are accepted (`~/.ssh/id_ed25519.pub`, `~/.ssh/id_ecdsa.pub`, or explicit `-i`).
- **Concurrent SSH limit:** Maximum 5 concurrent SSH sessions per runtime (`HTTP 429` if exceeded; `--force` kills stale `sshd` sessions).
- **Auto-create behavior:** `colab ssh --proxy-mode -s NAME` auto-creates a runtime if `NAME` does not exist; LocalColab verifies session existence first.

## 7. File Upload / Download Limitations

- `colab upload` (`colab_cli/contents.py:72-86`) reads the entire file into memory and base64-encodes it into a single JSON `PUT /api/contents/<path>` request (`chunk: 1`, `(30, 300)`s connect/read timeout).
- **Verified upstream limits in `google-colab-cli 0.8.1`:**
  - **~75 MiB hard upload cap (`googlecolab/google-colab-cli#272`, open — not in `0.8.1`):** Colab runtimes reject request bodies > 100 MiB with HTTP 400; base64 inflation (~4/3) limits single-request uploads to ~75 MiB.
  - **30s single-write connect timeout (`googlecolab/google-colab-cli#297`, open — not in `0.8.1`):** Sending `json=payload` keeps the 30s connect timeout across the whole body `sendall`, failing on slower uplinks (<3.3 MiB/s for 75 MiB, <0.9 MiB/s for 20 MiB).
  - **`colab download` (`colab_cli/contents.py:88-105`):** Single-request base64 JSON response decoded wholly in memory (no streaming/chunking).
- **Design impact:** The bundled LocalColab Agent artifact (~50–150 KiB) transfers reliably via `colab upload` (Spec 4.6). Compiled CUDA `llama.cpp` build archives (typically 20–120+ MiB) transfer via the owner-approved **Spec 4.5 authenticated HTTPS Agent file-transfer endpoint over private SSH loopback forwarding**.

## 8. Google Drive Mount (`colab drivemount`)

- Verified in `colab_cli/commands/automation.py:297-316`: `colab drivemount -s <session> [/content/drive]` runs `google.colab.drive.mount(...)` using Google's official Drive OAuth consent propagation flow (600s interactive timeout).
- LocalColab invokes `colab drivemount` ONLY after explicit user choice for optional cached-build upload; Drive is never required.

## 9. Pinned `llama.cpp` Build Verification (Phase 2)

- Verified against `https://github.com/ggml-org/llama.cpp` latest stable release on 2026-12-10:
  - **Tag:** `v1.1.1` (published `2026-12-04`)
  - **Commit SHA:** `1579b02545274244eb159d204218d8dfab37baf0`
  - **CMake structure (`CMakeLists.txt:129-138, 255-257`):** `tools/server` is added only when `LLAMA_BUILD_COMMON=ON` AND `LLAMA_BUILD_TOOLS=ON` AND `LLAMA_BUILD_SERVER=ON`. Building `--target llama-server` with `-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=<arch>` builds only `llama-server` and its required runtime libraries.

## 10. Colab Terms & FAQ Notes

- Google Colab's FAQ restricts file hosting, media serving, web service offerings unrelated to interactive compute, connecting to remote proxies, and bypassing anti-abuse policies.
- LocalColab enforces personal interactive use, loopback-only local API access through the official `google-colab-cli`, no public tunnels/relays, and instructs users to review current Colab terms.
