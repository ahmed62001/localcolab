# LocalColab

**Run a public GGUF model on a Google Colab GPU and expose it to local tools through an OpenAI-compatible API.** LocalColab is an independent community project; it is not an official Google product and is not affiliated with or endorsed by Google.

> **Personal, interactive use only. Do not sell or share access to your Colab-backed endpoint.** LocalColab intentionally has no public tunnel. Its UI and API are published to the host loopback interface only by default.

## Screenshots

### Dashboard
![LocalColab Dashboard](docs/screenshots/dashboard.png)

### Model
![LocalColab Model Selection](docs/screenshots/model.png)

### Playground
![LocalColab Playground](docs/screenshots/playground.png)

## Quick start

Requirements: Git, Docker Engine, and the Docker Compose plugin.

```bash
git clone https://github.com/ahmed62001/localcolab.git
cd localcolab
cp localcolab.env.template .env
docker compose up --build
```

Open <http://127.0.0.1:8765>. No terminal interaction is required after the container starts; use the web UI for sign-in, model selection, session start/stop, logs and connection details.

To stop the application container:

```bash
docker compose down
```

This does **not** stop a running Colab GPU session. Stop the model session from the LocalColab UI first, or start the container again and use the Stop button. Docker named volumes preserve the app state, API key, Colab CLI config/auth data and build cache across container restarts.

## UI walkthrough

1. Open **Authentication** and click **Sign in with Google** (*with google not with app*). Approve access on Google's authorization page, then paste only the authorization code — verification runs automatically on paste (with a manual Verify button as fallback). Use **Sign out** when you want to remove the stored token; if a session is running, LocalColab warns before stopping it so no runtime is orphaned.
2. Open **Model & session**, search Hugging Face or enter a public repository ID. After selecting a model, the search list collapses, GGUF files load automatically (with visible loading/error/retry states), and `Q4_K_M` is pre-selected when available (or the nearest fallback with a notice). Vision-capable models display a **Vision** marker; when selected, the matching `mmproj` vision projector is automatically downloaded and loaded with `llama-server` (mandatory for vision models). If the file exceeds the target GPU VRAM, a warning appears before starting.
3. Choose **GPU** (`AUTO` A100 → L4 → T4, `A100` → L4 → T4, `L4` → T4, or `T4` — no lower tier), **Context** (`AUTO`, `16k`, `32k`, `64k`, `128k`, `256k`, or `500k` — marked *not recommended*), and **Parallel requests** (`AUTO`, `1`, `2`, or `4`). Explicit tiers step down on capacity refusal only (one request per tier, never silent; downgrades are shown in Dashboard, Session, and History). All choices persist with your settings.
4. Press **Start session** and follow the live progress/logs through GPU provisioning, build restore/build, model download and private SSH forwarding. While active, the **Dashboard** displays live instant metrics (speed, prompt/completion/cached tokens, prefill timing), and **Copy logs** next to **Clear** copies the full visible runtime log. Use the built-in **Playground** tab to chat with the model (including image attachments for vision sessions).
5. Open **Settings → llama.cpp build** to view status (downloaded, verified, size, architecture) and manually pre-download the pinned `b13514` builds for **GPU T4 (`sm75`)**, **GPU L4 (`sm89`)**, or **GPU A100 (`sm80`)** into the verified local cache. **Settings** also includes the optional **Official Colab API provisioning** toggle (off by default).
6. Open **History** to inspect past sessions (stored in `/data/history.json` without secrets), **Run again** using the exact saved settings, or **Terminate & delete** (stops the runtime first and keeps the record if stop fails).
7. Open **Notifications** to review all persisted alerts (`/data/notifications.json`, no secrets). Every notification also appears as a larger 5-second toast.
8. Copy the Base URL and API key from **Connection** into an OpenAI-compatible client.
9. Use **Stop session** to close the tunnel and release the Colab runtime. `docker compose down` only stops the LocalColab container.

A longer walkthrough is available in [`docs/QUICK_WALKTHROUGH.md`](docs/QUICK_WALKTHROUGH.md).

## How it works

1. The UI starts the official `google-colab-cli` sign-in flow. Google authorization happens on Google's page; LocalColab asks only for the resulting authorization code. It never requests a Google password, browser cookies or session tokens.
2. You select one public Hugging Face GGUF repository/file (vision-capable models also resolve their matching `mmproj` vision projector automatically).
3. LocalColab provisions a supported Colab GPU using the fallback chain (`AUTO`: `A100 → L4 → T4`; explicit tiers step down on capacity refusal only, one request per tier, skipping tiers that cannot fit the model before allocation, and stopping immediately on auth/quota errors). By default this uses `google-colab-cli`; optionally, you can enable official Colab API reservation (`colaboratory.googleapis.com`, `DeleteRuntime` stop, proxy-token refresh) in Settings.
4. An Agent script runs inside Colab. It downloads the GGUF file (and the mandatory `mmproj` projector for vision models) to the Colab VM, obtains `llama.cpp` (restores the verified local build cache when its architecture and SHA-256 match; otherwise downloads the pinned, hash-verified `b13514` release build for T4/L4/A100, or builds the pinned llama.cpp commit for other GPUs), selects runtime concurrency/context heuristically, and starts `llama-server` bound to the remote loopback interface.
5. The app opens a private local SSH forward using the official CLI's SSH ProxyCommand bridge. No public URL or internet-accessible tunnel is created.
6. Local tools connect to `http://127.0.0.1:8765/v1` and use the generated local API key.

The model file remains on the Colab server. Only the `llama.cpp` executable build archive is downloaded to the local Docker cache volume for reuse in future sessions.

## Connection details

The Dashboard and Connection pages show the generated Base URL and API key. Example:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8765/v1",
    api_key="YOUR_LOCALCOLAB_KEY",
)
```

Supported endpoints in v1:

- `GET /v1/models`
- `POST /v1/chat/completions` (including SSE streaming and OpenAI-format `image_url` inputs for vision models, with image tokens counted in the context budget)

Every `/v1/*` request requires the local API key as `Authorization: Bearer <key>` or `x-api-key`. API-key comparisons use constant-time comparison. The API key is generated on first run and stored in `/data/state.json` with restrictive permissions. It is never baked into the image.

## Volumes and persistence

| Volume | Container path | Contents |
|---|---|---|
| `localcolab-data` | `/data` | Settings, session metadata, session history (`history.json`), notifications (`notifications.json`), generated API key and SSH identity |
| `localcolab-cache` | `/cache` | Locally retained per-architecture `llama.cpp` build archives and metadata |
| `localcolab-auth` | `/home/localcolab/.config` | Official Colab CLI configuration (`colab-cli`) and token storage (`localcolab`) |

The container entrypoint repairs ownership of `/data`, `/cache`, and `/home/localcolab/.config` (including `colab-cli` and `localcolab`) on startup without deleting existing tokens or data, then drops privileges to the unprivileged `localcolab` user before starting the server. If token storage is unreadable or unwritable, the UI displays the exact path error and refuses to start sign-in or sessions instead of looping on OAuth. In the headless container, the official CLI keyring API is backed by a small LocalColab file keyring stored in the auth volume; its OAuth token file is mode `0600` and its parent directory is mode `0700`. This protects the token from other local OS users, but it is not OS-keychain encryption. The project does not store a Google password or browser cookies.

## Environment variables

Copy `localcolab.env.template` to `.env` and adjust only when necessary.

| Variable | Default | Purpose |
|---|---|---|
| `LOCALCOLAB_BIND_IP` | `127.0.0.1` | Host interface used by Docker port publishing. Keep loopback for local-only access. |
| `LOCALCOLAB_PORT` | `8765` | Host UI/API port. |
| `IDLE_WARNING_MINUTES` | `20` | Show an idle warning after this many minutes without requests. Idle auto-stop is ON by default after 30 minutes for new setups (existing user settings are kept; configurable in Settings). |
| `LOCALCOLAB_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Exact Host names accepted by the local app. Keep loopback-only by default. |
| `LOCALCOLAB_ADMIN_TOKEN` | _(empty)_ | Optional admin token protecting management routes. Required (16+ characters) when allowed hosts include non-loopback names. |

Changing `LOCALCOLAB_BIND_IP` to a non-loopback address is an explicit exposure decision. Do not do so on an untrusted network. The default compose port mapping is bound to `127.0.0.1` only. For deliberate LAN access, add the exact chosen IP to `LOCALCOLAB_ALLOWED_HOSTS`; the app rejects unrecognized Host headers and cross-origin browser requests to reduce DNS-rebinding and local-secret exposure risks.

## Settings and behavior

- One GGUF model per Colab session.
- No model cache between sessions; the model downloads onto the Colab VM each time.
- The `llama.cpp` build acquisition order is: verified local per-arch cache → pinned GitHub `b13514` release for T4 (`sm75`) / L4 (`sm89`) / A100 (`sm80`) with exact size + SHA-256 verification → optional Google Drive copy (when enabled) → pinned-commit source build inside Colab for other GPUs (G4/H100) with live cmake progress. A verification mismatch is always a clear error, never a silent fallback.
- GPU selection and fallback chain: `AUTO` tries `A100 → L4 → T4`; explicit choices step down on capacity refusal only (`A100 → L4 → T4`, `L4 → T4`, `T4` has no lower tier). LocalColab sends one request per tier with no retry loop, skips tiers that cannot fit the model before allocation, stops immediately on auth/quota errors, and shows any downgrade explicitly in Dashboard, Session, and History (EN/AR).
- Context supports `AUTO`, `16k`, `32k`, `64k`, `128k`, `256k`, or `500k` (*not recommended*); parallel requests supports `AUTO`, `1`, `2`, or `4`. The Agent preset uses a single slot with the full context window (no split into smaller slots), displays any context cap reason in the UI, and returns a clear `400` on context overflow without trimming messages.
- Vision models display a Vision marker in model views, automatically download and load their matching `mmproj` projector (mandatory for vision sessions), accept OpenAI-format image inputs and Playground image attachments, and include image tokens in the context budget.
- Live instant metrics (generation speed, prompt/completion/cached tokens, prefill timing) update on the Dashboard while a session is active.
- Idle auto-stop is **ON by default after 30 minutes** for new installations (existing saved user settings are preserved), with a visible countdown before cleanly stopping the session; any new request cancels the countdown. It can be adjusted or turned off in Settings.
- **Optional official Colab API provisioning** (off by default in Settings): reserves runtimes via `colaboratory.googleapis.com` (one request per tier, no retries, `DeleteRuntime` stop, proxy-token refresh) for reliable L4/A100 allocation. Only if you enable it, complete this one-time manual Google Cloud setup: (1) choose or create a GCP project and enter its Project ID in Settings, (2) enable `colaboratory.googleapis.com` via Cloud Console or `gcloud services enable colaboratory.googleapis.com --project <PROJECT_ID>`, and (3) ensure your Colab sign-in includes the `colaboratory` scope (sign out and sign in with Google again if prompted). LocalColab never runs GCP setup or authentication silently.
- `google-colab-cli` is guarded at `>=0.8.0,<1.0.0` with an explicit migration path for `1.0.0` (no silent authentication or initialization).
- The v1 Hugging Face picker supports public repositories and one GGUF file. Gated/private repositories are not supported.
- This project does not offer public hosting, multi-user access, billing or access sharing.

## Security

LocalColab goes through repeated adversarial security audits prior to releases, with security hardening applied across authentication, secret handling, network exposure, input validation, and supply-chain verification. The application is designed to run locally with a private SSH tunnel and a locally generated API key.

- No Cloudflare Tunnel, ngrok, public reverse proxy or other public tunnel is included.
- Docker publishes only `127.0.0.1:8765` by default. The SSH forward binds to the container loopback and is not published as a Docker port.
- The local API key is required on every OpenAI API route and compared in constant time.
- Colab and SSH invocations use argv arrays rather than interpolating user-supplied model identifiers into local shell commands.
- Repository IDs and GGUF file paths are validated before execution. Remote agent configuration is serialized as JSON, not shell syntax.
- Secrets are not written to application logs. CLI output is passed through best-effort secret redaction before display.
- The local SSH private key is stored under the data volume with mode `0600`.
- The Google Colab OAuth token is stored plaintext in the auth volume (`/home/localcolab/.config`, file mode `0600`); anyone with Docker volume access can read it. Restrict volume access and avoid binding to non-loopback IPs.
- The app validates Host and browser Origin headers. Keep `LOCALCOLAB_ALLOWED_HOSTS` restricted to exact loopback hosts unless wider access is intentional.
- The app applies a 20 MiB default request body limit (8 MiB per image, up to 8 images per request for vision models) and a bounded upstream request timeout.

## Development and tests

Requires **Python >=3.12** (matches the Docker `python:3.12-slim-bookworm` runtime; `google-colab-cli==0.8.1` fails to install on Python 3.10/3.11).

```bash
git clone https://github.com/ahmed62001/localcolab.git
cd localcolab
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
PYTHONPATH=backend pytest -q -rs
```

Browser UI tests require a `chromium` binary on `PATH` (for example, `sudo apt install chromium` on Debian/Ubuntu, or `brew install --cask chromium` on macOS). Without `chromium` on `PATH`, those tests are skipped with `chromium not installed`; passing `-rs` to `pytest` displays the skip reasons in the summary instead of hiding them.

Run the backend outside Docker for UI work:

```bash
PYTHONPATH=backend LOCALCOLAB_DATA_DIR=./.data LOCALCOLAB_CACHE_DIR=./.cache \
COLAB_CONFIG_PATH=./.data/colab/sessions.json \
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8765
```

**Tests use mocks/fixtures only.** They do not authenticate to Google, provision Colab sessions, download a model, run a real SSH tunnel, consume compute units or publish the project.

## Build verification

See [`docs/BUILD_VERIFICATION.md`](docs/BUILD_VERIFICATION.md) for the current test and verification report (321 automated tests, Docker build verified, owner live T4 and L4 end-to-end verified; pinned A100 build not yet smoke-tested on real A100 hardware). The original build specification is preserved in [`docs/BUILD_SPEC.md`](docs/BUILD_SPEC.md).

## Known v1 limitations

- Live end-to-end operation has been verified by the owner on Colab **T4** and **L4** runtimes (including L4 provisioning via the optional official Colab API reservation, pinned `b13514` builds, vision GGUF + automatic `mmproj` projector download/run, `llama-server`, SSH tunnel auto-recovery, and Kilo Code / Playground requests). The pinned **A100 (`sm80`)** build and G4/H100 source builds have not yet been smoke-tested on real hardware.
- The automatic GPU order and VRAM/context rules are heuristics; actual model fit depends on architecture, quantization, KV-cache settings and runtime libraries.
- Streaming token counts are estimates when the upstream server does not return usage data.
- Optional Drive upload uses Colab's Drive mount flow; it depends on the interactive authorization behavior exposed by the Colab runtime.
- Idle auto-stop is ON by default after 30 minutes for new setups (existing user settings are preserved) and can be adjusted or disabled in Settings.

## License

MIT. See [`LICENSE`](LICENSE).
