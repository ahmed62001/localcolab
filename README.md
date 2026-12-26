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

Requirements: Docker Engine and the Docker Compose plugin.

```bash
cp .env.example .env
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
2. Open **Model & session**, search Hugging Face or enter a public repository ID. After selecting a model, the search list collapses, GGUF files load automatically (with visible loading/error/retry states), and `Q4_K_M` is pre-selected when available (or the nearest fallback with a notice). If the file exceeds the target GPU VRAM, a warning appears before starting.
3. Choose **GPU** (`AUTO` T4 → L4, `T4`, or `L4`), **Context** (`AUTO`, `16k`, `32k`, `64k`, `128k`, `256k`, or `500k` — marked *not recommended*), and **Parallel requests** (`AUTO`, `1`, `2`, or `4`). All choices persist with your settings.
4. Press **Start session** and follow the live progress/logs through GPU provisioning, build restore/build, model download and private SSH forwarding. On the **Dashboard**, use **Copy logs** next to **Clear** to copy the full visible runtime log.
5. Open **Settings → llama.cpp build** to view status (downloaded, verified, size, architecture) and manually download the pinned **GPU T4 (`sm75`)** or **GPU L4 (`sm89`)** builds into the verified local cache.
6. Open **History** to inspect past sessions (stored in `/data/history.json` without secrets), **Run again** using the exact saved settings, or **Terminate & delete** (stops the runtime first and keeps the record if stop fails).
7. Open **Notifications** to review all persisted alerts (`/data/notifications.json`, no secrets). Every notification also appears as a larger 5-second toast.
8. Copy the Base URL and API key from **Connection** into an OpenAI-compatible client.
9. Use **Stop session** to close the tunnel and release the Colab runtime. `docker compose down` only stops the LocalColab container.

A longer walkthrough is available in [`docs/QUICK_WALKTHROUGH.md`](docs/QUICK_WALKTHROUGH.md).

## How it works

1. The UI starts the official `google-colab-cli` sign-in flow. Google authorization happens on Google's page; LocalColab asks only for the resulting authorization code. It never requests a Google password, browser cookies or session tokens.
2. You select one public Hugging Face GGUF repository/file.
3. LocalColab asks the official CLI to provision a supported Colab GPU. It tries available GPU types in sequence and reports the selected runtime.
4. An Agent script runs inside Colab. It downloads the GGUF file to the Colab VM, obtains `llama.cpp` (restores the verified local build cache when its architecture and SHA-256 match; otherwise downloads the pinned, hash-verified release build for T4/L4, or builds the pinned llama.cpp commit for other GPUs), selects runtime concurrency/context heuristically, and starts `llama-server` bound to the remote loopback interface.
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
- `POST /v1/chat/completions` (including SSE streaming)

Every `/v1/*` request requires the local API key as `Authorization: Bearer <key>` or `x-api-key`. API-key comparisons use constant-time comparison. The API key is generated on first run and stored in `/data/state.json` with restrictive permissions. It is never baked into the image.

## Volumes and persistence

| Volume | Container path | Contents |
|---|---|---|
| `localcolab-data` | `/data` | Settings, session metadata, session history (`history.json`), notifications (`notifications.json`), generated API key and SSH identity |
| `localcolab-cache` | `/cache` | Locally retained per-architecture `llama.cpp` build archives and metadata |
| `localcolab-auth` | `/home/localcolab/.config` | Official Colab CLI configuration (`colab-cli`) and token storage (`localcolab`) |

The container entrypoint repairs ownership of `/data`, `/cache`, and `/home/localcolab/.config` (including `colab-cli` and `localcolab`) on startup without deleting existing tokens or data, then drops privileges to the unprivileged `localcolab` user before starting the server. If token storage is unreadable or unwritable, the UI displays the exact path error and refuses to start sign-in or sessions instead of looping on OAuth. In the headless container, the official CLI keyring API is backed by a small LocalColab file keyring stored in the auth volume; its OAuth token file is mode `0600` and its parent directory is mode `0700`. This protects the token from other local OS users, but it is not OS-keychain encryption. The project does not store a Google password or browser cookies.

## Environment variables

Copy `.env.example` to `.env` and adjust only when necessary.

| Variable | Default | Purpose |
|---|---|---|
| `LOCALCOLAB_BIND_IP` | `127.0.0.1` | Host interface used by Docker port publishing. Keep loopback for local-only access. |
| `LOCALCOLAB_PORT` | `8765` | Host UI/API port. |
| `IDLE_WARNING_MINUTES` | `20` | Show an idle warning after this many minutes without requests. Optional idle auto-stop can be enabled in Settings (off by default). |
| `LOCALCOLAB_ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Exact Host names accepted by the local app. Keep loopback-only by default. |
| `LOCALCOLAB_ADMIN_TOKEN` | _(empty)_ | Optional admin token protecting management routes. Required (16+ characters) when allowed hosts include non-loopback names. |

Changing `LOCALCOLAB_BIND_IP` to a non-loopback address is an explicit exposure decision. Do not do so on an untrusted network. The default compose port mapping is bound to `127.0.0.1` only. For deliberate LAN access, add the exact chosen IP to `LOCALCOLAB_ALLOWED_HOSTS`; the app rejects unrecognized Host headers and cross-origin browser requests to reduce DNS-rebinding and local-secret exposure risks.

## Settings and behavior

- One GGUF model per Colab session.
- No model cache between sessions; the model downloads onto the Colab VM each time.
- The `llama.cpp` build acquisition order is: verified local per-arch cache → pinned GitHub release for T4 (`sm75`) / L4 (`sm89`) with exact size + SHA-256 verification → optional Google Drive copy (when enabled) → pinned-commit source build inside Colab for A100/G4/H100 with live cmake progress. A verification mismatch is always a clear error, never a silent fallback.
- GPU selection supports `AUTO` (T4 then L4), `T4`, or `L4`; context supports `AUTO`, `16k`, `32k`, `64k`, `128k`, `256k`, or `500k` (*not recommended*); parallel requests supports `AUTO`, `1`, `2`, or `4`. `AUTO` concurrency targets four parallel requests and reduces to two or one before lowering context. G4/A100/H100 remain behind the explicit `gpu_tier_attempts_explicit` opt-in only.
- Idle warnings are informational by default; optional idle auto-stop can be enabled in Settings (off by default) with a visible countdown before cleanly stopping the session.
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
- The app applies a 4 MiB default request body limit and a bounded upstream request timeout.

## Development and tests

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
PYTHONPATH=backend pytest -q
```

Run the backend outside Docker for UI work:

```bash
PYTHONPATH=backend LOCALCOLAB_DATA_DIR=./.data LOCALCOLAB_CACHE_DIR=./.cache \
COLAB_CONFIG_PATH=./.data/colab/sessions.json \
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8765
```

**Tests use mocks/fixtures only.** They do not authenticate to Google, provision Colab sessions, download a model, run a real SSH tunnel, consume compute units or publish the project.

## Build verification

See [`docs/BUILD_VERIFICATION.md`](docs/BUILD_VERIFICATION.md) for the current test and verification report (203 automated tests, Docker build verified, owner live T4 end-to-end verified; pinned L4 build not yet smoke-tested on a real L4). The original build specification is preserved in [`docs/BUILD_SPEC.md`](docs/BUILD_SPEC.md).

## Known v1 limitations

- Live end-to-end operation has been verified by the owner on a Colab T4 runtime (OAuth, GPU allocation, pinned build and model download, `llama-server`, SSH tunnel auto-recovery, and Kilo Code requests up to ~99k tokens with prompt-cache hits). The pinned L4 (`sm89`) build and explicit opt-in GPUs (G4/A100/H100) have not yet been smoke-tested on real hardware.
- The automatic GPU order and VRAM/context rules are heuristics; actual model fit depends on architecture, quantization, KV-cache settings and runtime libraries.
- Streaming token counts are estimates when the upstream server does not return usage data.
- Optional Drive upload uses Colab's Drive mount flow; it depends on the interactive authorization behavior exposed by the Colab runtime.
- Idle auto-stop is opt-in and off by default; unless enabled in Settings, idle warnings do not stop the session automatically.

## License

MIT. See [`LICENSE`](LICENSE).
