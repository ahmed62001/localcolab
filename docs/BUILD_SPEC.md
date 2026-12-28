# LocalColab — Docker Web App Build Prompt

> Copy this entire file and send it to the agent that will build the project. This file is self-contained and needs no additional context.

---

## 1. Task

Build **LocalColab** from scratch as a **Web App that runs with Docker**:

```bash
docker compose up --build
```

The user then opens `http://127.0.0.1:8765` in the browser and gets a complete UI to manage everything, with no terminal commands needed after starting the container.

**What is LocalColab?** A tool for users who have no local GPU: it runs a GGUF model from Hugging Face on Google Colab and exposes it locally as an OpenAI-compatible API with a Base URL and API key, as if the user had bought a hosted model API. The project is independent and is not an official Google tool; this must be stated clearly in the README and the UI.

## 2. Fixed rules — do not change these

- Use Google's official Colab CLI (`google-colab-cli`) as an official dependency to provision the GPU, run the in-Colab Agent, and stop the session.
- **No public tunnel of any kind** (no Cloudflare Tunnel or similar) in v1. The Base URL is exposed locally only, through private SSH port forwarding, protected by an API key.
- **Never ask the user for their Google password or cookies** at any stage. Authentication happens only through the CLI's official mechanism.
- **No manual notebook/bootstrap fallback** in v1.
- Personal, interactive use only — not for selling or sharing access. State this in the UI and the README.
- One GGUF model per session. No model cache between sessions in v1; the model downloads onto the Colab server, not the user's device.
- `llama.cpp` is built inside Colab on first use, then automatically saved on the user's device for reuse. Uploading the build to the user's Google Drive is an optional, skippable step.
- MIT license; the copyright holder in the LICENSE file stays a clear placeholder until the project owner sets it.
- No publishing, pushing, deploying, using the project owner's Google account, or consuming Colab compute units during build and testing without the owner's explicit approval. All tests use mocks/fixtures.

## 3. Required architecture

### 3.1 Docker

- `docker-compose.yml` with one main service, `localcolab`, and a multi-stage `Dockerfile` producing a lean image.
- Default port `8765` bound to `127.0.0.1` only, not `0.0.0.0`, so the UI is never exposed on the local network by default.
- Named volumes or clearly documented bind mounts for:
  - App data and settings.
  - The `llama.cpp` build cache.
  - Colab CLI authentication data, so login survives container restarts, with restrictive file permissions.
- A healthcheck, `restart: unless-stopped`, and the process running as a non-root user inside the container.
- Environment variables documented in `localcolab.env.template` with no real secrets. The local API key is generated automatically on first run and stored in the data volume, never baked into the image.

### 3.2 Backend

- Python + FastAPI, with WebSocket or SSE streaming live status and logs to the UI.
- Separate layers with clear interfaces:
  - `colab/` — `google-colab-cli` integration: authentication, GPU provisioning, Agent launch, session stop.
  - `agent/` — code that runs inside Colab: model download, `llama.cpp` build/run, status reporting.
  - `tunnel/` — private SSH port forwarding, monitoring, and reconnect.
  - `api/` — local OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`) with API-key verification, proxying requests through the tunnel.
  - `state/` — session state, settings, and history persisted on disk.
- Automatic selection: GPU with fallbacks, quant by GPU/VRAM, and the largest possible context. Concurrency is automatic and not user-configurable: target 4 parallel requests, reduced to 2 or 1 before reducing context when VRAM requires it.

### 3.3 Frontend

- Arabic/English UI with RTL/LTR and light/dark themes. Avoid a heavy build step if possible; if a framework is used, build it in a separate Docker stage.
- Core screens:
  - **Dashboard:** session/GPU/VRAM status, generation speed, request/token counts, live logs, errors.
  - **Start session:** pick a GGUF model from Hugging Face (search/link/repo name and file), start/stop buttons, quick restart with the same settings after a disconnect.
  - **Connection:** the local Base URL and API key with copy buttons, plus tunnel status.
  - **Settings:** Colab authentication status, build cache, the optional Drive upload of the build or skipping it.
- Idle warnings, never automatic shutdown.
- Every long operation (GPU provisioning, model download, build) shows visible progress and a clear state; no screen hangs without explanation.

## 4. Session behavior

1. The user opens the UI. If not signed in to Colab, the UI guides them through the official authentication steps without ever asking for a password or cookies.
2. They pick a GGUF model and press Start: the app provisions a GPU, launches the Agent, downloads the model onto Colab, builds `llama.cpp` or restores the saved build, starts the server, and opens SSH forwarding.
3. The UI shows the Base URL and API key; the user plugs them into any OpenAI-compatible tool.
4. Monitoring is continuous: GPU/VRAM status, speed, requests/tokens, live logs and errors.
5. If the session drops: one-button quick restart with the same settings.
6. Stopping from the UI closes the session and tunnel and cleans up state, without deleting the cache or authentication.

## 5. Security

- UI and API bind to `127.0.0.1` by default. Any wider exposure must be an explicit user choice with a clear warning.
- The local API key is required on every `/v1/*` request, compared in constant time.
- Secrets never appear in logs, error messages, or the repo. Authentication files use `0600` permissions.
- Validate model-selection inputs (repo/file) before passing them to any shell command; prevent command injection in every CLI and SSH invocation.
- Size limits and timeouts on proxied requests; understandable error messages that leak no internal details.

## 6. Implementation phases

Execute in order; each phase finishes with its tests before the next begins. Do not start a new phase until the previous one passes its acceptance tests.

1. **Skeleton and Docker:** repo, `Dockerfile`, `docker-compose.yml`, backend answering the healthcheck, empty UI opening on `127.0.0.1:8765`.
2. **Authentication and state:** Colab CLI authentication flow from the UI, persisted state/settings, local API key generation and storage.
3. **Session and Agent:** GPU provisioning, Agent launch, GGUF model download, `llama.cpp` build/restore, automatic GPU/quant/context/concurrency selection.
4. **Tunnel and API:** SSH forwarding, OpenAI-compatible endpoints with API key, automatic reconnect.
5. **Full UI and monitoring:** all screens, live status/log streaming, idle warnings, quick restart, Arabic/English and light/dark.
6. **Documentation and packaging:** README with Docker run instructions, screenshots/walkthrough, v1 limits, independence-from-Google and personal-use notices, MIT LICENSE file.

## 7. Acceptance tests

- `docker compose up --build` from a clean clone serves the UI at `http://127.0.0.1:8765` and the healthcheck passes.
- Restarting the container preserves authentication, settings, cache, and the API key.
- Unit and integration tests with mocks for the Colab, SSH, and Agent layers, with no real connection to a Google account.
- `/v1/chat/completions` without an API key or with a wrong key is rejected; with the correct key it proxies and returns an OpenAI-format response.
- Tunnel or session loss appears in the UI as an understandable state, and the restart button restores the same settings.
- No secrets in logs or repo; ports bound to `127.0.0.1` only in the default configuration.
- UI works in Arabic RTL and English LTR, light and dark, on mobile and desktop widths.

## 8. Instructions for the implementing agent

- This file is the source of truth. No redesigns, no changes to the fixed rules in section 2, and no silently working around blockers. If you hit a real blocker, stop, present it with clear options, and wait for the project owner's decision.
- If you work with parallel agents: one coordinating lead, shared interfaces agreed before splitting, non-overlapping file/module assignments per agent, and a dedicated integration/testing agent.
- After each phase: a short report of what was done, the tests that passed by name, and any known gaps. Never claim a phase is complete without a test proving it.
- No publishing, pushing, deploying, using a Google account, or consuming compute units without explicit approval.
