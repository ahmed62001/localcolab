# Architecture notes

## Runtime components

- `app/colab`: official CLI process boundary with version guard (`google-colab-cli>=0.8.0,<1.0.0`) and explicit 1.0.0 migration path, auth flow, GPU session lifecycle, plus optional official Colab API provisioning (`public_api.py`, `colaboratory.googleapis.com`, `DeleteRuntime`, proxy-token refresh).
- `app/agent`: rendered remote Agent script (GGUF + automatic `mmproj` vision projector download/run, pinned `b13514` build restore/download, single-slot full-context Agent preset) plus runtime status probe.
- `app/tunnel`: OpenSSH local forwarding over `colab ssh --proxy-mode`.
- `app/api`: authenticated OpenAI-compatible API proxy (including vision `image_url` inputs and image-token context accounting, plus clear `400` context-overflow errors without message trimming) and Playground chat proxy.
- `app/services`: Hugging Face discovery (including vision detection), pinned build management (`T4`/`L4`/`A100`), GPU fallback chain (`AUTO`: `A100 → L4 → T4`, capacity-only step-down, model-fit pre-check), and session orchestration.
- `app/core`: persistent state (idle auto-stop ON by default after 30 min for new setups), live instant metrics, history (including fallback metadata), event bus, validation, and secret redaction.
- `frontend`: dependency-free responsive dashboard with Arabic RTL and English LTR, Playground image attachment for vision sessions, and explicit GPU downgrade notices.

## Trust boundaries

The browser talks to the local FastAPI process. Only the `/v1/*` API surface accepts OpenAI API requests, and it requires the generated local API key. The app process invokes the official Colab CLI as a subprocess; the CLI owns OAuth credentials and its session metadata. When the user explicitly enables the optional official Colab API path (off by default), LocalColab uses the user's OAuth token (requiring the `colaboratory` scope) and configured GCP quota project ID to talk to `colaboratory.googleapis.com` with no silent setup or retries. The Colab Agent downloads the selected model (and mandatory `mmproj` projector for vision models) inside the remote VM. A local SSH forward is created by OpenSSH, with the CLI supplying its ProxyCommand transport. The remote `llama-server` listens on remote loopback only.

## Phase status

- Phase 1 — Docker skeleton, health route and UI: implemented; Docker build verified.
- Phase 2 — auth flow, persistent settings and local API key: implemented; verified with process-level tests/mocks and owner live OAuth verification.
- Phase 3 — remote Agent, vision + automatic `mmproj`, GPU fallback chain (`A100 → L4 → T4`), pinned `b13514` builds, optional official Colab API reservation, and runtime heuristics: implemented; verified with tests/mocks and owner live **T4 and L4** end-to-end runs (including L4 via optional official Colab API and vision/projector models). Pinned **A100 (`sm80`)** build and G4/H100 source builds are not yet live-tested on real hardware.
- Phase 4 — private SSH forward and API proxy (with OpenAI image inputs and clear context-overflow errors): implemented; verified with unit/integration mocks and owner live T4 and L4 runs.
- Phase 5 — dashboard, live instant metrics, Playground chat (with image attach), idle auto-stop (default 30 min), bilingual interface, theme, events, history, and monitoring: implemented.
- Phase 6 — README, MIT license and Docker packaging: implemented; MIT copyright set and Docker build verified.
