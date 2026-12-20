# Architecture notes

## Runtime components

- `app/colab`: official CLI process boundary, auth flow, GPU session lifecycle.
- `app/agent`: rendered remote Agent script plus runtime status probe.
- `app/tunnel`: OpenSSH local forwarding over `colab ssh --proxy-mode`.
- `app/api`: authenticated OpenAI-compatible API proxy.
- `app/services`: Hugging Face discovery and session orchestration.
- `app/core`: persistent state, event bus, validation and secret redaction.
- `frontend`: dependency-free responsive dashboard with Arabic RTL and English LTR.

## Trust boundaries

The browser talks to the local FastAPI process. Only the `/v1/*` API surface accepts OpenAI API requests, and it requires the generated local API key. The app process invokes the official Colab CLI as a subprocess. The CLI owns OAuth credentials and its session metadata. The Colab Agent downloads the selected model inside the remote VM. A local SSH forward is created by OpenSSH, with the CLI supplying its ProxyCommand transport. The remote llama-server listens on remote loopback only.

## Phase status

- Phase 1 — Docker skeleton, health route and UI: implemented; Docker runtime verification depends on a host with Docker Compose.
- Phase 2 — auth flow, persistent settings and local API key: implemented with process-level tests/mocks; real OAuth not exercised.
- Phase 3 — remote Agent, model download, build/restore and runtime heuristics: implemented; real GPU/Colab execution not exercised.
- Phase 4 — private SSH forward and API proxy: implemented with unit/integration mocks; real SSH against Colab not exercised.
- Phase 5 — dashboard, bilingual interface, theme, events and monitoring: implemented.
- Phase 6 — README, MIT placeholder and Docker packaging: implemented; clean Docker build not runnable in the current build environment because Docker is not installed.
