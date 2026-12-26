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

- Phase 1 — Docker skeleton, health route and UI: implemented; Docker build verified.
- Phase 2 — auth flow, persistent settings and local API key: implemented; verified with process-level tests/mocks and owner live OAuth verification.
- Phase 3 — remote Agent, model download, build/restore and runtime heuristics: implemented; verified with tests/mocks and owner live T4 end-to-end run (pinned L4 build not yet smoke-tested on a real L4).
- Phase 4 — private SSH forward and API proxy: implemented; verified with unit/integration mocks and owner live T4 SSH tunnel + Kilo Code requests.
- Phase 5 — dashboard, bilingual interface, theme, events and monitoring: implemented.
- Phase 6 — README, MIT license and Docker packaging: implemented; MIT copyright set and Docker build verified.
