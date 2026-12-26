# Build and verification report

**Last updated:** 2026-12-25 (verified against `v2.1.2`)

## Scope and boundaries

Automated tests in this repository use local temporary directories, mock upstream transports, and fake CLI/tunnel adapters so the test suite can run offline without touching a Google account or consuming Colab compute. Separately, Docker packaging and live Colab operation on a T4 GPU have been verified by the project owner.

## Verification summary

| Check | Status | Notes |
|---|---|---|
| `PYTHONPATH=backend pytest tests/test_*.py -q` | Passed (203 passed) | Offline unit and integration tests using mocks/fixtures |
| Docker image build | Verified | Container image build verified |
| Live end-to-end on Colab **T4** | Verified by owner | Google OAuth, T4 GPU allocation, pinned `llama.cpp` build + GGUF model download inside Colab, `llama-server`, private SSH tunnel with auto-recovery, Kilo Code requests up to ~99k tokens, and prompt-cache hits |
| Live end-to-end on Colab **L4** | **Not yet smoke-tested** | L4 (`sm89`) `llama.cpp` release build is pinned with SHA-256 verification, but has not yet been smoke-tested on a real L4 GPU |
| Explicit opt-in GPUs (G4 / A100 / H100) & source builds | Not live-tested | Behind `gpu_tier_attempts_explicit`; source compilation inside Colab has not been run in owner live testing |

## Implemented components

- **Docker packaging:** multi-stage build, single `localcolab` service, loopback port binding (`127.0.0.1:8765`) by default, named persistent volumes (`/data`, `/cache`, `/home/localcolab/.config`), non-root runtime, healthcheck, and restart policy.
- **Colab CLI and authentication:** pinned official `google-colab-cli==0.8.1`, remote OAuth authorization-code flow, owner-only file-backed keyring storage (`0600` token file in `0700` directory), and no password/cookie collection.
- **Agent and model runtime:** GPU fallback requests, single GGUF download inside Colab, verified per-arch local build cache, pinned SHA-256-verified T4 (`sm75`) / L4 (`sm89`) release acquisition, optional Drive copy, and automatic concurrency/context selection.
- **Private tunnel and OpenAI-compatible API:** OpenSSH local forwarding through `colab ssh --proxy-mode` with auto-recovery, plus authenticated `/v1/models` and `/v1/chat/completions` endpoints.
- **UI and monitoring:** Arabic/English (RTL/LTR), light/dark themes, Hugging Face model picker, connection details, state dashboard, event stream, live logs, session history, notifications, and recovery controls.
- **Security:** constant-time API-key comparison, input validation, owner-only permissions, secret redaction, loopback defaults, Host/Origin validation, optional `LOCALCOLAB_ADMIN_TOKEN`, and no public tunnel.

## Known verification gaps and notes

- **L4 (`sm89`) hardware gap:** the pinned L4 build has not yet been smoke-tested on a real Colab L4 runtime.
- **Heuristics and non-T4 GPUs:** in-Colab quantization, context, and concurrency selection is heuristic and can behave differently depending on model architecture, KV-cache layout, or runtime libraries; G4/A100/H100 source builds remain unverified on live hardware.
- **Intended use:** LocalColab targets personal, interactive use only. It is not a hosted multi-user service and is not an official Google product.
