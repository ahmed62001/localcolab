# Build and verification report

**Last updated:** 2026-12-28 (verified against `v2.3.0`)

## Scope and boundaries

Automated tests in this repository use local temporary directories, mock upstream transports, and fake CLI/tunnel adapters so the test suite can run offline without touching a Google account or consuming Colab compute. Separately, Docker packaging and live Colab operation on **T4** and **L4** GPUs have been verified by the project owner.

## Verification summary

| Check | Status | Notes |
|---|---|---|
| `PYTHONPATH=backend pytest tests/test_*.py -q` | Passed (321 passed) | Offline unit and integration tests using mocks/fixtures (includes Chromium UI tests when `chromium` is on `PATH`; otherwise UI tests skip with `chromium not installed`) |
| Docker image build | Verified | Container image build (`localcolab:2.3.0`) verified |
| Live end-to-end on Colab **T4** | Verified by owner | Google OAuth, T4 GPU allocation, pinned `llama.cpp` build + GGUF model download inside Colab, `llama-server`, private SSH tunnel with auto-recovery, Kilo Code requests up to ~99k tokens, and prompt-cache hits |
| Live end-to-end on Colab **L4** | Verified by owner | L4 provisioning via optional official Colab API reservation (`colaboratory.googleapis.com`), pinned `b13514` (`sm89`) `llama.cpp` build, vision GGUF + automatic `mmproj` projector download/run, private SSH tunnel, and Playground/API requests |
| Pinned **A100 (`sm80`)** & source builds (G4 / H100) | **Not yet smoke-tested** | A100 `b13514` (`sm80`) release build is published on `ahmed62001/localcolab-builds` and SHA-256 verified, and wired into the GPU fallback chain, but neither A100 nor in-Colab source compilation has been smoke-tested on live hardware |

## Implemented components

- **Docker packaging:** multi-stage build, single `localcolab` service, loopback port binding (`127.0.0.1:8765`) by default, named persistent volumes (`/data`, `/cache`, `/home/localcolab/.config`), non-root runtime, healthcheck, and restart policy.
- **Colab CLI, version guard, and authentication:** pinned official `google-colab-cli==0.8.1` with version guard (`>=0.8.0,<1.0.0`) and explicit 1.0.0 migration path (no silent auth/init), remote OAuth authorization-code flow, owner-only file-backed keyring storage (`0600` token file in `0700` directory), and no password/cookie collection.
- **Optional official Colab API reservation:** off by default; requires manual one-time Google Cloud project setup (`colaboratory.googleapis.com` enabled + `colaboratory` scope). Sends one request per tier with no retry loop, stops via `DeleteRuntime`, and supports proxy-token refresh.
- **GPU fallback chain and pinned builds:** `AUTO` tries `A100 → L4 → T4`; explicit tiers step down on capacity refusal only, with one request per tier, model-fit skip before allocation, immediate stop on auth/quota errors, and explicit downgrade display in Dashboard, Session, and History (EN/AR). Pinned SHA-256-verified `llama.cpp` `b13514` releases for T4 (`sm75`), L4 (`sm89`), and A100 (`sm80`), verified per-arch local cache, and optional Drive copy.
- **Vision models and context sizing:** Vision badge in model views, mandatory automatic `mmproj` projector download/run, OpenAI-format image inputs (`image_url`), Playground image attachment, image token accounting in the context budget, single-slot full-context Agent preset with cap reason shown in UI, and clear `400` context-overflow errors without message trimming.
- **Private tunnel and OpenAI-compatible API:** OpenSSH local forwarding through `colab ssh --proxy-mode` with auto-recovery, plus authenticated `/v1/models` and `/v1/chat/completions` endpoints.
- **UI, live metrics, and idle auto-stop:** Arabic/English (RTL/LTR), light/dark themes, live instant metrics on Dashboard, built-in Playground chat, Hugging Face model picker, connection details, state dashboard, event stream, live logs, session history, notifications, recovery controls, and idle auto-stop ON by default after 30 minutes for new setups (existing user settings preserved).
- **Security:** constant-time API-key comparison, input validation, owner-only permissions, secret redaction, loopback defaults, Host/Origin validation, optional `LOCALCOLAB_ADMIN_TOKEN`, and no public tunnel.

## Known verification gaps and notes

- **A100 (`sm80`) and source-build hardware gap:** L4 (`sm89`) is verified live on real Colab hardware; the pinned A100 (`sm80`) build and G4/H100 source builds remain unverified on live hardware.
- **Heuristics:** in-Colab quantization, context, and concurrency selection is heuristic and can behave differently depending on model architecture, KV-cache layout, or runtime libraries.
- **Intended use:** LocalColab targets personal, interactive use only. It is not a hosted multi-user service and is not an official Google product.
