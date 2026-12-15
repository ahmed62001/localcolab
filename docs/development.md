# LocalColab Development Guide

## 1. Local Development Setup

LocalColab requires Linux and Python `>= 3.12` (matching `google-colab-cli >= 0.8.1`).

```bash
# Sync runtime and dev dependencies (pytest, ruff, mypy)
uv sync --group dev
```

Run the CLI directly from the development environment:

```bash
uv run localcolab --help
uv run localcolab --version
```

## 2. Quality Gates (Tests, Linting, Formatting, Type Checking)

All checks run cleanly offline using mocked adapters and local fixtures:

```bash
# Run unit, integration, and contract tests
uv run pytest

# Lint and check formatting
uv run ruff check src tests
uv run ruff format --check src tests

# Static type checking
uv run mypy src/localcolab
```

## 3. Architectural Boundaries

Keep the following module boundaries intact when making changes (Spec Section 13):

1. **`src/localcolab/colab_cli.py` is the sole `google-colab-cli` adapter:** Only `colab_cli.py` may know `colab` subcommands, flags, output parsing, and error strings. Only `colab_cli.py` and `ssh_forward.py` in `src/localcolab/*.py` may import `subprocess`, and all invocations must use `shell=False`.
2. **Offline-testable selection & parsing:** `huggingface.py`, `gpu_selection.py`, and `quant_selection.py` must remain deterministic and testable without `subprocess`, `colab_cli`, or a live Colab runtime.
3. **Isolated loopback gateway & readiness:** `gateway.py` and `readiness.py` must remain decoupled from `subprocess` and `colab_cli`, so queue/admission limits (`max_queue_size = 16`, `4 req/s`), auth, and streaming proxy behavior are deterministically testable against fake upstream servers.
4. **Shared strict contracts (`src/localcolab/protocol.py` & `models.py`):** All shared Pydantic models must set `model_config = ConfigDict(extra="forbid")` and must never store secret fields (`api_key`, `hf_token`, `control_secret`).
5. **Agent isolation (`src/localcolab/agent/`):** Agent modules run inside Colab via the deterministically packaged `.pyz` bundle (`agent_bundle.py`) and must remain decoupled from CLI presentation code.
6. **Observability (`src/localcolab/monitoring.py`, `state.py`, `logging.py`):** Telemetry (`telemetry.json`) and logs (`localcolab.log`, `remote.log`) must use `0o700` dirs / `0o600` files, atomic writes, secret redaction, and explicit `MetricQuality` (`measured`, `estimated`, `unavailable`) without fabricating values.

## 4. Live-Test Authorization Policy

Per Spec Section 15.3, automated and developer test suites MUST NOT invoke live `colab` commands, touch a Google account, consume Colab compute units, or provision live Colab runtimes unless the repository owner explicitly authorizes a live end-to-end test run for that specific session.

## 5. Change-Control Rule

The build specification (`LocalColab Antigravity Build Spec (1).md`) is the source of truth for approved v1 behavior:

- Do not bypass security invariants (loopback-only listeners, `shell=False`, exact PID tracking, secret redaction, pre-execution hash checks).
- Do not introduce out-of-scope features (public tunnels/relays, browser automation, password/cookie handling, automatic idle shutdown, user-configurable concurrency).
- If implementation evidence requires a behavioral change, update the specification first, document the reason, and obtain explicit owner approval before changing behavior.
