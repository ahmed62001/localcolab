#!/usr/bin/env bash
set -euo pipefail

LOCALCOLAB_INSTALLER_VERSION="1.3.0"

METHOD="auto"
SOURCE_SPEC=""
SOURCE_EXPLICIT=0
DRY_RUN=0
ALLOW_ROOT=0
INSTALL_FAILED=0
CONSTRAINTS_FILE=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/pyproject.toml" ]]; then
  SOURCE_SPEC="${SCRIPT_DIR}"
else
  SOURCE_SPEC="localcolab"
fi

log_step() {
  printf '[localcolab-install] %s\n' "$*"
}

print_manual_alternatives() {
  local spec="${1:-localcolab}"
  cat >&2 <<EOF

Manual installation alternatives:
  Using uv (recommended):
    uv tool install --force --python ">=3.12" "${spec}"

  Using pipx (requires Python >= 3.12):
    pipx install --force "${spec}"

Verify installation afterwards with:
    localcolab --version
EOF
}

fail_with_manual() {
  local message="$1"
  INSTALL_FAILED=1
  printf '\n[localcolab-install] ERROR: %s\n' "${message}" >&2
  print_manual_alternatives "${SOURCE_SPEC}"
  exit 1
}

on_unexpected_err() {
  local exit_code="$?"
  local line_no="$1"
  if [[ "${INSTALL_FAILED}" -eq 0 ]]; then
    printf '\n[localcolab-install] ERROR: Installation failed unexpectedly at line %s (exit code %s).\n' \
      "${line_no}" "${exit_code}" >&2
    print_manual_alternatives "${SOURCE_SPEC}"
  fi
  exit "${exit_code}"
}

trap 'on_unexpected_err ${LINENO}' ERR

show_help() {
  cat <<EOF
LocalColab Installer v${LOCALCOLAB_INSTALLER_VERSION}

Independent open-source Linux CLI for serving Hugging Face GGUF models on
Google Colab via private local loopback access (not an official Google product).

Usage:
  ./install.sh [OPTIONS]

Options:
  --method <auto|uv|pipx>    Tool installer backend (default: auto; prefers uv)
  --from <path-or-spec>      Local directory or package spec to install
                             (auto-detects local pyproject.toml if beside script;
                              otherwise defaults to 'localcolab')
  --dry-run                  Print planned steps and commands without modifying anything
  --allow-root               Allow running as root (not recommended; blocked by default)
  -V, --version              Show installer version and exit
  -h, --help                 Show this help message and exit

Notes:
  - Requires Linux and Python >= 3.12 (required by google-colab-cli).
  - Installs into an isolated tool environment via uv or pipx.
  - Does not modify shell profiles (~/.bashrc) or system configuration files.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method)
      [[ $# -ge 2 ]] || fail_with_manual "Missing value for --method (expected auto, uv, or pipx)."
      METHOD="$2"
      shift 2
      ;;
    --method=*)
      METHOD="${1#*=}"
      shift
      ;;
    --from)
      [[ $# -ge 2 ]] || fail_with_manual "Missing value for --from (expected local path or package spec)."
      SOURCE_SPEC="$2"
      SOURCE_EXPLICIT=1
      shift 2
      ;;
    --from=*)
      SOURCE_SPEC="${1#*=}"
      SOURCE_EXPLICIT=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --allow-root)
      ALLOW_ROOT=1
      shift
      ;;
    -V|--version)
      printf 'localcolab-installer %s\n' "${LOCALCOLAB_INSTALLER_VERSION}"
      exit 0
      ;;
    -h|--help)
      show_help
      exit 0
      ;;
    *)
      fail_with_manual "Unknown option: $1 (run './install.sh --help' for usage)."
      ;;
  esac
done

case "${METHOD}" in
  auto|uv|pipx) ;;
  *)
    fail_with_manual "Unsupported --method '${METHOD}'. Expected one of: auto, uv, pipx."
    ;;
esac

if [[ -z "${SOURCE_SPEC}" || "${SOURCE_SPEC}" == -* ]]; then
  fail_with_manual "Invalid --from value '${SOURCE_SPEC}': must be non-empty and must not start with '-'."
fi

log_step "LocalColab installer v${LOCALCOLAB_INSTALLER_VERSION}"
if [[ "${SOURCE_EXPLICIT}" -eq 0 && -f "${SCRIPT_DIR}/pyproject.toml" ]]; then
  log_step "Detected local project at '${SOURCE_SPEC}' (beside install.sh)."
else
  log_step "Install source: '${SOURCE_SPEC}'"
fi

# Step 1: Verify Linux OS
log_step "Step 1/5: Checking operating system..."
OS_NAME="$(uname -s 2>/dev/null || printf 'unknown')"
if [[ "${OS_NAME}" != "Linux" ]]; then
  fail_with_manual "Unsupported operating system '${OS_NAME}'. LocalColab v1 targets Linux only."
fi
log_step "Operating system check passed: Linux."

# Step 2: Refuse running as root unless --allow-root is passed
log_step "Step 2/5: Checking execution privileges..."
if [[ "$(id -u)" -eq 0 && "${ALLOW_ROOT}" -eq 0 ]]; then
  fail_with_manual "Refusing to run as root. Run as your normal user account so isolated tool environments stay user-owned, or pass --allow-root if intentionally running in a root-only container."
fi
log_step "Privilege check passed (uid=$(id -u))."

# Step 3: Resolve installer backend (uv preferred in auto mode, else pipx)
log_step "Step 3/5: Selecting isolated tool installer (requested method: ${METHOD})..."
SELECTED_METHOD=""
if [[ "${METHOD}" == "auto" ]]; then
  if command -v uv >/dev/null 2>&1; then
    SELECTED_METHOD="uv"
  elif command -v pipx >/dev/null 2>&1; then
    SELECTED_METHOD="pipx"
  else
    fail_with_manual "Neither 'uv' nor 'pipx' was found in PATH. Install uv or pipx using your distribution package manager or official documentation, then re-run this installer."
  fi
elif [[ "${METHOD}" == "uv" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    fail_with_manual "'uv' was requested (--method uv) but is not installed or not in PATH."
  fi
  SELECTED_METHOD="uv"
elif [[ "${METHOD}" == "pipx" ]]; then
  if ! command -v pipx >/dev/null 2>&1; then
    fail_with_manual "'pipx' was requested (--method pipx) but is not installed or not in PATH."
  fi
  SELECTED_METHOD="pipx"
fi
log_step "Selected installer backend: ${SELECTED_METHOD}"

# Step 4: Verify Python requirement for pipx, and execute installation
if [[ "${SELECTED_METHOD}" == "pipx" ]]; then
  log_step "Step 4/5: Verifying Python >= 3.12 for pipx..."
  if ! command -v python3 >/dev/null 2>&1; then
    fail_with_manual "'python3' was not found in PATH. Python >= 3.12 is required by google-colab-cli."
  fi
  PY_VERSION="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
  if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
    fail_with_manual "Detected python3 ${PY_VERSION}, but LocalColab and google-colab-cli require Python >= 3.12."
  fi
  log_step "Python check passed: python3 ${PY_VERSION}."
  INSTALL_CMD=(pipx install --force "${SOURCE_SPEC}")
else
  log_step "Step 4/5: Preparing isolated uv tool installation (Python >= 3.12)..."
  if [[ -d "${SOURCE_SPEC}" && -f "${SOURCE_SPEC}/uv.lock" ]]; then
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      log_step "[dry-run] Would execute: uv export --frozen --no-dev --no-hashes --no-emit-project --project ${SOURCE_SPEC} -o <constraints-file>"
      log_step "[dry-run] Would execute: uv tool install --force --python >=3.12 --constraints <constraints-file> ${SOURCE_SPEC}"
      log_step "[dry-run] Would verify installed binary with: localcolab --version"
      log_step "[dry-run] No files or environments were modified."
      exit 0
    fi
    CONSTRAINTS_FILE="$(mktemp)"
    trap 'rm -f "${CONSTRAINTS_FILE:-}"' EXIT
    EXPORT_CMD=(
      uv export --frozen --no-dev --no-hashes --no-emit-project
      --project "${SOURCE_SPEC}" -o "${CONSTRAINTS_FILE}"
    )
    log_step "Running: ${EXPORT_CMD[*]}"
    if ! "${EXPORT_CMD[@]}"; then
      fail_with_manual "Command failed: ${EXPORT_CMD[*]}"
    fi
    INSTALL_CMD=(
      uv tool install --force --python ">=3.12"
      --constraints "${CONSTRAINTS_FILE}" "${SOURCE_SPEC}"
    )
  else
    INSTALL_CMD=(uv tool install --force --python ">=3.12" "${SOURCE_SPEC}")
  fi
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  log_step "[dry-run] Would execute: ${INSTALL_CMD[*]}"
  log_step "[dry-run] Would verify installed binary with: localcolab --version"
  log_step "[dry-run] No files or environments were modified."
  exit 0
fi

log_step "Running: ${INSTALL_CMD[*]}"
if ! "${INSTALL_CMD[@]}"; then
  fail_with_manual "Command failed: ${INSTALL_CMD[*]}"
fi

# Step 5: Verify installed `localcolab` binary without modifying shell configuration
log_step "Step 5/5: Verifying installed 'localcolab' command..."
resolve_installed_bin() {
  if [[ "${SELECTED_METHOD}" == "uv" ]]; then
    if [[ -n "${UV_TOOL_BIN_DIR:-}" && -x "${UV_TOOL_BIN_DIR}/localcolab" ]]; then
      printf '%s\n' "${UV_TOOL_BIN_DIR}/localcolab"
      return 0
    fi
    if command -v localcolab >/dev/null 2>&1; then
      command -v localcolab
      return 0
    fi
    local uv_bin_dir
    uv_bin_dir="$(uv tool dir --bin 2>/dev/null || true)"
    if [[ -n "${uv_bin_dir}" && -x "${uv_bin_dir}/localcolab" ]]; then
      printf '%s\n' "${uv_bin_dir}/localcolab"
      return 0
    fi
  else
    if [[ -n "${PIPX_BIN_DIR:-}" && -x "${PIPX_BIN_DIR}/localcolab" ]]; then
      printf '%s\n' "${PIPX_BIN_DIR}/localcolab"
      return 0
    fi
    if command -v localcolab >/dev/null 2>&1; then
      command -v localcolab
      return 0
    fi
  fi

  if [[ -x "${HOME}/.local/bin/localcolab" ]]; then
    printf '%s\n' "${HOME}/.local/bin/localcolab"
    return 0
  fi
  return 1
}

LOCALCOLAB_BIN="$(resolve_installed_bin || true)"
if [[ -z "${LOCALCOLAB_BIN}" ]]; then
  fail_with_manual "Installation finished, but the 'localcolab' executable could not be located."
fi

INSTALLED_VERSION="$("${LOCALCOLAB_BIN}" --version)" || fail_with_manual "Failed to run '${LOCALCOLAB_BIN} --version'."
log_step "Verified: ${INSTALLED_VERSION} (${LOCALCOLAB_BIN})"

RESOLVED_COLAB=""
if command -v colab >/dev/null 2>&1; then
  RESOLVED_COLAB="$(command -v colab)"
else
  LOCALCOLAB_REAL_DIR="$(dirname "$(readlink -f "${LOCALCOLAB_BIN}" 2>/dev/null || printf '%s' "${LOCALCOLAB_BIN}")")"
  if [[ -x "${LOCALCOLAB_REAL_DIR}/colab" ]]; then
    RESOLVED_COLAB="${LOCALCOLAB_REAL_DIR}/colab"
  fi
fi
if [[ -n "${RESOLVED_COLAB}" ]]; then
  log_step "Verified google-colab-cli: ${RESOLVED_COLAB}"
else
  log_step "WARNING: 'colab' (google-colab-cli) was not found on PATH or beside '${LOCALCOLAB_BIN}'."
  log_step "If 'localcolab run' reports colab_cli_missing, reinstall with: ${SELECTED_METHOD} install --force localcolab"
fi

BIN_DIR="$(dirname "${LOCALCOLAB_BIN}")"
if ! command -v localcolab >/dev/null 2>&1; then
  log_step "PATH note: '${BIN_DIR}' is not currently on your PATH."
  log_step "No shell profile files were modified. To use 'localcolab' directly, add it to PATH:"
  printf '  export PATH="%s:$PATH"\n' "${BIN_DIR}"
fi

log_step "Installation complete."
log_step "Next: run 'localcolab --help' or 'localcolab run <hugging-face-model-url>'."
