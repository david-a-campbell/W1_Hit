#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV="$DIR/.venv"
REQ="$SCRIPT_DIR/requirements.txt"
RUNTIME_DIR="$HOME/Library/Application Support/W1 Hit/Source Runtime"
PREFERRED_PYTHON=3.11
PYTHON_CANDIDATES=(
  "/opt/homebrew/bin/python3.11" "/usr/local/bin/python3.11" "python3.11"
  "/opt/homebrew/opt/python@3.11/bin/python3.11" "/usr/local/opt/python@3.11/bin/python3.11"
  "/opt/homebrew/opt/python@3.11/libexec/bin/python3" "/usr/local/opt/python@3.11/libexec/bin/python3"
  "/opt/homebrew/bin/python3.10" "/usr/local/bin/python3.10" "python3.10"
  "/opt/homebrew/opt/python@3.10/bin/python3.10" "/usr/local/opt/python@3.10/bin/python3.10"
  "/opt/homebrew/opt/python@3.10/libexec/bin/python3" "/usr/local/opt/python@3.10/libexec/bin/python3"
  "/opt/homebrew/bin/python3.12" "/usr/local/bin/python3.12" "python3.12"
  "/opt/homebrew/opt/python@3.12/bin/python3.12" "/usr/local/opt/python@3.12/bin/python3.12"
  "/opt/homebrew/opt/python@3.12/libexec/bin/python3" "/usr/local/opt/python@3.12/libexec/bin/python3"
  "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3" "/Library/Frameworks/Python.framework/Versions/3.10/bin/python3" "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
  "python3"
)

pause_on_error() {
  local code=$?
  if [ "$code" -ne 0 ]; then
    echo
    echo "Installation did not complete. See the error above."
    echo "Press Return to close this window."
    read -r _ || true
  fi
  exit "$code"
}
trap pause_on_error EXIT

print_header() {
  echo "W1 Hit installer"
  echo "Device dir: $DIR"
  echo
}

is_blocked_python() {
  local p="${1:-}"
  case "$p" in
    *conda*|*Conda*|*anaconda*|*Anaconda*|*miniconda*|*Miniconda*|*mambaforge*|*Mambaforge*|*miniforge*|*Miniforge*) return 0 ;;
    *) return 1 ;;
  esac
}

version_ok() {
  "$1" - <<'PYCODE' >/dev/null 2>&1
import sys
major, minor = sys.version_info[:2]
raise SystemExit(0 if major == 3 and 10 <= minor <= 12 else 1)
PYCODE
}

python_version() {
  "$1" - <<'PYCODE'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
PYCODE
}

python_executable() {
  "$1" - <<'PYCODE'
import sys
print(sys.executable)
PYCODE
}

find_python() {
  local candidate candidate_path resolved

  if [ "${PYTHON:-}" != "" ]; then
    if [ ! -x "$PYTHON" ]; then
      echo "ERROR: PYTHON was set, but it is not executable: $PYTHON" >&2
      return 1
    fi
    resolved="$(python_executable "$PYTHON" 2>/dev/null || echo "$PYTHON")"
    if is_blocked_python "$resolved"; then
      echo "ERROR: PYTHON points to an unsupported Python install: $resolved" >&2
      return 1
    fi
    if version_ok "$PYTHON"; then
      echo "$PYTHON"
      return 0
    fi
    echo "ERROR: PYTHON must be Python 3.10, 3.11, or 3.12: $PYTHON" >&2
    return 1
  fi

  for candidate in "${PYTHON_CANDIDATES[@]}"; do
    if command -v "$candidate" >/dev/null 2>&1; then
      candidate_path="$(command -v "$candidate")"
    elif [ -x "$candidate" ]; then
      candidate_path="$candidate"
    else
      continue
    fi

    resolved="$(python_executable "$candidate_path" 2>/dev/null || echo "$candidate_path")"
    if ! is_blocked_python "$resolved" && version_ok "$candidate_path"; then
      echo "$candidate_path"
      return 0
    fi
  done

  return 1
}

install_managed_python() {
  local uv="$RUNTIME_DIR/bin/uv"
  local installer

  if [ ! -x "$uv" ]; then
    echo "Setting up W1 Hit's Python installer..." >&2
    installer="$(mktemp -t w1-hit-uv)" || return 1
    if ! curl -fsSL --retry 3 https://astral.sh/uv/install.sh -o "$installer" ||
       ! UV_UNMANAGED_INSTALL="$RUNTIME_DIR/bin" /bin/sh "$installer" >&2; then
      rm -f "$installer"
      return 1
    fi
    rm -f "$installer"
  fi

  export UV_PYTHON_INSTALL_DIR="$RUNTIME_DIR/python"
  "$uv" --no-config python install --no-bin "$PREFERRED_PYTHON" >&2 || return 1
  "$uv" --no-config python find --managed-python --no-project "$PREFERRED_PYTHON"
}

print_header

unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE _CE_CONDA _CE_M PYTHONHOME || true
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -f "$REQ" ]; then
  echo "ERROR: requirements.txt not found at: $REQ"
  echo "Make sure this installer is in the same folder as requirements.txt."
  exit 1
fi

if [ -d "$VENV" ]; then
  VENV_EXE="$("$VENV/bin/python" -c 'import sys; print(sys._base_executable)' 2>/dev/null || echo invalid)"
  if [ ! -x "$VENV/bin/python" ] || ! version_ok "$VENV/bin/python" || is_blocked_python "$VENV_EXE"; then
    echo "Existing virtual environment is incompatible. Recreating it..."
    rm -rf "$VENV"
  fi
fi

if [ ! -d "$VENV" ]; then
  if ! PY="$(find_python)"; then
    if [ -n "${PYTHON:-}" ]; then
      exit 1
    fi
    if ! PY="$(install_managed_python)"; then
      echo "ERROR: Could not set up Python $PREFERRED_PYTHON. Install Python $PREFERRED_PYTHON from python.org and run this installer again." >&2
      exit 1
    fi
  fi

  echo "Using Python: $PY ($(python_version "$PY"))"
  echo "Creating virtual environment..."
  "$PY" -m venv "$VENV"
fi

echo "Installing requirements..."
"$VENV/bin/python" -m pip install -r "$REQ"

echo "Verifying the MIDI dependencies and model..."
"$VENV/bin/python" -c 'import rtmidi'
W1_HIT_DEVICE_ROOT="$DIR" "$VENV/bin/python" "$DIR/w1_hit_infer/inference.py" --self-test

echo
echo "Done. You can now run the device."
trap - EXIT
exit 0
