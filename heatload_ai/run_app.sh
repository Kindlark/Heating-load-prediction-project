#!/usr/bin/env bash
# One-command launcher for Linux / WSL.
# Creates and uses .venv if the system Python is externally managed (PEP 668).
# Usage: ./run_app.sh   (or: PYTHON=/path/to/python ./run_app.sh)
set -euo pipefail

cd "$(dirname "$0")"

SYSTEM_PY="${PYTHON:-python3}"
if ! command -v "$SYSTEM_PY" >/dev/null 2>&1; then
  echo "Python 3 was not found (tried: $SYSTEM_PY). Set PYTHON=/path/to/python and try again." >&2
  exit 1
fi

deps_ok() {
  "$1" -c 'import streamlit, pandas, numpy, xgboost' >/dev/null 2>&1
}

VENV_DIR="${VENV_DIR:-.venv}"
VENV_PY="$VENV_DIR/bin/python"

if deps_ok "$SYSTEM_PY"; then
  PY="$SYSTEM_PY"
  echo "Using Python with dependencies already installed: $PY"
else
  if [ ! -x "$VENV_PY" ]; then
    echo "Creating virtual environment in $VENV_DIR..."
    if ! "$SYSTEM_PY" -m venv "$VENV_DIR"; then
      echo "Could not create a virtual environment. Install python3-venv / python3-full, e.g.:" >&2
      echo "  sudo apt install python3-venv python3-full" >&2
      exit 1
    fi
  fi
  PY="$VENV_PY"

  if ! deps_ok "$PY"; then
    echo "Installing dependencies into $VENV_DIR..."
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r requirements.txt
  fi
fi

URL="http://localhost:8501"
echo "Starting HeatLoad AI at $URL"

"$PY" -m streamlit run app/app.py --server.headless true --server.port 8501 "$@" &
SERVER_PID=$!

sleep 3
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
  open "$URL" >/dev/null 2>&1 || true
fi

echo "Press Ctrl+C to stop the server."
wait "$SERVER_PID"
