#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "=================================================="
echo " AI Study & Knowledge Assistant (Easy Launcher)"
echo "=================================================="

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment in .venv..."
  "$PYTHON_BIN" -m venv .venv
fi

echo "Installing/verifying dependencies..."
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt -q

echo "Starting AI Study & Knowledge Assistant..."
echo "Open http://127.0.0.1:7860 in your browser."
exec .venv/bin/python app.py "$@"
