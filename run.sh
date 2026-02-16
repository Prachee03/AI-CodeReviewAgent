#!/usr/bin/env bash
# Run the Code Review Agent app using the project's venv (avoids x86_64 / arm64 mismatch on Mac).
cd "$(dirname "$0")"
if [[ ! -d .venv ]]; then
  echo "Creating venv and installing dependencies..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/streamlit run app.py "$@"
