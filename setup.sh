#!/usr/bin/env bash
# Projekt-Setup: im Repo-Root ausführen (kein zusätzlicher intero/-Unterordner).
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p config src/ingestion tests
python -m venv .venv

# Windows legt das venv unter Scripts/ an, Linux/macOS unter bin/
if [ -f .venv/Scripts/activate ]; then
  source .venv/Scripts/activate
else
  source .venv/bin/activate
fi

python -m pip install --upgrade pip
pip install -r requirements.txt
