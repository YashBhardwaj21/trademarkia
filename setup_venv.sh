#!/usr/bin/env bash
# setup_venv.sh — creates and populates a virtual environment for this project.
# Usage:
#   bash setup_venv.sh            (Linux / macOS)
#   powershell -File setup_venv.ps1  (Windows — see companion script)

set -e   # exit immediately on any error

VENV_DIR=".venv"

echo "==> Creating virtual environment in ${VENV_DIR}/ ..."
python -m venv "${VENV_DIR}"

echo "==> Activating environment and upgrading pip ..."
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip --quiet

echo "==> Installing dependencies from requirements.txt ..."
pip install -r requirements.txt

echo ""
echo "✅  Environment ready."
echo "    Activate with:  source .venv/bin/activate"
echo "    Then run:       python scripts/preprocess.py"
