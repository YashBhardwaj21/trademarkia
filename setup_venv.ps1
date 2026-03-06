# setup_venv.ps1 — Windows PowerShell companion to setup_venv.sh
# Usage: powershell -ExecutionPolicy Bypass -File setup_venv.ps1

$ErrorActionPreference = "Stop"
$VenvDir = ".venv"

Write-Host "==> Creating virtual environment in $VenvDir/ ..."
python -m venv $VenvDir

Write-Host "==> Activating environment and upgrading pip ..."
& "$VenvDir\Scripts\Activate.ps1"
pip install --upgrade pip --quiet

Write-Host "==> Installing dependencies from requirements.txt ..."
pip install -r requirements.txt

Write-Host ""
Write-Host "✅  Environment ready."
Write-Host "    Activate with:  .venv\Scripts\Activate.ps1"
Write-Host "    Then run:       python scripts/preprocess.py"
