$ErrorActionPreference = "Stop"

# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File .\run_train.ps1

# IMPORTANT:
# On Windows, Prophet may fail to install if the venv path is too long.
# So we create the venv in a short path (C:\venv_forecasting_cs) by default.

$VENV_DIR = "C:\venv_forecasting_cs"

python -m pip install -U virtualenv
if (-not (Test-Path -Path $VENV_DIR)) {
  python -m virtualenv $VENV_DIR
}

& "$VENV_DIR\Scripts\python.exe" -m pip install --upgrade pip
& "$VENV_DIR\Scripts\python.exe" -m pip install -r .\requirements.txt

# Quick run (trains a small subset of states). For all states, pass: --max-states 0
& "$VENV_DIR\Scripts\python.exe" .\train.py --data .\data\sales.xlsx --max-states 2
