#!/bin/bash
# Double-click (Mac) or run `bash start-dashboard.command` (Linux) to open the footy dashboard.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "First run: setting up Python packages, this takes a few minutes..."
  python3 -m venv .venv || { echo "Python 3 is not installed: https://www.python.org/downloads/"; read -r; exit 1; }
fi
.venv/bin/python -m pip install -q -r requirements.txt
# Only this computer can open the dashboard. To use it from your phone on a trusted Wi-Fi, add --phone to the next line.
.venv/bin/python -m footy app
