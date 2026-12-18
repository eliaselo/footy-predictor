@echo off
rem Double-click to open the footy dashboard. First run installs everything (a few minutes).
cd /d "%~dp0"
if not exist .venv (
  echo First run: setting up Python packages, this takes a few minutes...
  python -m venv .venv || (echo Python is not installed. Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH". & pause & exit /b 1)
)
.venv\Scripts\python -m pip install -q -r requirements.txt
rem Only this computer can open the dashboard. To use it from your phone on a trusted Wi-Fi, add --phone to the next line.
.venv\Scripts\python -m footy app
pause
