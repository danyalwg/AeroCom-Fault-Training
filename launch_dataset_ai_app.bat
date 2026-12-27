@echo off
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
python -B main.py
if errorlevel 1 (
  echo.
  echo The Dataset and AI Model app failed to start.
  echo Check startup_error.log in this folder and the newest run log under runs.
  pause
)
