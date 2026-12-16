@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please install the project environment first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8775/ in Chrome or Edge. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8775 --no-access-log
if errorlevel 1 pause
