@echo off
setlocal
cd /d "%~dp0"
if not defined ANALYTICS_PORT set "ANALYTICS_PORT=8779"
if not defined ANALYTICS_PYTHON (
  if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv
    if errorlevel 1 goto failed
  )
  set "ANALYTICS_PYTHON=.venv\Scripts\python.exe"
)
"%ANALYTICS_PYTHON%" -c "import app, shap, openpyxl, xlrd" >nul 2>&1
if errorlevel 1 (
  "%ANALYTICS_PYTHON%" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)
docker image inspect analytics-python:7 >nul 2>&1
if errorlevel 1 echo Docker image unavailable. General Python analysis requires Docker. See README.
echo Open http://127.0.0.1:%ANALYTICS_PORT%/ in Chrome or Edge. Press Ctrl+C to stop.
"%ANALYTICS_PYTHON%" -m uvicorn app:app --host 127.0.0.1 --port "%ANALYTICS_PORT%" --no-access-log
if not errorlevel 1 exit /b 0
:failed
echo Check Python 3.13, dependencies and port availability.
pause
exit /b 1
