@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
cd /d "%ROOT%" || goto :fail
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
  echo ERROR: The environment is not installed. Run SETUP_WINDOWS.bat first.
  goto :fail
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8501/_stcore/health; if ($r.StatusCode -eq 200 -and $r.Content.Trim() -eq 'ok') { exit 0 } } catch {} exit 1" >nul 2>&1
if not errorlevel 1 (
  echo An instance is already running at http://127.0.0.1:8501
  start "" http://127.0.0.1:8501
  exit /b 0
)

echo Starting Digital ID Fraud Detector at http://127.0.0.1:8501
start "Digital ID Fraud Detector" cmd /k ""%VENV_PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false"
for /l %%N in (1,1,45) do (
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8501/_stcore/health; if ($r.StatusCode -eq 200 -and $r.Content.Trim() -eq 'ok') { exit 0 } } catch {} exit 1" >nul 2>&1
  if not errorlevel 1 (
    start "" http://127.0.0.1:8501
    echo Ready. The browser has been opened.
    exit /b 0
  )
  timeout /t 1 /nobreak >nul
)
echo ERROR: The app did not become ready. Run this file from a command prompt to see the server log.
goto :fail

:fail
pause
exit /b 1
