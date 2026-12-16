@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
cd /d "%ROOT%" || goto :fail

echo Digital ID Fraud Detector - one-time Windows setup
set "ARCH=%PROCESSOR_ARCHITEW6432%"
if not defined ARCH set "ARCH=%PROCESSOR_ARCHITECTURE%"
if /I not "%ARCH%"=="AMD64" (
  echo ERROR: This package requires 64-bit Windows on AMD64/x64. Detected: %ARCH%
  goto :fail
)

set "PYTHON="
where py >nul 2>&1
if not errorlevel 1 (
  py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)" >nul 2>&1
  if not errorlevel 1 set "PYTHON=py -3.12"
  if not defined PYTHON (
    py -3.11 -c "import sys; raise SystemExit(0 if sys.version_info[:2]==(3,11) else 1)" >nul 2>&1
    if not errorlevel 1 set "PYTHON=py -3.11"
  )
)
if not defined PYTHON (
  where python >nul 2>&1
  if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>&1
    if not errorlevel 1 set "PYTHON=python"
  )
)
if not defined PYTHON (
  echo ERROR: Install 64-bit Python 3.11 or 3.12 from python.org, then run this file again.
  goto :fail
)

echo Using %PYTHON%
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>&1
  if errorlevel 1 rmdir /s /q ".venv"
)
if not exist ".venv\Scripts\python.exe" (
  %PYTHON% -m venv ".venv"
  if errorlevel 1 (
    echo ERROR: Could not create the virtual environment.
    goto :fail
  )
)

set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip --disable-pip-version-check
if errorlevel 1 (
  echo ERROR: pip bootstrap failed. Check network access and try again.
  goto :fail
)
"%VENV_PY%" -m pip install -r requirements-lock.txt --disable-pip-version-check
if errorlevel 1 (
  echo ERROR: Dependency installation failed. Internet is required for first setup.
  goto :fail
)
"%VENV_PY%" -m pip check
if errorlevel 1 (
  echo ERROR: Dependency verification failed.
  goto :fail
)

echo Setup complete. Double-click RUN_APP.bat to start the jury demo.
pause
exit /b 0

:fail
echo.
echo Setup did not complete. Fix the message above and run SETUP_WINDOWS.bat again.
pause
exit /b 1