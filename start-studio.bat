@echo off
setlocal
cd /d "%~dp0"
rem First run: make .venv and install the requirements. Later runs start the studio directly.
if not exist ".venv\installed.txt" (
  if not exist ".venv\Scripts\python.exe" (
    echo Creating a Python environment in .venv ...
    py -3 -m venv .venv 2>nul || python -m venv .venv
  )
  if not exist ".venv\Scripts\python.exe" (
    echo Python 3.10 or newer is needed: https://www.python.org/downloads/
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Installing the requirements failed; see the messages above.
    pause
    exit /b 1
  )
  echo ok> ".venv\installed.txt"
)
rem Extra arguments are passed on, e.g.  start-studio.bat --device cuda
".venv\Scripts\python.exe" -m dreamdraw studio %*
pause
