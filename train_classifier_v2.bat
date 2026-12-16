@echo off
REM Re-train only the civil/military classifier (after adding more data).
REM Run train_new_classes.bat first: it installs Python and the libraries.
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Run train_new_classes.bat first.
  pause
  exit /b 2
)
"venv\Scripts\python.exe" -m pip install -q pyarrow
"venv\Scripts\python.exe" tools\new_classes.py all --only classifier %*
set "status=%errorlevel%"
pause
exit /b %status%
