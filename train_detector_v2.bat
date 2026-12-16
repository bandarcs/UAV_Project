@echo off
REM Re-train only the six-class detector (after adding more data such as Halmstad or missiles).
REM Run train_new_classes.bat first: it installs Python and the libraries.
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Run train_new_classes.bat first.
  pause
  exit /b 2
)
"venv\Scripts\python.exe" tools\new_classes.py all --only detector %*
set "status=%errorlevel%"
pause
exit /b %status%
