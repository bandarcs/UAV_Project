@echo off
REM Phase two: download the new data, then train the civil/military classifier and the six-class detector on the GPU.
REM Double-click this file. Progress is written to runs\new_classes\log.txt
cd /d "%~dp0"
setlocal
if not exist "runs\new_classes" mkdir "runs\new_classes"
set "SETUP_LOG=runs\new_classes\setup_log.txt"
echo [%date% %time%] start > "%SETUP_LOG%"

REM 1) Python: use the project venv if it exists, otherwise find or install Python 3.12.
set "PY=venv\Scripts\python.exe"
if exist "%PY%" goto have_venv
set "BASE_PY="
for %%P in ("%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%LOCALAPPDATA%\Programs\Python\Python311\python.exe") do if exist %%P set "BASE_PY=%%~P"
if not defined BASE_PY (
  echo Installing Python 3.12 ...
  echo [%date% %time%] installing Python 3.12 with winget >> "%SETUP_LOG%"
  winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements >> "%SETUP_LOG%" 2>&1
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "BASE_PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)
if not defined BASE_PY (
  echo Python could not be installed. Install Python 3.12 from python.org and run this file again.
  echo [%date% %time%] python missing >> "%SETUP_LOG%"
  pause
  exit /b 2
)
echo Creating the project environment (venv) ...
"%BASE_PY%" -m venv venv >> "%SETUP_LOG%" 2>&1

:have_venv
REM 2) Libraries: PyTorch with CUDA (for the NVIDIA GPU), then the project libraries.
"%PY%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 (
  echo Installing PyTorch with GPU support - this downloads about 3 GB ...
  echo [%date% %time%] installing torch cu128 >> "%SETUP_LOG%"
  "%PY%" -m pip install --upgrade pip >> "%SETUP_LOG%" 2>&1
  "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 >> "%SETUP_LOG%" 2>&1
)
echo Installing project libraries ...
"%PY%" -m pip install -r requirements.txt huggingface_hub roboflow pyarrow >> "%SETUP_LOG%" 2>&1
"%PY%" -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU)')" >> "%SETUP_LOG%" 2>&1
echo [%date% %time%] setup done >> "%SETUP_LOG%"

REM 3) Data + training + test results (docs\new_classes_results.json).
"%PY%" tools\new_classes.py all %*
set "status=%errorlevel%"
echo [%date% %time%] finished with code %status% >> "%SETUP_LOG%"
pause
exit /b %status%
