@echo off
REM UAV Project: check Python, run the unit tests, then analyse a sample drone video.
REM Double-click this file in File Explorer, or run it from the VS Code terminal.
cd /d "%~dp0"
title UAV Project - tests

echo ==================================================
echo  Step 1 of 3: Python and libraries
echo ==================================================
REM Use the first Python that already has the libraries the project needs.
set "PY="
for %%P in ("python" "py -3") do (
  if not defined PY (
    %%~P -c "import ultralytics, torch, cv2, scipy, yaml" >nul 2>nul && set "PY=%%~P"
  )
)
if defined PY goto :found
if exist "venv\Scripts\python.exe" (
  "venv\Scripts\python.exe" -c "import ultralytics, torch, cv2, scipy, yaml" >nul 2>nul && set "PY=venv\Scripts\python.exe"
)
if defined PY goto :found

REM No ready Python: make a private environment for the project and install the libraries once.
set "BASE="
for %%P in ("python" "py -3") do (
  if not defined BASE (
    %%~P -c "import sys" >nul 2>nul && set "BASE=%%~P"
  )
)
if not defined BASE (
  echo Python is not installed. Install it from https://www.python.org and tick "Add python.exe to PATH".
  goto :fail
)
echo Some libraries are missing. Installing them now, this takes a few minutes the first time...
if not exist "venv\Scripts\python.exe" %BASE% -m venv venv || goto :fail
"venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
set "PY=venv\Scripts\python.exe"

:found
%PY% -c "import sys, ultralytics, torch; print('Python', sys.version.split()[0], '| ultralytics', ultralytics.__version__, '| torch', torch.__version__)"

echo.
echo ==================================================
echo  Step 2 of 3: Unit tests (tracker, accuracy, video type, inputs, automation)
echo ==================================================
%PY% -m unittest discover -s tests -v || goto :fail

echo.
echo ==================================================
echo  Step 3 of 3: Detect and track objects in a sample drone video
echo ==================================================
if not exist "samples\V_DRONE_001.mp4" (
  echo No sample video found. Put a video in the "samples" folder or run: run.bat analyse your_video.mp4
  goto :end
)
%PY% uav_project.py analyse samples\V_DRONE_001.mp4 || goto :fail
echo.
echo All done. The results are in the "runs" folder.

:end
pause
exit /b 0

:fail
echo.
echo Something failed. Take a screenshot of this window and send it.
pause
exit /b 1
