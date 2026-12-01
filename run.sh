#!/usr/bin/env bash
# macOS / Linux launcher (same as run.bat on Windows). First time:
#   python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
cd "$(dirname "$0")" || exit 1
if [ ! -x "venv/bin/python" ]; then
  echo "Set up Python first:  python3 -m venv venv && ./venv/bin/pip install -r requirements.txt"
  exit 2
fi
exec ./venv/bin/python uav_project.py "$@"
