# يفتح فيديو النتيجة (المربعات واسم الفئة ورقم التتبّع) في مشغل الفيديو. غيّر NAME لفيديو ثاني.
import os  # فتح الملف ببرنامج الويندوز.
import subprocess  # ماك ولينكس.
import sys  # نوع الجهاز.
from pathlib import Path  # المسارات.

NAME = "MIX_airplane_helicopter"  # بداية اسم مجلد النتيجة داخل runs.
ROOT = Path(__file__).resolve().parent  # مجلد المشروع.
runs = sorted((ROOT / "runs").glob(f"{NAME}_*"), key=lambda p: p.stat().st_mtime)  # كل التشغيلات لهذا الفيديو.
if not runs:  # ما فيه نتيجة.
    sys.exit(f"No results for {NAME}. Run run_multi_demo.py first.")  # رسالة.
video = runs[-1] / "annotated.mp4"  # آخر نتيجة.
print("Opening", video)  # المسار.
if sys.platform == "win32":  # ويندوز.
    os.startfile(str(video))  # يفتح بمشغل الفيديو.
else:  # ماك أو لينكس.
    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(video)])  # يفتح الملف.
