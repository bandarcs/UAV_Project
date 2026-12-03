# تشغيل اختبارات النظام ثم تحليل فيديو تجريبي. من VS Code افتح هذا الملف واضغط زر التشغيل ▶ فوق يمين.
import importlib.util  # نعرف هل المكتبة موجودة.
import subprocess  # تشغيل البرنامج الرئيسي.
import sys  # مسار بايثون الحالي.
import unittest  # مكتبة الاختبارات.
from pathlib import Path  # التعامل مع المسارات.

ROOT = Path(__file__).resolve().parent  # مجلد المشروع.
sys.path.insert(0, str(ROOT))  # حتى تقدر الاختبارات تستورد مجلد uav.
VIDEOS = ["V_DRONE_001.mp4", "V_AIRPLANE_001.mp4", "V_HELICOPTER_001.mp4"]  # فيديوهات قصيرة مع ملفات الملصقات.

print("Python", sys.version.split()[0], "-", sys.executable)  # أي بايثون يشتغل.
NEEDED = {"cv2": "opencv-python", "torch": "torch", "ultralytics": "ultralytics", "scipy": "scipy", "yaml": "PyYAML", "PIL": "Pillow"}  # اسم المكتبة واسم تثبيتها.
missing = [pip_name for module, pip_name in NEEDED.items() if importlib.util.find_spec(module) is None]  # المكتبات الناقصة.
if missing:  # نثبّت الناقص فقط.
    print("Installing missing libraries:", ", ".join(missing))  # وش بيتثبت.
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)  # التثبيت.

print("\n=== Step 1 of 2: unit tests ===")  # الخطوة الأولى.
suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))  # كل ملفات test_*.py.
result = unittest.TextTestRunner(verbosity=2).run(suite)  # تشغيل مع اسم كل اختبار.
if not result.wasSuccessful():  # إذا فشل اختبار نوقف.
    sys.exit(1)  # نوقف.

print("\n=== Step 2 of 2: live detection and tracking (window: Q stops, Space pauses) ===")  # الخطوة الثانية.
for name in VIDEOS:  # كل فيديو بنافذة الأدمن: مربعات واسم الفئة ورقم التتبّع.
    print("\n---", name, "---")  # اسم الفيديو.
    done = subprocess.run([sys.executable, str(ROOT / "uav_project.py"), "replay", str(ROOT / "samples" / name), "--show", "--no-open"], cwd=ROOT)  # تشغيل بالسرعة الحقيقية مع العرض.
    if done.returncode != 0:  # إذا فشل نوقف.
        sys.exit(done.returncode)  # نوقف.
print("\nAll done. Results are in the runs folder.")  # النهاية.
