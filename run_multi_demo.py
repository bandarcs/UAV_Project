# عرض الكشف والتتبّع على فيديوهات فيها أكثر من جسم. من VS Code افتح هذا الملف واضغط زر التشغيل ▶.
# four_jets و formation_sunset: تصوير حقيقي لعدة طيارات. ملفات MIX: فيديوهات مركّبة من Halmstad (جسم ملصوق في فيديو ثاني).
import subprocess  # تشغيل البرنامج الرئيسي.
import sys  # مسار بايثون الحالي.
from pathlib import Path  # المسارات.

ROOT = Path(__file__).resolve().parent  # مجلد المشروع.
VIDEOS = [  # الفيديوهات بالترتيب.
    "samples/multi/four_jets.mp4",  # أربع طيارات مع بعض.
    "samples/multi/formation_sunset.mp4",  # تشكيل طيارات بعيد وقت الغروب.
    "samples/mixed/MIX_airplane_helicopter.mp4",  # طيارة وهليكوبتر.
    "samples/mixed/MIX_airplane_bird.mp4",  # طيارة وطير.
    "samples/mixed/MIX_airplane_drone.mp4",  # طيارة ودرون.
    "samples/mixed/MIX_all_four.mp4",  # الأربع فئات مع بعض.
]

for rel in VIDEOS:  # كل فيديو بنافذة الأدمن: Q يوقف، والمسافة توقف مؤقت.
    print("\n===", rel, "===")  # اسم الفيديو.
    subprocess.run([sys.executable, str(ROOT / "uav_project.py"), "replay", str(ROOT / rel), "--show", "--no-open"], cwd=ROOT)  # تشغيل بالسرعة الحقيقية مع العرض.
print("\nAll done. Results are in the runs folder.")  # النهاية.
