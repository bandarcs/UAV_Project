# ملف الإعدادات المشتركة: كل الثوابت التي تستخدمها بقية ملفات النظام موجودة هنا في مكان واحد،
# فإذا أردنا تغيير قيمة (مثل حد الثقة أو أحجام الصور) نغيّرها هنا فقط.
"""Shared settings: target classes, policy constants, paths and dataset references."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # مجلد المشروع الرئيسي، تُبنى منه كل المسارات الأخرى.

# Unified label space. The order is the class id used inside the system and in the trained models.
CLASSES = ["airplane", "helicopter", "drone", "bird"]  # الفئات الأربع التي يكشفها النظام، وترتيبها هو رقم الفئة داخل النماذج المدرّبة.
CLASS_ID = {name: index for index, name in enumerate(CLASSES)}  # قاموس يحوّل اسم الفئة إلى رقمها، مثلاً drone ← 2.

# تربط هذه القائمة أسماء النماذج المختلفة باسم موحّد. مثال ذلك تخزين aeroplane باسم airplane في النتائج.
TARGET_ALIASES = {
    "airplane": {"airplane", "aeroplane", "aircraft", "plane"},
    "helicopter": {"helicopter", "chopper"},
    "drone": {"drone", "uav", "quadcopter", "quadrotor"},
    "bird": {"bird"},
}

# سياسة التشغيل: القيم التي يعتمد عليها مدير النماذج عند اختيار النموذج وحجم الصورة وعدد الإطارات.
POLICY = {
    "version": "adaptive-policy-v6",  # رقم نسخة السياسة، يُكتب في ملفات النتائج لمعرفة الإعدادات التي أنتجتها.
    "max_analysis_fps": 30,  # أقصى عدد إطارات يحللها النظام في الثانية.
    "confidence": 0.25,  # أقل درجة ثقة يُقبل عندها الكشف؛ أي مربع ثقته أقل من 25% يُهمل.
    "nms_iou": 0.5,  # إذا تداخل مربعان بأكثر من 50% يُحذف الأضعف (إزالة التكرار NMS).
    # إزالة التكرار بين الفئات المختلفة أيضاً، حتى لا يظهر الجسم الواحد بمربعين.
    "class_agnostic_nms": True,       # one object = one box, even if two classes score on it
    "sample_fractions": [0.1, 0.5, 0.9],  # مواضع العيّنات (10% و50% و90% من الفيديو) لفحص نوع الكاميرا وإضاءة المقطع.
    # أحجام الصورة التي تُجرَّب للنماذج التي ليس لها نتائج تحقق.
    "sizes": [640, 960, 1280],        # sizes tried for models that have no labelled validation
    "validation_sizes": [256, 320, 416, 512, 640, 960, 1280],  # أحجام الصورة التي قيست عليها النماذج المدرّبة في ملف التحقق.
    "timing_margin": 1.25,  # هامش أمان 25% عند حساب هل يكفي وقت الجهاز لتحليل الإطار.
    "schedule_window": 20,  # عدد القياسات الأخيرة التي يُحسب منها متوسط سرعة الجهاز.
    "output_long_edge": 1280,  # أطول ضلع للفيديو الناتج بالبكسل.
    # البقاء على الإعداد نفسه 30 إطاراً محللاً على الأقل قبل تغييره، حتى لا يتذبذب النظام.
    "dwell_frames": 30,               # analysed frames to stay on a configuration (hysteresis)
    # نسبة الدقة المفقودة عن كل إطار يُتخطى (3%)، وقد قيست على 11 فيديو تحقق.
    "stride_penalty": 0.03,           # relative accuracy lost per skipped frame: 0.029 measured on 11 validation
                                      # videos (docs/stride_penalty.json, tools/calibrate_stride_penalty.py)
    # إذا تغيّر بطء الجهاز بمقدار 1.3 مرة يعيد النظام القرار فوراً.
    "load_change": 1.3,               # re-decide at once when the measured slowdown changes by this factor
    "small_object_px": 32,  # الجسم الذي حجمه أقل من 32 بكسل يُعدّ صغيراً.
    "small_ratio": 0.5,  # إذا كان نصف الأجسام أو أكثر صغيرة يميل النظام إلى صورة أكبر.
    "low_confidence": 0.35,  # متوسط ثقة أقل من 35% يعني أن الكشف ضعيف.
    "low_confidence_frames": 15,  # عدد الإطارات المتتالية بثقة ضعيفة قبل أن يغيّر النظام إعداده.
    "dark_brightness": 70,  # المشهد الذي متوسط سطوعه أقل من 70 يُعدّ مظلماً فيُحسَّن تباينه (CLAHE).
    # إذا كان تشبّع الألوان أقل من 2 فالفيديو حراري (رمادي)، وإلا فهو فيديو عادي.
    "infrared_saturation": 2.0,       # grey-scale thermal video has saturation 0; the greyest visible
                                      # Halmstad clip (overcast sky) still has 8.6 (60 + 60 clips measured)
}

# لون مربع كل فئة في الفيديو الناتج (بترتيب BGR الذي تستخدمه مكتبة OpenCV).
COLORS = {  # BGR, one strong colour per class on the annotated video (readable on sky and on thermal images)
    "airplane": (255, 144, 30),    # blue
    "helicopter": (0, 170, 255),   # orange
    "drone": (80, 40, 235),        # red
    "bird": (90, 200, 40),         # green
}

# مقطع Halmstad التجريبي الذي يُستخدم عندما يترك المستخدم مسار الفيديو فارغاً.
DEMO = ROOT / "datasets" / "Halmstad" / "reference_samples" / "V_AIRPLANE_001.mp4"
DATASET_COMMIT = "442d0c6750708cc221636f7a1fd31cbd8cb0aeb8"  # نسخة قاعدة البيانات المعتمدة على GitHub، حتى تبقى المراجع ثابتة.
DATASET = "https://github.com/DroneDetectionThesis/Drone-detection-dataset"
CLIP_SOURCE = f"{DATASET}/blob/{DATASET_COMMIT}/Data/Video_V"
DEMO_URL = f"{CLIP_SOURCE}/{DEMO.name}"
PAPER = "https://doi.org/10.1016/j.dib.2021.107521"  # رابط الورقة العلمية لقاعدة بيانات Halmstad.
# المقاطع المرجعية: لكل مقطع حجمه بالبايت وبصمته SHA-256 للتأكد أنه الملف الصحيح وغير معدّل.
REFERENCE_CLIPS = {
    "V_AIRPLANE_001.mp4": (213050, "6bb61e33c12f48a19dcfb77293ac000626c18a18326957ead37101d31c91a143"),
    "V_BIRD_001.mp4": (331120, "062059c958360e552fa475f73ad32431441abc3970939e6a12f464a76d1095bf"),
    "V_DRONE_001.mp4": (144518, "9db5a800377c01db8369dfba808d400ca52cd393e0a32850e1d20a4861eaecbe"),
    "V_HELICOPTER_001.mp4": (351761, "027e197f3c7872b495163bd30eb39c7b8fef4c4aef15cee01f170da46825046c"),
}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}  # امتدادات ملفات الفيديو التي يقبلها النظام.
WEIGHT_PATTERNS = ("yolov8*.pt", "yolo11*.pt", "yolo26*.pt")  # أسماء ملفات النماذج التي يبحث عنها مدير النماذج في مجلد weights.
