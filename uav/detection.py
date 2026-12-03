# ملف الكاشف: يحمّل نموذج YOLO ويشغّله على الإطار، ثم يحوّل أسماء فئات النموذج إلى فئاتنا الأربع.
from pathlib import Path  # للتعامل مع مسار ملف النموذج.

import cv2  # مكتبة OpenCV لمعالجة الصور.
import numpy as np  # مكتبة الحسابات على المصفوفات.

from .config import CLASS_ID, POLICY, TARGET_ALIASES  # الإعدادات المشتركة من ملف config.


def select_device(preference="auto"):  # تختار الجهاز الذي يشتغل عليه النموذج.
    import torch  # مكتبة PyTorch التي يعمل عليها YOLO.

    if preference and preference != "auto":  # إذا حدد المستخدم الجهاز بنفسه نستخدم اختياره.
        return preference  # نرجع الجهاز الذي اختاره.
    if torch.cuda.is_available():  # إذا يوجد كرت شاشة NVIDIA.
        return 0  # نستخدم أول كرت شاشة.
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():  # كرت شاشة جهاز ماك.
        return "mps"  # نستخدم كرت ماك.
    return "cpu"  # وإلا نستخدم المعالج.


def sync_device(device):  # تنتظر حتى ينهي كرت الشاشة عمله، حتى يكون الوقت المقاس صحيحاً.
    import torch  # مكتبة PyTorch.

    if device == "mps":  # كرت ماك.
        torch.mps.synchronize()  # انتظار انتهاء العمل.
    elif device != "cpu":  # كرت NVIDIA.
        torch.cuda.synchronize()  # انتظار انتهاء العمل.


def class_mapping(names):  # تربط رقم كل فئة في النموذج بإحدى فئاتنا الأربع، وتهمل الفئات الأخرى.
    pairs = names.items() if isinstance(names, dict) else enumerate(names)  # أزواج (رقم الفئة، اسمها).
    mapping = {}  # النتيجة: رقم الفئة في النموذج ← اسمها الموحّد.
    for index, name in pairs:  # نمر على كل فئة في النموذج.
        normal = str(name).strip().lower().replace("-", "").replace("_", "")  # توحيد كتابة الاسم: حروف صغيرة وبدون شرطات.
        for canonical, aliases in TARGET_ALIASES.items():  # نبحث في أسماء فئاتنا الأربع.
            if normal in aliases:  # إذا كان الاسم من أسماء هذه الفئة.
                mapping[int(index)] = canonical  # نحفظ الربط.
                break  # ننتقل للفئة التالية.
    return mapping  # مثال: نموذج COCO يعطي {4: "airplane", 14: "bird"}.


def apply_clahe(image):  # تحسين التباين في المشاهد المظلمة (CLAHE) دون تغيير الألوان.
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)  # تحويل الصورة إلى نظام LAB حيث L هي الإضاءة.
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[..., 0])  # تحسين قناة الإضاءة فقط.
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)  # إرجاع الصورة إلى ألوانها العادية.


def load_model(weights):  # تحمّل ملف النموذج (.pt) باستخدام مكتبة Ultralytics.
    from ultralytics import YOLO  # مكتبة YOLO.

    return YOLO(str(weights))  # النموذج جاهز للكشف.


class Detector:  # الكاشف: يأخذ إطاراً ويرجع المربعات ودرجة الثقة ورقم الفئة لكل جسم.
    def __init__(self, weights, imgsz=640, device="cpu", conf=None, model=None):  # تجهيز الكاشف مرة واحدة.
        self.weights = str(weights)  # مسار ملف النموذج.
        self.model = model if model is not None else load_model(weights)  # تحميل النموذج (أو استخدام نموذج محمّل).
        self.mapping = class_mapping(self.model.names)  # أي فئات النموذج تقابل فئاتنا.
        if not self.mapping:  # النموذج لا يعرف أي فئة من الفئات الأربع.
            raise ValueError(f"{Path(self.weights).name} has none of the airborne classes.")  # رسالة خطأ.
        self.to_unified = {k: CLASS_ID[v] for k, v in self.mapping.items()}  # رقم الفئة في النموذج ← رقمها عندنا.
        self.imgsz, self.device = int(imgsz), device  # حجم الصورة والجهاز.
        self.conf = POLICY["confidence"] if conf is None else conf  # حد الثقة (25% افتراضياً).

    @property  # تُقرأ مثل متغير: detector.supported_classes
    def supported_classes(self):  # الفئات التي يعرفها هذا النموذج.
        return sorted(set(self.mapping.values()))  # قائمة مرتبة بدون تكرار.

    def predict(self, frame, clahe=False):  # الكشف على إطار واحد.
        if clahe:  # إذا كان المشهد مظلماً.
            frame = apply_clahe(frame)  # نحسّن التباين أولاً.
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=POLICY["nms_iou"],  # تشغيل النموذج بحجم الصورة وحد الثقة.
                               classes=sorted(self.mapping), agnostic_nms=True,  # إزالة التكرار بين الفئات حتى لا يظهر الجسم بمربعين.
                               device=self.device, verbose=False)[0]  # على الجهاز المختار وبدون طباعة.
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)  # المربعات (x1, y1, x2, y2) بالبكسل.
        scores = r.boxes.conf.cpu().numpy().astype(np.float32)  # درجة الثقة لكل مربع.
        classes = np.array([self.to_unified[int(c)] for c in r.boxes.cls.int().cpu().numpy()], int)  # رقم الفئة عندنا.
        return boxes, scores, classes  # النتيجة الثلاثية لكل الأجسام في الإطار.
