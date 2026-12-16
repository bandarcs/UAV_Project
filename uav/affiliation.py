# ملف المرحلة الثانية: بعد ما يكشف النظام طيارة أو هليكوبتر، نقص صورتها ونصنّفها مدني أو عسكري.
# النموذج هنا نموذج تصنيف صغير (YOLO11n-cls) يأخذ صورة الجسم المقصوصة ويرجع واحدة من خمس فئات.
from collections import Counter, deque  # العداد وقائمة بطول ثابت لتصويت الأغلبية.
from pathlib import Path  # للتعامل مع مسار النموذج.

from .config import AFFILIATION, CLASSES, ROOT  # الإعدادات المشتركة.

# فئات نموذج التصنيف وما تعنيه: (الانتماء، النوع).
CLASSIFIER_CLASSES = {
    "civil_plane": ("civil", "airplane"),  # طيارة مدنية (ركاب أو شحن).
    "military_plane": ("military", "airplane"),  # طيارة عسكرية (مقاتلة، نقل عسكري، قاذفة).
    "civil_helicopter": ("civil", "helicopter"),  # هليكوبتر مدني (إسعاف، شرطة، نقل).
    "military_helicopter": ("military", "helicopter"),  # هليكوبتر عسكري (هجومي أو نقل عسكري).
    "military_uav": ("military", "fixed_wing_uav"),  # مسيّرة عسكرية بجناح ثابت.
}  # نهاية القاموس.

LABELS_AR = {"civil": "مدني", "military": "عسكري", "unknown": "غير محدد"}  # الكلمة العربية لكل نتيجة (للتقارير).
LABELS_EN = {"civil": "Civil", "military": "Military", "unknown": "Unknown"}  # الكلمة الإنجليزية (تُكتب على الفيديو).


def affiliation_of(class_name):  # تحوّل اسم فئة التصنيف إلى مدني أو عسكري.
    return CLASSIFIER_CLASSES.get(class_name, ("unknown", None))[0]  # أي اسم غير معروف يصير "غير محدد".


def crop_box(frame, box, pad=0.10):  # تقص الجسم من الإطار مع هامش 10% حوله حتى لا تنقطع الأجنحة.
    h, w = frame.shape[:2]  # أبعاد الإطار.
    x1, y1, x2, y2 = (float(v) for v in box)  # زوايا المربع.
    bw, bh = x2 - x1, y2 - y1  # عرض المربع وارتفاعه.
    x1, y1 = max(0, int(x1 - bw * pad)), max(0, int(y1 - bh * pad))  # الزاوية العليا مع الهامش (داخل الإطار).
    x2, y2 = min(w, int(x2 + bw * pad)), min(h, int(y2 + bh * pad))  # الزاوية السفلى مع الهامش.
    return frame[y1:y2, x1:x2]  # الصورة المقصوصة.


class Vote:  # تصويت الأغلبية لجسم واحد: نحفظ آخر النتائج ونرجع الأكثر تكراراً.
    def __init__(self, size):  # size = عدد النتائج المحفوظة.
        self.history = deque(maxlen=size)  # قائمة تحذف الأقدم تلقائياً.

    def add(self, label):  # نضيف نتيجة جديدة.
        self.history.append(label)  # الإضافة.

    def result(self):  # الأغلبية، و"غير محدد" إذا ما فيه نتائج مؤكدة.
        known = [x for x in self.history if x != "unknown"]  # النتائج المؤكدة فقط.
        if not known:  # ما فيه أي نتيجة مؤكدة.
            return "unknown"  # غير محدد.
        return Counter(known).most_common(1)[0][0]  # الأكثر تكراراً.


class AffiliationClassifier:  # المصنّف: يأخذ الإطار والأجسام المتتبَّعة ويضيف لكل طيارة أو هليكوبتر: مدني أو عسكري.
    def __init__(self, weights=None, device="cpu", model=None):  # تجهيز المصنّف مرة واحدة.
        self.weights = Path(weights) if weights else ROOT / AFFILIATION["weights"]  # مسار النموذج.
        if model is None:  # ما أعطانا نموذجاً جاهزاً (الاختبارات تعطي نموذجاً وهمياً).
            from ultralytics import YOLO  # مكتبة YOLO.
            model = YOLO(str(self.weights))  # تحميل نموذج التصنيف.
        self.model, self.device = model, device  # النموذج والجهاز.
        self.names = {int(k): v for k, v in dict(model.names).items()}  # رقم الفئة ← اسمها.
        self.targets = {CLASSES.index(c) for c in AFFILIATION["applies_to"]}  # أرقام الفئات التي نصنّفها (طيارة وهليكوبتر).
        self.votes = {}  # رقم التتبع ← تصويته.
        self.calls = 0  # كم مرة استدعينا المصنّف (للتقرير).

    @classmethod  # دالة تنشئ المصنّف فقط إذا كان ملف النموذج موجوداً.
    def if_available(cls, device="cpu"):  # إذا ما دربنا المصنّف بعد، النظام يشتغل بدونه عادي.
        path = ROOT / AFFILIATION["weights"]  # مسار النموذج.
        return cls(path, device) if path.exists() else None  # المصنّف أو لا شيء.

    def classify_crop(self, crop):  # تصنيف صورة جسم واحد: ترجع (مدني/عسكري/غير محدد، الثقة، اسم الفئة).
        if crop is None or crop.size == 0 or min(crop.shape[:2]) < AFFILIATION["min_side_px"]:  # الجسم صغير جداً.
            return "unknown", 0.0, None  # غير محدد بدل التخمين.
        r = self.model.predict(crop, imgsz=224, device=self.device, verbose=False)[0]  # تشغيل النموذج على الصورة.
        top, conf = int(r.probs.top1), float(r.probs.top1conf)  # الفئة الأعلى وثقتها.
        name = self.names[top]  # اسمها.
        self.calls += 1  # عدّ الاستدعاء.
        if conf < AFFILIATION["min_confidence"]:  # الثقة ضعيفة.
            return "unknown", conf, name  # غير محدد.
        return affiliation_of(name), conf, name  # مدني أو عسكري.

    def update(self, frame, tracks, frame_index):  # نضيف لكل جسم متتبَّع حقل "affiliation".
        for t in tracks:  # لكل جسم.
            if t["cls"] not in self.targets:  # درون أو طير أو مسيّرة أو صاروخ.
                t["affiliation"] = "military" if CLASSES[t["cls"]] in ("fixed_wing_uav", "cruise_missile") else ""  # المسيّرة والصاروخ عسكريان، والباقي بدون كلمة.
                continue  # الجسم التالي.
            vote = self.votes.setdefault(t["id"], Vote(AFFILIATION["vote_frames"]))  # تصويت هذا الجسم.
            due = frame_index % AFFILIATION["every_n_frames"] == 0 or not vote.history  # هل حان وقت تصنيفه؟
            if due and not t["predicted"]:  # نصنّف فقط إذا انكشف الجسم فعلاً في هذا الإطار.
                label, _, _ = self.classify_crop(crop_box(frame, t["box"]))  # القص ثم التصنيف.
                vote.add(label)  # نضيف النتيجة للتصويت.
            t["affiliation"] = vote.result()  # النتيجة النهائية بالأغلبية.
        return tracks  # نفس الأجسام مع الحقل الجديد.
