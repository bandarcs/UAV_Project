# ملف مدير النماذج (الأتمتة): يتخذ القرارات بدل الأدمن.
# قبل التحليل: يعرف نوع الكاميرا، ويقيس سرعة كل نموذج مدرّب على هذا الجهاز، ويختار النموذج وحجم الصورة.
# أثناء التحليل: يغيّر حجم الصورة وعدد الإطارات المتخطاة وتحسين التباين حسب القياسات، ويكتب سبب كل قرار.
import gc  # لتحرير الذاكرة بعد كل نموذج.
import hashlib  # لحساب بصمة ملف النموذج.
import json  # لقراءة وكتابة ملفات JSON.
import math  # دوال رياضية مثل التقريب للأعلى.
import statistics  # لحساب الوسيط.
import time  # لقياس الزمن.
from collections import deque  # قائمة بطول ثابت تحفظ آخر القياسات فقط.
from dataclasses import dataclass, field  # طريقة مختصرة لتعريف كلاس يحفظ بيانات.
from pathlib import Path  # للتعامل مع المسارات.

import cv2  # مكتبة OpenCV لمعالجة الصور.
import numpy as np  # مكتبة الحسابات على المصفوفات.

from .config import POLICY  # إعدادات مدير النماذج.
from .detection import load_model, sync_device  # تحميل النموذج وانتظار كرت الشاشة.


def frame_stride(source_fps, latency_ms):  # كل كم إطار نحلل إطاراً واحداً، مثلاً 3 = نحلل واحداً ونتخطى اثنين.
    rate_limit = math.ceil(source_fps / POLICY["max_analysis_fps"])  # حتى لا نتجاوز 30 إطاراً محللاً في الثانية.
    time_limit = math.ceil(source_fps * latency_ms * POLICY["timing_margin"] / 1000)  # عدد الإطارات التي تمر أثناء تحليل إطار واحد.
    return max(1, rate_limit, time_limit)  # نأخذ الأكبر، ولا يقل عن 1.


def skip_factor(stride):  # نسبة الدقة الباقية عند تخطي الإطارات: كل إطار متخطى يُنقص 3%.
    return max(0.1, 1.0 - POLICY["stride_penalty"] * (stride - 1))  # ولا تنزل عن 10%.


@dataclass  # كلاس بيانات: يكتب بايثون دالة الإنشاء تلقائياً من المتغيرات التالية.
class RateController:  # يتحكم في عدد الإطارات المتخطاة أثناء التشغيل بسرعة الفيديو الحقيقية.
    source_fps: float  # عدد إطارات الفيديو في الثانية.
    stride: int  # عدد الإطارات الحالي بين كل تحليلين.
    lower_windows: int = 0  # عدد القياسات المتتالية التي تقول إن الجهاز صار أسرع.

    def update(self, median_ms):  # تُستدعى بعد كل 20 قياساً بوسيط زمن الكشف.
        suggested = frame_stride(self.source_fps, median_ms)  # عدد الإطارات المناسب للزمن الحالي.
        if suggested > self.stride:  # الجهاز صار أبطأ.
            self.stride, self.lower_windows = suggested, 0  # نبطئ فوراً.
            return self.stride  # نرجع القيمة الجديدة.
        if suggested < self.stride:  # الجهاز صار أسرع.
            self.lower_windows += 1  # نعدّ هذه المرة.
            if self.lower_windows >= 2:  # نسرّع فقط بعد قياسين أسرع متتاليين حتى لا نتذبذب.
                self.stride, self.lower_windows = suggested, 0  # نطبق التسريع.
                return self.stride  # نرجع القيمة الجديدة.
        else:  # لا تغيير.
            self.lower_windows = 0  # نصفّر العداد.
        return None  # None = لم يتغير شيء.


def detect_modality(samples):  # تعرف هل الفيديو حراري أم عادي من تشبّع الألوان.
    sats = [float(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean()) for f in samples]  # متوسط التشبّع لكل عيّنة.
    mean = statistics.mean(sats)  # متوسط العيّنات.
    modality = "infrared" if mean < POLICY["infrared_saturation"] else "visible"  # الحراري رمادي فتشبعه قريب من الصفر.
    return {"modality": modality, "mean_saturation": round(mean, 2)}  # النوع وقيمة التشبّع المقاسة.


def file_sha256(path):  # بصمة الملف: تتغير إذا تغيّر الملف ولو ببايت واحد.
    digest = hashlib.sha256()  # أداة حساب البصمة.
    with Path(path).open("rb") as f:  # نفتح الملف للقراءة كبايتات.
        for block in iter(lambda: f.read(1 << 20), b""):  # نقرأ 1 ميجابايت في كل مرة لتوفير الذاكرة.
            digest.update(block)  # نضيف الجزء للبصمة.
    return digest.hexdigest()  # البصمة كنص من 64 حرفاً.


def validation_profiles(project_root):  # تقرأ نتائج التحقق لكل نموذج مدرّب من docs/validation_profiles.json.
    path = Path(project_root) / "docs" / "validation_profiles.json"  # مكان الملف.
    data = json.loads(path.read_text(encoding="utf-8"))  # قراءة الملف.
    details = data["details_by_weights_sha256"]  # لكل بصمة نموذج: نوعه وفئاته ودقته عند كل حجم صورة.
    for digest, info in details.items():  # نتأكد أن الملف سليم.
        if len(digest) != 64 or not all(0 <= s["map50"] <= 1 for s in info["sizes"].values()):  # بصمة غير صحيحة أو دقة خارج 0 إلى 1.
            raise ValueError("Invalid entry in docs/validation_profiles.json")  # نوقف بدل استخدام بيانات خاطئة.
    return details  # القاموس: البصمة ← التفاصيل.


def calibrate_models(project_root, output, samples, device, modality):  # المعايرة: قياس سرعة كل نموذج وحجم صورة على هذا الجهاز.
    details = validation_profiles(project_root)  # نتائج التحقق.
    profiles = []  # كل تجربة (نموذج + حجم صورة) مع زمنها ودقتها.
    for path in sorted((Path(project_root) / "weights" / "academic").glob("*.pt")):  # النماذج المدرّبة.
        info = details.get(file_sha256(path))  # نتائج التحقق لهذا الملف بالضبط.
        if info is None or info["modality"] != modality:  # لا توجد نتائج تحقق، أو النموذج لنوع فيديو آخر.
            continue  # نتجاهله.
        model = load_model(path)  # تحميل النموذج.
        for size, scores in info["sizes"].items():  # كل حجم صورة له نتيجة تحقق.
            kwargs = dict(imgsz=int(size), conf=POLICY["confidence"], agnostic_nms=True, device=device, verbose=False)  # إعدادات الكشف.
            model.predict(samples[0], **kwargs)  # تسخين: أول تشغيل أبطأ فلا نقيسه.
            times = []  # الأزمنة المقاسة.
            for frame in samples * 2:  # ست قياسات (العيّنات الثلاث مرتين).
                sync_device(device)  # ننتظر كرت الشاشة قبل بدء القياس.
                tick = time.perf_counter()  # وقت البداية.
                model.predict(frame, **kwargs)  # الكشف.
                sync_device(device)  # ننتظر حتى ينتهي فعلاً.
                times.append((time.perf_counter() - tick) * 1000)  # الزمن بالملي ثانية.
            profiles.append(dict(weights=str(path), name=info["name"], imgsz=int(size),  # النموذج وحجم الصورة.
                                 latency_ms=statistics.median(times),  # الوسيط حتى لا تؤثر قراءة شاذة.
                                 validation_map50=scores["map50"], validation_map50_95=scores["map50_95"],  # دقة التحقق.
                                 validation_map_small=scores.get("map_small"),  # دقة التحقق على الأجسام الصغيرة.
                                 supported_classes=info["classes"]))  # الفئات التي يعرفها.
            print(f"Calibrated {path.name}, size {size}: {profiles[-1]['latency_ms']:.1f} ms", flush=True)  # طباعة للمتابعة.
        del model  # حذف النموذج من الذاكرة.
        gc.collect()  # تحرير الذاكرة.
    (output / "calibration.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")  # حفظ نتائج المعايرة.
    if not profiles:  # لا يوجد نموذج مناسب.
        raise ValueError(f"No trained model with validation results for {modality} video.")  # رسالة واضحة.
    return profiles  # قائمة التجارب.


def select_profile(profiles, source_fps, recorded):  # تختار الإعداد الذي يبدأ به التحليل (النموذج + حجم الصورة).
    if recorded:  # فيديو محفوظ: كل الإطارات تُحلل، فالسرعة لا تهم.
        best = max(profiles, key=lambda p: (p["validation_map50"], -p["latency_ms"]))  # أعلى دقة تحقق، وعند التساوي الأسرع.
        return best, 1, "Highest validation mAP50 (recorded video: every frame is analysed)."  # الإعداد، والتخطي 1، والسبب.

    def live_score(p):  # تقييم الإعداد عند التشغيل بسرعة الفيديو الحقيقية.
        accuracy = p["validation_map50_95"] or p["validation_map50"]  # دقة التحقق.
        return accuracy * skip_factor(frame_stride(source_fps, p["latency_ms"]))  # مخصوماً منها الإطارات التي سيتخطاها.

    best = max(profiles, key=lambda p: (live_score(p), -p["latency_ms"]))  # الأعلى تقييماً.
    return best, frame_stride(source_fps, best["latency_ms"]), "Validated accuracy reduced for the frames it must skip."  # مع عدد الإطارات المتخطاة.


def _key(p):  # اسم مختصر للإعداد مثل halmstad_visible_yolo11n.pt@512 يُكتب في سجل القرارات.
    return f"{Path(p['weights']).name}@{p['imgsz']}"  # اسم الملف @ حجم الصورة.


@dataclass  # كلاس بيانات.
class AdaptivePolicy:  # السياسة التكيفية: تغيّر الإعداد أثناء التحليل وتسجل كل قرار مع سببه.
    candidates: list  # الإعدادات التي يمكن التبديل بينها.
    start: dict  # إعداد البداية.
    source_fps: float  # عدد إطارات الفيديو في الثانية.
    live: bool  # True = تشغيل بسرعة الفيديو الحقيقية، False = فيديو محفوظ تُحلل كل إطاراته.
    stride: int = 1  # عدد الإطارات بين كل تحليلين.
    enable_clahe: bool = True  # تحسين التباين مسموح (يُطفأ فقط في تجربة الإعداد الثابت).
    decisions: list = field(default_factory=list)  # سجل القرارات.

    def __post_init__(self):  # تجهيز المتغيرات بعد الإنشاء.
        self.candidates = sorted(self.candidates, key=lambda p: p["latency_ms"])  # ترتيب الإعدادات من الأسرع إلى الأبطأ.
        self.idx = next((i for i, p in enumerate(self.candidates) if _key(p) == _key(self.start)), 0)  # رقم الإعداد الحالي.
        self.can_switch = len(self.candidates) > 1  # التبديل ممكن إذا وُجد أكثر من إعداد.
        self.rate = RateController(self.source_fps, self.stride)  # متحكم الإطارات المتخطاة.
        fps = min(self.source_fps, POLICY["max_analysis_fps"])  # سرعة التحليل المطلوبة.
        self.budget_ms = 1000 / fps / POLICY["timing_margin"] if self.live else math.inf  # الوقت المتاح لكل إطار.
        self.clahe = False  # تحسين التباين مطفأ في البداية.
        self.dwell = 0  # عدد الإطارات منذ آخر قرار.
        self.lat_ema = None  # متوسط متحرك لزمن الكشف المقاس.
        self.window = []  # آخر قياسات الزمن.
        self.small = deque(maxlen=60)  # نسبة الأجسام الصغيرة في آخر 60 إطاراً.
        self.conf = deque(maxlen=60)  # متوسط الثقة في آخر 60 إطاراً.
        self.low_conf_run = 0  # عدد الإطارات المتتالية بثقة ضعيفة.
        self.brightness = 128.0  # سطوع آخر إطار.
        self.slow_ref = 1.0  # مقدار بطء الجهاز عند آخر قرار.

    @property  # تُقرأ مثل متغير.
    def current(self):  # الإعداد المستخدم الآن.
        return self.candidates[self.idx]  # من القائمة حسب رقمه.

    def utility(self, p, small_mode):  # قيمة الإعداد: دقة التحقق mAP50-95.
        base = float(p["validation_map50_95"] or p["validation_map50"])  # الدقة الأساسية.
        smalls = [c["validation_map_small"] for c in self.candidates if c["validation_map_small"] is not None]  # دقة الأجسام الصغيرة لكل إعداد.
        if small_mode and smalls and p["validation_map_small"] is not None:  # إذا كانت أغلب الأجسام صغيرة.
            base -= 0.5 * (max(smalls) - float(p["validation_map_small"]))  # نخصم نصف ضعف هذا الإعداد مع الأجسام الصغيرة.
        return base  # القيمة النهائية.

    def observe(self, frame, latency_ms, tracks, brightness):  # تُستدعى بعد كل إطار: تسجل الزمن والحجم والثقة والسطوع.
        self.brightness = brightness  # سطوع الإطار.
        if latency_ms is not None:  # الإطار حُلل فعلاً.
            self.lat_ema = latency_ms if self.lat_ema is None else 0.8 * self.lat_ema + 0.2 * latency_ms  # 80% للقديم و20% للجديد.
            self.window.append(latency_ms)  # نضيف القياس.
            if self.live and len(self.window) >= POLICY["schedule_window"]:  # بعد 20 قياساً في التشغيل الحي.
                new = self.rate.update(statistics.median(self.window))  # هل يتغير عدد الإطارات المتخطاة؟
                self.window.clear()  # نبدأ نافذة جديدة.
                if new is not None:  # تغيّر.
                    self.stride = new  # نطبق القيمة الجديدة.
                    self._log(frame, "stride", f"measured latency → analyse 1 of every {new} frames")  # نسجل القرار.
        seen = [t for t in tracks if not t["predicted"]]  # الأجسام المكتشفة فعلاً (لا المتوقعة).
        if seen:  # إذا وُجدت أجسام.
            sizes = [math.sqrt(max(1.0, (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]))) for t in seen]  # حجم كل جسم بالبكسل.
            self.small.append(float(np.mean([s < POLICY["small_object_px"] for s in sizes])))  # نسبة الأجسام الصغيرة.
            self.conf.append(float(np.mean([t["score"] for t in seen])))  # متوسط الثقة.
            self.low_conf_run = self.low_conf_run + 1 if self.conf[-1] < POLICY["low_confidence"] else 0  # عداد الثقة الضعيفة.

    def needed_stride(self, p, slowdown):  # كم إطار يحتاج الإعداد أن يتخطى حتى يلحق بالفيديو على هذا الجهاز الآن.
        if not self.live:  # الفيديو المحفوظ تُحلل كل إطاراته.
            return 1  # لا تخطي.
        return max(1, math.ceil(p["latency_ms"] * slowdown / self.budget_ms))  # الزمن الحالي ÷ الوقت المتاح.

    def score(self, p, slowdown, small_mode):  # تقييم الإعداد = دقته × نسبة الدقة الباقية بعد التخطي.
        return self.utility(p, small_mode) * skip_factor(self.needed_stride(p, slowdown))  # الحساب.

    def decide(self, frame):  # تُستدعى قبل كل إطار محلل: هل نبقى على الإعداد أم نبدّل؟ وهل نحسّن التباين؟
        self.dwell += 1  # إطار جديد منذ آخر قرار.
        dark = self.enable_clahe and self.brightness < POLICY["dark_brightness"]  # المشهد مظلم إذا كان السطوع أقل من 70.
        if dark != self.clahe:  # تغيّرت حالة الإضاءة.
            self.clahe = dark  # نشغّل أو نطفئ تحسين التباين.
            self._log(frame, "clahe", "low light → contrast enhancement on" if dark else "light normal → enhancement off")  # نسجل القرار.
        if not self.can_switch:  # إعداد واحد فقط.
            return self.current, self.clahe  # لا يوجد تبديل.
        cur = self.current  # الإعداد الحالي.
        slowdown = float(np.clip(self.lat_ema / cur["latency_ms"] if self.lat_ema else 1.0, 0.25, 10))  # بطء الجهاز الآن مقارنة بالمعايرة.
        small_mode = bool(self.small) and float(np.mean(self.small)) > POLICY["small_ratio"]  # أكثر من نصف الأجسام صغيرة.
        low_conf = self.low_conf_run >= POLICY["low_confidence_frames"]  # 15 إطاراً متتالياً بثقة ضعيفة.
        load_changed = (self.live and self.lat_ema is not None and  # في التشغيل الحي فقط:
                        max(slowdown / self.slow_ref, self.slow_ref / slowdown) >= POLICY["load_change"])  # تغيّر البطء 1.3 مرة.
        if not (self.dwell >= POLICY["dwell_frames"] or load_changed or low_conf):  # يثبت 30 إطاراً قبل أي تبديل حتى لا يتذبذب.
            return cur, self.clahe  # نبقى على الإعداد.
        scores = [self.score(p, slowdown, small_mode) - (0.05 if low_conf and i == self.idx else 0.0)  # تقييم كل إعداد.
                  for i, p in enumerate(self.candidates)]  # لكل الإعدادات.
        best = int(np.argmax(scores))  # الإعداد صاحب أعلى تقييم.
        if best != self.idx and (scores[best] > scores[self.idx] + 0.005 or low_conf):  # نبدّل فقط إذا كان الفرق واضحاً.
            reason = ("latency over budget" if load_changed and slowdown > self.slow_ref else  # الجهاز صار أبطأ.
                      "device faster again" if load_changed else "low confidence" if low_conf else  # أسرع، أو ثقة ضعيفة.
                      "small objects" if small_mode else "higher validated accuracy fits")  # أجسام صغيرة، أو دقة أعلى.
            self._log(frame, "model", reason, previous=_key(cur), selected=_key(self.candidates[best]),  # نسجل القرار.
                      slowdown=round(slowdown, 2), small_mode=small_mode,  # مع البطء وحالة الأجسام الصغيرة.
                      needed_stride=self.needed_stride(self.candidates[best], slowdown))  # والتخطي المطلوب.
            if self.lat_ema is not None:  # تصحيح: متوسط الزمن كان للإعداد القديم،
                self.lat_ema *= self.candidates[best]["latency_ms"] / cur["latency_ms"]  # فنحوّله لمستوى الإعداد الجديد.
            self.idx = best  # تنفيذ التبديل.
        self.slow_ref = slowdown  # نحفظ البطء الحالي للمقارنة القادمة.
        self.dwell = 0  # نبدأ العد من جديد.
        self.low_conf_run = 0 if low_conf else self.low_conf_run  # نصفّر عداد الثقة الضعيفة إذا استخدمناه.
        return self.current, self.clahe  # الإعداد وحالة تحسين التباين.

    def _log(self, frame, kind, reason, **extra):  # تسجل القرار: رقم الإطار ونوعه وسببه والإعداد وزمن الكشف.
        self.decisions.append({"frame": frame, "kind": kind, "reason": reason, "config": _key(self.current),  # بيانات القرار.
                               "stride": self.stride, "clahe": self.clahe,  # التخطي وحالة التباين.
                               "latency_ema_ms": round(self.lat_ema or 0.0, 2), **extra})  # متوسط الزمن وأي تفاصيل أخرى.
