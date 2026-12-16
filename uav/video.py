# ملف الفيديو: قراءة الفيديو، وأخذ عيّنات منه، ورسم المربعات على الإطارات، ونافذة العرض للأدمن، وحفظ ملفات JSON.
import json  # لكتابة ملفات JSON.
import math  # للتحقق من أن الأرقام صحيحة (ليست NaN).
import os  # لقراءة متغيرات النظام (هل توجد شاشة).
import sys  # لمعرفة نظام التشغيل.
from contextlib import contextmanager  # لكتابة دالة تفتح الفيديو وتغلقه تلقائياً.
from dataclasses import dataclass  # كلاس بيانات مختصر.

import cv2  # مكتبة OpenCV للفيديو والصور.

from .config import CLASSES, COLORS, POLICY  # أسماء الفئات وألوانها والإعدادات.


def _clean(value):  # تجهّز القيم قبل حفظها: أرقام numpy تصير أرقاماً عادية، وNaN تصير null.
    if hasattr(value, "item") and not isinstance(value, (list, dict)):  # رقم من numpy.
        value = value.item()  # نحوله إلى رقم بايثون عادي.
    if isinstance(value, float) and not math.isfinite(value):  # NaN أو ما لا نهاية.
        return None  # تُكتب null في JSON.
    if isinstance(value, dict):  # قاموس.
        return {k: _clean(v) for k, v in value.items()}  # ننظف كل قيمة فيه.
    if isinstance(value, (list, tuple)):  # قائمة.
        return [_clean(v) for v in value]  # ننظف كل عنصر.
    return value  # القيم الأخرى كما هي.


def write_json(path, data):  # تحفظ البيانات في ملف JSON مرتب وبترميز UTF-8.
    path.write_text(json.dumps(_clean(data), indent=2, ensure_ascii=False, default=str), encoding="utf-8")  # الكتابة.


@contextmanager  # تجعل الدالة تُستخدم مع with فيُغلق الفيديو تلقائياً.
def video_capture(path):  # تفتح ملف الفيديو.
    capture = cv2.VideoCapture(str(path))  # فتح الفيديو.
    try:  # نحاول.
        if not capture.isOpened():  # الملف تالف أو غير موجود.
            raise ValueError(f"Could not open video: {path}")  # رسالة خطأ واضحة.
        yield capture  # نعطي الفيديو المفتوح لمن طلبه.
    finally:  # في كل الأحوال.
        capture.release()  # نغلق الفيديو.


@dataclass(frozen=True)  # كلاس بيانات لا تتغير قيمه بعد الإنشاء.
class VideoInfo:  # معلومات الفيديو الأساسية.
    fps: float  # عدد الإطارات في الثانية.
    frames: int  # عدد الإطارات الكلي.
    width: int  # العرض بالبكسل.
    height: int  # الارتفاع بالبكسل.

    @classmethod  # دالة تنشئ الكلاس من فيديو مفتوح.
    def from_capture(cls, capture):  # تقرأ المعلومات من الفيديو.
        values = [capture.get(p) for p in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT,  # السرعة وعدد الإطارات،
                                           cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]  # والعرض والارتفاع.
        if not all(math.isfinite(v) and v >= 1 for v in values):  # معلومات ناقصة أو خاطئة.
            raise ValueError("The video must report its frame rate, frame count and dimensions.")  # نرفض الفيديو.
        return cls(values[0], int(values[1]), int(values[2]), int(values[3]))  # المعلومات جاهزة.


def read_frames(capture):  # تعطي إطارات الفيديو واحداً بعد الآخر حتى ينتهي.
    while True:  # حلقة حتى نهاية الفيديو.
        ok, frame = capture.read()  # قراءة إطار.
        if not ok:  # انتهى الفيديو.
            return  # نتوقف.
        yield frame  # نعطي الإطار.


def sample_video(capture, total):  # تأخذ ثلاث عيّنات (عند 10% و50% و90%) لمعرفة نوع الكاميرا وقياس السرعة.
    positions = sorted({round((total - 1) * f) for f in POLICY["sample_fractions"]})  # أرقام إطارات العيّنات.
    samples = []  # الإطارات المأخوذة.
    for position in positions:  # لكل موضع.
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)  # نقفز إلى الإطار.
        ok, frame = capture.read()  # نقرأه.
        if ok and frame is not None:  # قُرئ بنجاح.
            samples.append(frame)  # نحفظه.
    if not samples:  # لم نقرأ أي عيّنة.
        raise ValueError("No readable frames were found.")  # رسالة خطأ.
    return samples, positions  # العيّنات ومواضعها.


def brightness(frame):  # متوسط سطوع الإطار (من 0 إلى 255).
    small = cv2.resize(frame, (160, max(1, int(160 * frame.shape[0] / frame.shape[1]))))  # تصغير الإطار لتسريع الحساب.
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())  # متوسط الصورة الرمادية.


def annotate_frame(image, size, tracks, hud, analysed=True):  # ترسم نتيجة الكشف على الإطار.
    sx, sy = size[0] / image.shape[1], size[1] / image.shape[0]  # نسبة التكبير أو التصغير للفيديو الناتج.
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)  # تغيير حجم الإطار.
    scale = size[0] / 1280  # حجم النص والخطوط يكبر مع حجم الفيديو.
    thick = max(2, round(3 * scale))  # سماكة خط المربع.
    font, fs = cv2.FONT_HERSHEY_DUPLEX, 0.8 * max(scale, 0.6)  # نوع الخط وحجمه.
    for t in tracks:  # لكل جسم يتم تتبعه.
        name = CLASSES[t["cls"]]  # اسم الفئة.
        color = COLORS[name]  # لون الفئة.
        x1, y1, x2, y2 = (int(t["box"][0] * sx), int(t["box"][1] * sy), int(t["box"][2] * sx), int(t["box"][3] * sy))  # المربع بحجم الفيديو الناتج.
        if t["predicted"]:  # مربع متوقع (الجسم لم يُكشف في هذا الإطار).
            cv2.rectangle(image, (x1, y1), (x2, y2), color, max(1, thick // 2), cv2.LINE_AA)  # خط رفيع.
        else:  # مربع مكتشف.
            cv2.rectangle(image, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (255, 255, 255), thick + 2, cv2.LINE_AA)  # إطار أبيض حتى يظهر على أي خلفية.
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)  # المربع بلون الفئة.
        tag = {"civil": "Civil ", "military": "Military ", "unknown": "Unknown "}.get(t.get("affiliation", ""), "")  # مدني أو عسكري (إن وُجد).
        shown = {"fixed_wing_uav": "Fixed-wing UAV", "cruise_missile": "Cruise Missile"}.get(name, name.capitalize())  # اسم الفئة للعرض.
        label = f"{tag}{shown} {t['score']:.0%}  ID {t['id']}"  # النص، مثل: Military Airplane 87%  ID 3
        (tw, th), _ = cv2.getTextSize(label, font, fs, 1)  # حجم النص.
        pad = max(4, int(5 * scale))  # مسافة حول النص.
        top = y1 - th - 2 * pad if y1 - th - 2 * pad > 28 else y2 + 2  # النص فوق المربع، أو تحته إذا لم توجد مساحة.
        cv2.rectangle(image, (x1, top), (x1 + tw + 2 * pad, top + th + 2 * pad), color, -1)  # خلفية النص بلون الفئة.
        cv2.putText(image, label, (x1 + pad, top + th + pad - 1), font, fs, (255, 255, 255), 1, cv2.LINE_AA)  # كتابة النص.
    bar = max(26, int(30 * scale))  # ارتفاع شريط الحالة أعلى الإطار.
    overlay = image.copy()  # نسخة لرسم الشريط الشفاف.
    cv2.rectangle(overlay, (0, 0), (size[0], bar), (35, 45, 40), -1)  # الشريط الداكن.
    image = cv2.addWeighted(overlay, 0.82, image, 0.18, 0)  # دمج الشريط بشفافية.
    cv2.rectangle(image, (0, bar - 3), (size[0], bar), (171, 179, 113), -1)  # خط أخضر رفيع تحت الشريط.
    text = hud if analysed else hud + " | predicted (frame skipped)"  # النص يوضح إذا كان الإطار متخطى.
    cv2.putText(image, text, (10, bar - 10), font, 0.5 * max(scale, 0.8), (255, 255, 255), 1, cv2.LINE_AA)  # كتابة الحالة.
    return image  # الإطار بعد الرسم.


class Monitor:  # نافذة العرض للأدمن: Q يوقف التشغيل، والمسافة توقف مؤقتاً.
    def __init__(self, enabled, title="UAV Project - Admin monitor"):  # تجهيز النافذة.
        self.enabled, self.title, self.error = enabled, title, None  # هل النافذة مطلوبة، وعنوانها، وأي خطأ.
        no_screen = sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))  # لينكس بدون شاشة.
        if enabled and no_screen:  # مثل السيرفر السحابي.
            self.enabled, self.error = False, "No screen on this machine: results are saved, the window is skipped."  # نلغي النافذة ونكمل الحفظ.

    def show(self, image):  # تعرض الإطار وترجع False إذا ضغط الأدمن Q.
        if not self.enabled:  # النافذة غير مطلوبة.
            return True  # نكمل.
        try:  # نحاول العرض.
            cv2.imshow(self.title, image)  # عرض الإطار.
            key = cv2.waitKey(1) & 0xFF  # قراءة الزر المضغوط.
            if key == ord(" "):  # المسافة: إيقاف مؤقت.
                key = cv2.waitKey(50) & 0xFF  # ننتظر زراً.
                while key not in (ord(" "), ord("q")):  # حتى يضغط المسافة مرة ثانية أو Q.
                    key = cv2.waitKey(50) & 0xFF  # نواصل الانتظار.
            return key != ord("q")  # إذا كان آخر زر Q نرجع False فيتوقف التشغيل.
        except cv2.error as exc:  # لا توجد شاشة.
            self.enabled, self.error = False, str(exc).splitlines()[0]  # نلغي النافذة ونحفظ السبب.
            return True  # نكمل بدون نافذة.

    def close(self):  # تُغلق النافذة.
        if self.enabled:  # إذا كانت مفتوحة.
            cv2.destroyWindow(self.title)  # إغلاق.
