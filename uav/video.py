# ملف الفيديو: قراءة الفيديو المحفوظ والبث المباشر، حفظ المقاطع، أخذ عيّنات من الفيديو،
# رسم المربعات على الإطارات، ونافذة العرض التي يشاهد منها الأدمن النتائج.
"""Video input / output: files, live streams, clips, sampling, drawing and the Admin monitor window."""

from __future__ import annotations

import json
import math
import os
import sys
import statistics
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2

from .config import CLASSES, COLORS, POLICY


# تجهّز القيم قبل حفظها في ملف JSON: تحوّل أرقام numpy إلى أرقام عادية، والقيمة NaN إلى null.
def _clean(value):
    """NaN (e.g. AP of a size bucket with no objects) is written as null, so the file stays valid JSON."""
    if hasattr(value, "item") and not isinstance(value, (list, dict)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


# تحفظ أي بيانات (قاموس أو قائمة) في ملف JSON مرتب وبترميز UTF-8 حتى تظهر العربية بشكل صحيح.
def write_json(path, data):
    text = json.dumps(_clean(data), indent=2, ensure_ascii=False, allow_nan=False, default=str)
    path.write_text(text, encoding="utf-8")


# تفتح ملف الفيديو وتضمن إغلاقه في النهاية حتى لو حدث خطأ أثناء القراءة.
@contextmanager
def video_capture(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")  # رسالة خطأ واضحة إذا كان الملف تالفاً أو غير موجود.
        yield capture
    finally:
        capture.release()


# معلومات الفيديو الأساسية: عدد الإطارات في الثانية، وعدد الإطارات الكلي، والعرض والارتفاع.
@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frames: int
    width: int
    height: int

    @classmethod
    def inspect(cls, path: Path):  # تفتح ملف الفيديو وتقرأ معلوماته.
        with video_capture(path) as capture:
            return cls.from_capture(capture)

    @classmethod
    def from_capture(cls, capture):  # تقرأ المعلومات من فيديو مفتوح وترفض الفيديو إذا كانت معلوماته ناقصة.
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not all(math.isfinite(v) and v > 0 for v in (fps, frames, width, height)):
            raise ValueError("The video must report its frame rate, frame count and dimensions.")
        if min(int(frames), int(width), int(height)) < 1:
            raise ValueError("The video must contain at least one frame with valid dimensions.")
        return cls(fps, int(frames), int(width), int(height))

    def seconds(self, frame: int) -> float:  # تحوّل رقم الإطار إلى زمن بالثواني.
        return round(frame / self.fps, 6)


# تعطي إطارات الفيديو واحداً بعد الآخر حتى ينتهي الفيديو.
def read_frames(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


# تحفظ مجموعة إطارات كمقطع MP4. تكتب أولاً في ملف مؤقت ثم تغيّر اسمه،
# حتى لا يبقى مقطع ناقص إذا توقف البرنامج في المنتصف.
def save_clip(destination: Path, frames, info: VideoInfo) -> int:
    temporary = destination.with_name(f"{destination.stem}.partial.mp4")
    size = (info.width + info.width % 2, info.height + info.height % 2)  # ترميز MP4 يحتاج أبعاداً زوجية، فنضيف بكسل واحد إذا كان البعد فردياً.
    try:
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, size)
        count = 0
        try:
            if not writer.isOpened():
                raise OSError(f"Could not create a clip in {destination.parent}")
            for frame in frames:
                if frame is None or frame.shape[:2] != (info.height, info.width):
                    raise ValueError("The source contains a missing frame or a change in video dimensions.")
                if size != (info.width, info.height):
                    frame = cv2.copyMakeBorder(frame, 0, size[1] - info.height, 0, size[0] - info.width,
                                               cv2.BORDER_REPLICATE)
                writer.write(frame)
                count += 1
        finally:
            writer.release()
        if count == 0:
            raise ValueError(f"No frames were available to record: {destination.name}")
        temporary.replace(destination)  # نقل الملف المؤقت إلى الاسم النهائي بعد اكتمال الكتابة.
    finally:
        temporary.unlink(missing_ok=True)
    return count


# تقيس جودة الإطار: السطوع، والتباين، والحدّة (تباين Laplacian، كلما قلّ كان الإطار مغبشاً).
def frame_quality(frame) -> dict:
    scale = min(1.0, 640 / max(frame.shape[:2]))
    probe = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    gray = cv2.cvtColor(probe, cv2.COLOR_BGR2GRAY)
    return {"brightness": float(gray.mean()), "contrast": float(gray.std()),
            "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var())}


# تحسب متوسط الجودة لعيّنات الفيديو وتحدد هل الرؤية صعبة (مظلم جداً أو ساطع جداً أو مغبش).
def summarise_quality(quality):
    means = {k: statistics.mean(q[k] for q in quality) for k in quality[0]}
    difficult = (means["brightness"] < 45 or means["brightness"] > 210 or means["contrast"] < 25
                 or means["laplacian_variance"] < 70)
    return {**means, "low_visibility_heuristic": difficult,
            "note": "Quality thresholds are heuristic, not a ground-truth quality rating."}


# تأخذ ثلاث عيّنات من الفيديو (عند 10% و50% و90%) لمعرفة نوع الكاميرا وجودة الصورة قبل التحليل.
def sample_video(capture, total, calibration_end):
    sample_count = total if calibration_end is None else min(total, calibration_end)
    positions = sorted({round((sample_count - 1) * f) for f in POLICY["sample_fractions"]})
    samples, quality = [], []
    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = capture.read()
        if not ok or frame is None or not frame.size:
            continue
        samples.append(frame)
        quality.append(frame_quality(frame))
    if not samples:
        raise ValueError("No readable calibration frames were found.")
    return samples, positions, summarise_quality(quality)


# متوسط سطوع الإطار (من 0 إلى 255) بعد تصغيره لتسريع الحساب.
def brightness(frame) -> float:
    small = cv2.resize(frame, (160, max(1, int(160 * frame.shape[0] / frame.shape[1]))))
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


# ----------------------------------------------------------------------------------------------
# Live stream: camera index or network URL, latest-frame grabbing, automatic reconnection
# ----------------------------------------------------------------------------------------------
# قراءة البث المباشر من كاميرا الطائرة. القراءة تتم في خيط (thread) مستقل يحتفظ دائماً بأحدث إطار،
# فإذا كان النموذج مشغولاً تُهمل الإطارات القديمة ويبقى النظام في الزمن الحقيقي. وإذا انقطع الاتصال يحاول إعادة الاتصال.
class LiveStream:
    """Reads a camera or stream on a background thread and always hands out the newest frame.

    Frames that arrive while the detector is busy are counted as dropped, so the system stays
    real-time instead of falling behind. A lost link is retried with back-off.
    """

    def __init__(self, source, reconnect_attempts=5, reconnect_delay=1.0, io_timeout_ms=5000, first_open_ms=30000):
        self.source = int(source) if str(source).isdigit() else str(source)  # رقم يعني كاميرا متصلة بالجهاز، ونص يعني رابط بث.
        self.reconnect_attempts, self.reconnect_delay = reconnect_attempts, reconnect_delay
        self.io_timeout_ms = io_timeout_ms  # أقصى وقت انتظار لقراءة إطار (5 ثوانٍ).
        self.capture = self._open(first_open_ms)  # the first connection may wait for the UAV link to come up
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if math.isfinite(fps) and 1 <= fps <= 240 else 25.0  # إذا لم يرسل البث عدد إطاراته نفترض 25 إطاراً في الثانية.
        self.lock = threading.Lock()  # قفل يمنع خيطين من تعديل الإطار في اللحظة نفسها.
        self.frame, self.sequence, self.read_sequence = None, 0, 0
        self.dropped, self.reconnects, self.events = 0, 0, []  # عداد الإطارات المهملة، وعدد مرات إعادة الاتصال، وسجل الأحداث.
        self.running, self.ended = True, False
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)  # الخيط الذي يقرأ الإطارات في الخلفية.
        self.thread.start()

    # تفتح مصدر البث، ومع الروابط تضع مهلة انتظار حتى لا يتعلق البرنامج إذا سكت الاتصال.
    def _open(self, open_ms=None):
        if isinstance(self.source, str):  # bounded waits, so a silent link can never block shutdown
            params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_ms or self.io_timeout_ms,
                      cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.io_timeout_ms]
            capture = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, params)
        else:
            capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            raise ValueError(f"Could not open live source: {self.source}")
        return capture

    # الحلقة التي تعمل في الخلفية: تقرأ إطاراً جديداً باستمرار وتستبدل به الإطار القديم.
    def _loop(self):
        failures = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if ok and frame is not None:
                    failures = 0
                    with self.lock:
                        if self.frame is not None and self.sequence > self.read_sequence:
                            self.dropped += 1  # الإطار السابق لم يحلله النظام، فيُحسب إطاراً مهملاً.
                        self.frame, self.sequence = frame, self.sequence + 1
                    if isinstance(self.source, str) and not self.source.startswith(("rtsp", "rtmp", "udp", "srt")):
                        self.stop_event.wait(1 / self.fps)  # a file or HTTP file is paced at its own frame rate
                    continue
                failures += 1  # فشلت القراءة: نعدّها انقطاعاً ونسجّل الحدث.
                self.events.append({"event": "link_lost", "time": time.time()})
                if failures > self.reconnect_attempts or self.stop_event.wait(self.reconnect_delay * failures):  # بعد 5 محاولات فاشلة يُعدّ البث منتهياً.
                    return
                self.capture.release()
                try:
                    self.capture = self._open()  # محاولة إعادة الاتصال.
                    self.reconnects += 1
                    self.events.append({"event": "link_restored", "time": time.time()})
                except ValueError:
                    pass
        finally:
            self.ended = True
            self.capture.release()  # released by the thread that uses it

    # تعطي أحدث إطار لم يُحلل بعد، أو None إذا انتهى البث أو لم يصل إطار خلال 10 ثوانٍ.
    def read(self, timeout=10.0):
        """Newest unseen frame, or None when the stream has ended."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if self.sequence > self.read_sequence:
                    self.read_sequence = self.sequence
                    return self.frame.copy()
            if self.ended:
                return None
            time.sleep(0.002)
        return None

    # تعطي إطارات البث واحداً بعد الآخر حتى ينتهي البث أو يطلب الأدمن الإيقاف.
    def frames(self):
        while self.running:
            frame = self.read()
            if frame is None:
                return
            yield frame

    # تُغلق البث وتوقف خيط القراءة.
    def close(self):
        self.running = False
        self.stop_event.set()
        self.thread.join(timeout=self.io_timeout_ms / 1000 + 2)
        self.capture.release()


# ----------------------------------------------------------------------------------------------
# Drawing and the Admin monitor
# ----------------------------------------------------------------------------------------------
# ترسم نتيجة الكشف على الإطار: مربع بلون الفئة حول كل جسم، ومعه اسم الفئة ونسبة الثقة ورقم التتبع،
# وشريط أعلى الشاشة يعرض حالة النظام (النموذج وحجم الصورة والسرعة).
def annotate_frame(image, size, tracks, hud, analysed=True, class_warning=""):
    """Boxes coloured by class with a label (class, confidence, track ID), a status bar on top."""
    sx, sy = size[0] / image.shape[1], size[1] / image.shape[0]  # نسبة التكبير أو التصغير بين الإطار الأصلي والفيديو الناتج.
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    scale = size[0] / 1280                     # text and lines grow with the output size
    thick = max(2, round(3 * scale))
    font, fs = cv2.FONT_HERSHEY_DUPLEX, 0.8 * max(scale, 0.6)
    for t in tracks:  # لكل جسم يتم تتبعه نرسم مربعه.
        name = CLASSES[t["cls"]]
        color = COLORS[name]
        x1, y1, x2, y2 = (int(t["box"][0] * sx), int(t["box"][1] * sy), int(t["box"][2] * sx), int(t["box"][3] * sy))
        if t["predicted"]:                     # predicted between analysed frames: thin outline
            cv2.rectangle(image, (x1, y1), (x2, y2), color, max(1, thick // 2), cv2.LINE_AA)
        else:
            cv2.rectangle(image, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), (255, 255, 255), thick + 2, cv2.LINE_AA)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        label = f"{name.capitalize()} {t['score']:.0%}  ID {t['id']}"  # النص فوق المربع، مثل: Drone 87% ID 3
        (tw, th), base = cv2.getTextSize(label, font, fs, 1)
        pad = max(4, int(5 * scale))
        top = y1 - th - 2 * pad if y1 - th - 2 * pad > 28 else y2 + 2
        cv2.rectangle(image, (x1, top), (x1 + tw + 2 * pad, top + th + 2 * pad), color, -1)
        cv2.putText(image, label, (x1 + pad, top + th + pad - 1), font, fs, (255, 255, 255), 1, cv2.LINE_AA)
    bar = max(26, int(30 * scale))  # ارتفاع شريط الحالة أعلى الإطار.
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (size[0], bar), (35, 45, 40), -1)
    image = cv2.addWeighted(overlay, 0.82, image, 0.18, 0)
    cv2.rectangle(image, (0, bar - 3), (size[0], bar), (171, 179, 113), -1)   # thin green line
    cv2.putText(image, hud if analysed else hud + " | predicted (frame skipped)", (10, bar - 10),
                font, 0.5 * max(scale, 0.8), (255, 255, 255), 1, cv2.LINE_AA)
    if class_warning:  # تحذير يظهر أسفل الإطار إذا كانت فئة الفيديو ليست من فئات النموذج.
        origin = (10, size[1] - 12)
        cv2.putText(image, class_warning, origin, font, .48, (0, 0, 0), 3)
        cv2.putText(image, class_warning, origin, font, .48, (255, 255, 255), 1)
    return image


# نافذة العرض للأدمن: تعرض الفيديو بعد التحليل، زر Q يوقف التشغيل وزر المسافة يوقف مؤقتاً.
# إذا لم توجد شاشة (سيرفر سحابي) تُلغى النافذة ويستمر الحفظ.
class Monitor:
    """Optional on-screen window for the Admin: Q stops the session, Space pauses."""

    def __init__(self, enabled, title="UAV Project - Admin monitor"):
        self.enabled, self.title, self.error = enabled, title, None
        if enabled and sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            # OpenCV aborts the whole process when it cannot open a window, so check first (cloud / server)
            self.enabled, self.error = False, "No screen on this machine: results are saved, the window is skipped."

    # تعرض الإطار وتقرأ الزر المضغوط. ترجع False إذا ضغط الأدمن Q (حتى أثناء الإيقاف المؤقت).
    def show(self, image) -> bool:
        """Returns False when the Admin asked to stop."""
        if not self.enabled:
            return True
        try:
            cv2.imshow(self.title, image)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):  # المسافة: إيقاف مؤقت حتى يضغط المسافة مرة ثانية أو Q.
                key = cv2.waitKey(50) & 0xFF
                while key not in (ord(" "), ord("q")):
                    key = cv2.waitKey(50) & 0xFF
            return key != ord("q")  # إذا كان آخر زر هو Q نرجع False فيتوقف التشغيل.
        except cv2.error as exc:  # no display (server / cloud): keep processing without the window
            self.enabled, self.error = False, str(exc).splitlines()[0]
            return True

    # تُغلق نافذة العرض.
    def close(self):
        if self.enabled:
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass
