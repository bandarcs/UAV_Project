# ملف البث المباشر: يستقبل الصورة من كاميرا الطائرة (مستقبل الفيديو على USB أو رابط RTSP) ويعطي النظام أحدث إطار دائماً.
# خيط مستقل يقرأ الكاميرا بدون توقف، فإذا كان الكشف أبطأ من الكاميرا تسقط الإطارات القديمة ولا يتأخر العرض عن الواقع.
import threading  # لتشغيل القراءة في خيط مستقل.
import time  # لقياس الزمن.
from pathlib import Path  # للتعامل مع المسارات.

import cv2  # مكتبة OpenCV للفيديو.

from .config import POLICY, VIDEO_EXTENSIONS  # الإعدادات وامتدادات الفيديو.
from .video import VideoInfo  # معلومات الفيديو.

LINKS = ("rtsp://", "rtmp://", "http://", "https://", "udp://")  # روابط البث المقبولة.


def checked_source(value):  # تحوّل ما كتبه المستخدم إلى مصدر بث: رقم كاميرا، أو رابط، أو ملف يُشغّل كأنه كاميرا.
    value = str(value).strip()  # نحذف المسافات.
    if value.isdigit():  # رقم: كاميرا أو مستقبل فيديو موصول بـ USB.
        return int(value)  # رقم الكاميرا.
    if value.lower().startswith(LINKS):  # رابط بث.
        return value  # الرابط كما هو.
    path = Path(value).expanduser().resolve()  # ربما ملف فيديو للتجربة.
    if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:  # ملف فيديو موجود.
        return path  # مسار الملف.
    raise ValueError(f"Not a camera number, stream link or video file: {value}")  # رسالة خطأ.


class LiveCamera:  # كاميرا البث المباشر.
    def __init__(self, source):  # تفتح المصدر وتبدأ القراءة.
        self.source, self.is_file = source, isinstance(source, Path)  # المصدر، وهل هو ملف للتجربة.
        self.capture = self._open()  # فتح المصدر.
        if not self.capture.isOpened():  # الكاميرا غير موصولة أو الرابط خطأ.
            self.capture.release()  # نغلقها.
            raise ValueError(f"Could not open the live source: {source}")  # رسالة خطأ.
        self.declared = self.capture.get(cv2.CAP_PROP_FPS)  # السرعة التي تعلنها الكاميرا (قد تكون صفراً أو خاطئة).
        self.frame, self.number, self.reconnects = None, 0, 0  # أحدث إطار، ورقمه، وعدد مرات إعادة الاتصال.
        self.ended = False  # هل انتهى البث.
        self.stopping = threading.Event()  # إشارة الإيقاف.
        self.ready = threading.Condition()  # تنبّه النظام عند وصول إطار جديد.
        self.thread = threading.Thread(target=self._read, daemon=True)  # خيط القراءة.
        self.thread.start()  # تشغيله.

    def _open(self):  # تفتح الكاميرا أو الرابط أو الملف.
        capture = cv2.VideoCapture(self.source if isinstance(self.source, int) else str(self.source))  # فتح المصدر.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # أصغر ذاكرة انتظار حتى لا تتراكم إطارات قديمة.
        return capture  # المصدر المفتوح.

    def _read(self):  # تعمل في الخيط المستقل: تقرأ إطاراً بعد إطار حتى الإيقاف.
        gap = 1 / (self.capture.get(cv2.CAP_PROP_FPS) or 30) if self.is_file else 0  # الملف يُقرأ بسرعته الحقيقية مثل الكاميرا.
        due = last_good = time.monotonic()  # موعد الإطار القادم، ووقت آخر إطار سليم.
        while not self.stopping.is_set():  # حتى يُطلب الإيقاف.
            ok, frame = self.capture.read()  # قراءة إطار.
            if ok:  # وصل إطار.
                last_good = time.monotonic()  # نسجل وقته.
                with self.ready:  # نمنع القراءة والكتابة في اللحظة نفسها.
                    self.frame, self.number = frame, self.number + 1  # الإطار الجديد يحل محل القديم.
                    self.ready.notify_all()  # ننبّه النظام.
                if gap:  # ملف تجربة.
                    due += gap  # موعد الإطار التالي.
                    self.stopping.wait(max(0, due - time.monotonic()))  # ننتظر حتى موعده.
            elif self.is_file or time.monotonic() - last_good > POLICY["live_lost_seconds"]:  # انتهى الملف، أو طال انقطاع البث.
                break  # نتوقف.
            else:  # انقطاع مؤقت.
                self.stopping.wait(0.5)  # ننتظر نصف ثانية.
                self.capture.release()  # نغلق الاتصال القديم.
                self.capture = self._open()  # نعيد الاتصال.
                self.reconnects += 1  # نعدّ المحاولة.
        self.capture.release()  # إغلاق المصدر من الخيط الذي يقرأه.
        with self.ready:  # نخبر النظام.
            self.ended = True  # انتهى البث.
            self.ready.notify_all()  # ننبّهه حتى لا يبقى منتظراً.

    def next_frame(self, after):  # تنتظر إطاراً أحدث من الرقم المعطى، وترجع None إذا انتهى البث.
        with self.ready:  # نمنع التداخل مع خيط القراءة.
            self.ready.wait_for(lambda: self.number > after or self.ended)  # الانتظار.
            return (self.number, self.frame) if self.number > after else None  # رقم الإطار وصورته.

    def sample(self):  # تأخذ ثلاث عيّنات خلال ثانيتين، وتقيس سرعة الكاميرا الفعلية.
        samples, first = [], self.next_frame(0)  # أول إطار.
        began, number = time.monotonic(), first[0] if first else 0  # بداية القياس.
        while first and len(samples) < 3:  # ثلاث عيّنات.
            item = self.next_frame(number)  # أحدث إطار.
            if item is None:  # انتهى البث مبكراً.
                break  # نتوقف.
            number = item[0]  # رقمه.
            if time.monotonic() - began >= len(samples):  # عيّنة كل ثانية.
                samples.append(item[1])  # نحفظها.
        if not samples:  # لم يصل أي إطار.
            raise ValueError("The live source opened but sent no frames.")  # رسالة خطأ.
        measured = (number - first[0]) / max(time.monotonic() - began, 0.001)  # عدد الإطارات ÷ الزمن.
        if 5 <= self.declared <= 60:  # السرعة المعلنة منطقية.
            measured = min(measured, self.declared)  # بث الشبكة يرسل دفعة سريعة في البداية فيظهر أسرع من الحقيقة، فنأخذ الأقل.
        height, width = samples[0].shape[:2]  # أبعاد الصورة.
        return VideoInfo(round(min(max(measured, 5.0), 60.0), 2), 0, width, height), samples  # المعلومات والعيّنات (العدد 0 = بث مفتوح).

    def frames(self, seconds=None):  # تعطي (رقم الإطار، الصورة، كم إطار سقط قبله) حتى ينتهي البث أو الوقت المحدد.
        began, start = time.monotonic(), self.number  # نبدأ العد من الآن، فإطارات وقت المعايرة لا تُحسب.
        last = start  # آخر إطار أُخذ.
        while seconds is None or time.monotonic() - began < seconds:  # حتى الوقت المحدد.
            item = self.next_frame(last)  # أحدث إطار.
            if item is None:  # انتهى البث.
                return  # نتوقف.
            yield item[0] - start - 1, item[1], item[0] - last - 1  # الرقم والصورة وعدد الإطارات الساقطة.
            last = item[0]  # نحفظ رقمه.

    def close(self):  # توقف القراءة وتغلق الكاميرا.
        self.stopping.set()  # إشارة الإيقاف.
        self.thread.join(timeout=5)  # ننتظر نهاية الخيط.
