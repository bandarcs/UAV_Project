# اختبارات البث المباشر بفيديو صغير نصنعه هنا ونشغّله كأنه كاميرا.
# التشغيل: python -m pytest tests
import tempfile  # مجلد مؤقت.
import time  # لمحاكاة نظام بطيء.
import unittest  # مكتبة الاختبارات في بايثون.
from pathlib import Path  # للمسارات.

import cv2  # لصنع الفيديو.
import numpy as np  # مكتبة المصفوفات.

from uav.live import LiveCamera, checked_source  # ما نختبره.


def make_video(folder, frames=90):  # فيديو 3 ثوانٍ بسرعة 30 إطاراً.
    path = Path(folder) / "camera.mp4"  # مكانه.
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))  # أداة الكتابة.
    for k in range(frames):  # كل إطار.
        writer.write(np.full((120, 160, 3), k * 2, np.uint8))  # سطوعه يزيد مع الوقت.
    writer.release()  # حفظ الفيديو.
    return path  # المسار.


class LiveTests(unittest.TestCase):  # البث المباشر.
    def test_source_can_be_a_camera_number_or_a_link(self):  # أنواع المصادر.
        self.assertEqual(checked_source("0"), 0)  # رقم كاميرا.
        self.assertEqual(checked_source("rtsp://10.0.0.5/live"), "rtsp://10.0.0.5/live")  # رابط.
        with self.assertRaises(ValueError):  # نص غير مفهوم.
            checked_source("nothing.txt")  # يُرفض.

    def test_slow_system_gets_the_newest_frame_and_counts_missed_ones(self):  # النظام أبطأ من الكاميرا.
        with tempfile.TemporaryDirectory() as folder:  # مجلد مؤقت.
            camera = LiveCamera(make_video(folder))  # الفيديو كأنه كاميرا.
            seen, missed_total, last = 0, 0, -1  # العدادات.
            for index, _, missed in camera.frames():  # كل إطار يصل.
                self.assertEqual(index, last + missed + 1)  # الترقيم صحيح مع الساقطة.
                seen, missed_total, last = seen + 1, missed_total + missed, index  # نحدّث العدادات.
                self.assertLessEqual(camera.number - index, 3 + 1)  # الإطار حديث وليس من الماضي.
                time.sleep(0.1)  # معالجة بطيئة: 10 إطارات في الثانية.
            camera.close()  # إغلاق.
        self.assertGreater(missed_total, seen)  # الساقطة أكثر من المحللة.
        self.assertLess(seen, 45)  # لم نحلل كل الـ 90 إطاراً.

    def test_first_burst_of_a_network_stream_does_not_raise_the_speed(self):  # سرعة البث لا تتجاوز المعلنة.
        with tempfile.TemporaryDirectory() as folder:  # مجلد مؤقت.
            camera = LiveCamera(make_video(folder))  # الكاميرا.
            camera.declared = 20  # كأنها أعلنت 20 إطاراً، والواصل 30 (دفعة سريعة).
            info, samples = camera.sample()  # القياس.
            camera.close()  # إغلاق.
        self.assertEqual((info.fps, len(samples)), (20, 3))  # نأخذ المعلنة، ومعها ثلاث عيّنات.

    def test_time_limit_stops_the_stream(self):  # التوقف بعد مدة محددة.
        with tempfile.TemporaryDirectory() as folder:  # مجلد مؤقت.
            camera = LiveCamera(make_video(folder))  # الكاميرا.
            began = time.monotonic()  # بداية الوقت.
            list(camera.frames(seconds=0.5))  # نصف ثانية فقط.
            self.assertLess(time.monotonic() - began, 1.5)  # توقف في وقته.
            camera.close()  # إغلاق.

    def test_camera_that_does_not_open_gives_a_clear_error(self):  # كاميرا غير موجودة.
        with self.assertRaisesRegex(ValueError, "Could not open"):  # رسالة واضحة.
            LiveCamera("http://127.0.0.1:9/none")  # رابط لا يعمل.


if __name__ == "__main__":  # التشغيل المباشر.
    unittest.main()  # تشغيل الاختبارات.
