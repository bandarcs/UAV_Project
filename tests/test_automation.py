# اختبارات مدير النماذج (الأتمتة) بقيم وهمية وبدون تشغيل نموذج: اختيار النموذج وحجم الصورة وعدد الإطارات المتخطاة.
# التشغيل: python -m pytest tests
import unittest  # مكتبة الاختبارات في بايثون.
from pathlib import Path  # للمسارات.

from uav.automation import AdaptivePolicy, RateController, file_sha256, select_profile, validation_profiles  # ما نختبره.


def prof(size, ms, m50, m5095, small=None):  # إعداد وهمي: حجم الصورة والزمن ودقة التحقق.
    return dict(weights="w.pt", imgsz=size, latency_ms=ms, supported_classes=["airplane", "bird", "drone", "helicopter"],  # النموذج والحجم والزمن والفئات،
                validation_map50=m50, validation_map50_95=m5095, validation_map_small=small)  # ودقة التحقق.


class StartTests(unittest.TestCase):  # اختيار إعداد البداية.
    def test_recorded_video_takes_the_most_accurate_size_and_every_frame(self):  # الفيديو المحفوظ: الأدق، وكل الإطارات.
        best, stride, _ = select_profile([prof(416, 30, 0.62, 0.26), prof(640, 90, 0.70, 0.32)], 30, recorded=True)  # الاختيار.
        self.assertEqual((best["imgsz"], stride), (640, 1))  # 640 بدون تخطي.

    def test_real_speed_replay_prefers_the_size_that_keeps_up(self):  # التشغيل بالسرعة الحقيقية: الدقة بعد خصم التخطي.
        best, stride, _ = select_profile([prof(416, 10, 0.62, 0.30), prof(640, 200, 0.70, 0.32)], 30, recorded=False)  # 640 بطيء جداً.
        self.assertEqual(best["imgsz"], 416)  # 416 يلحق بالفيديو فهو الأفضل.
        self.assertEqual(stride, 1)  # بدون تخطي.

    def test_analysis_rate_is_capped_at_30_frames_per_second(self):  # فيديو 120 إطاراً في الثانية.
        _, stride, _ = select_profile([prof(416, 1, 0.6, 0.3)], 120, recorded=False)  # نموذج سريع جداً.
        self.assertEqual(stride, 4)  # نحلل إطاراً من كل 4 حتى لا نتجاوز 30.


class FrameSkippingTests(unittest.TestCase):  # متحكم الإطارات المتخطاة.
    def test_slows_down_at_once_and_speeds_up_after_two_faster_windows(self):  # يبطئ فوراً ويسرّع بحذر.
        controller = RateController(30, 1)  # فيديو 30 إطاراً، بدون تخطي.
        self.assertEqual(controller.update(40), 2)  # الجهاز أبطأ: نتخطى إطاراً فوراً.
        self.assertIsNone(controller.update(10))  # أسرع مرة واحدة: لا تغيير.
        self.assertEqual(controller.update(10), 1)  # أسرع مرتين متتاليتين: نرجع لتحليل كل إطار.


class AdaptivePolicyTests(unittest.TestCase):  # التبديل أثناء التشغيل.
    def test_recorded_video_moves_to_the_most_accurate_size(self):  # فيديو محفوظ يبدأ بحجم أقل دقة.
        c = [prof(416, 30, 0.5, 0.20), prof(640, 60, 0.7, 0.32)]  # إعدادان.
        pol = AdaptivePolicy(c, c[0], 30, live=False)  # يبدأ بـ 416.
        for f in range(40):  # 40 إطاراً.
            pol.observe(f, 30, [], 120)  # زمن طبيعي وإضاءة طبيعية.
            p, _ = pol.decide(f)  # القرار.
        self.assertEqual(p["imgsz"], 640)  # انتقل إلى الأدق.

    def test_overload_switches_to_a_faster_size(self):  # الجهاز صار أبطأ 3 مرات أثناء التشغيل الحي.
        c = [prof(416, 10, 0.5, 0.31), prof(640, 30, 0.7, 0.32)]  # إعدادان.
        pol = AdaptivePolicy(c, c[1], 30, live=True)  # يبدأ بـ 640.
        for f in range(5):  # خمسة إطارات.
            pol.observe(f, 90, [], 120)  # الزمن 90 بدل 30.
            p, _ = pol.decide(f)  # القرار.
        self.assertEqual(p["imgsz"], 416)  # انتقل إلى الأسرع.
        self.assertTrue(any(d["reason"] == "latency over budget" for d in pol.decisions))  # والسبب مكتوب في السجل.

    def test_measured_slowdown_is_kept_after_a_switch(self):  # التصحيح: بعد التبديل يبقى مقدار البطء نفسه.
        c = [prof(416, 10, 0.5, 0.31), prof(512, 20, 0.6, 0.315), prof(640, 30, 0.7, 0.32)]  # ثلاثة إعدادات.
        pol = AdaptivePolicy(c, c[2], 30, live=True)  # يبدأ بـ 640.
        pol.observe(0, 90, [], 120)  # الجهاز أبطأ 3 مرات.
        p, _ = pol.decide(0)  # يبدّل.
        self.assertNotEqual(p["imgsz"], 640)  # تبدّل فعلاً.
        self.assertAlmostEqual(pol.lat_ema / p["latency_ms"], 3.0, places=6)  # البطء ما زال 3، فلا يبدّل مرة ثانية بالخطأ.

    def test_small_objects_prefer_the_size_that_is_better_on_small_objects(self):  # أغلب الأجسام صغيرة.
        c = [prof(416, 30, 0.6, 0.26, small=0.80), prof(640, 60, 0.7, 0.32, small=0.60)]  # 416 أفضل مع الصغيرة.
        pol = AdaptivePolicy(c, c[1], 30, live=False)  # يبدأ بـ 640.
        tiny = [{"predicted": False, "box": [0, 0, 10, 10], "score": 0.9}]  # جسم 10 بكسل.
        for f in range(40):  # 40 إطاراً.
            pol.observe(f, 60, tiny, 120)  # أجسام صغيرة.
            p, _ = pol.decide(f)  # القرار.
        self.assertEqual(p["imgsz"], 416)  # انتقل إلى 416.
        self.assertTrue(any(d["reason"] == "small objects" for d in pol.decisions))  # والسبب مكتوب.

    def test_dark_frames_turn_on_contrast_enhancement(self):  # مشهد مظلم.
        c = [prof(640, 30, 0.7, 0.32)]  # إعداد واحد.
        pol = AdaptivePolicy(c, c[0], 30, live=False)  # السياسة.
        pol.observe(0, 30, [], 40)  # سطوع 40 (أقل من 70).
        _, clahe = pol.decide(0)  # القرار.
        self.assertTrue(clahe)  # تحسين التباين شُغّل.


class ValidationFileTests(unittest.TestCase):  # ملف نتائج التحقق.
    def test_every_trained_model_has_validation_results(self):  # كل نموذج مدرّب له نتائج تحقق بنفس بصمته.
        root = Path(__file__).resolve().parents[1]  # مجلد المشروع.
        details = validation_profiles(root)  # قراءة الملف.
        for weights in sorted((root / "weights" / "academic").glob("*.pt")):  # لكل نموذج.
            self.assertIn(file_sha256(weights), details, f"{weights.name} has no validation entry")  # بصمته موجودة.


if __name__ == "__main__":  # التشغيل المباشر.
    unittest.main()  # تشغيل الاختبارات.
