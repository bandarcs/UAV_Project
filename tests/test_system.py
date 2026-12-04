# اختبارات أجزاء النظام: المتتبّع، وحساب الدقة، ومعرفة نوع الفيديو (عادي أو حراري)، وربط أسماء الفئات.
# التشغيل: python -m pytest tests
import unittest  # مكتبة الاختبارات في بايثون.

import numpy as np  # مكتبة المصفوفات.

from uav.automation import detect_modality  # معرفة نوع الفيديو.
from uav.config import CLASS_ID  # أرقام الفئات.
from uav.detection import class_mapping  # ربط أسماء الفئات.
from uav.evaluation import counts_at_threshold, evaluate_detections  # حساب الدقة.
from uav.tracking import Tracker  # المتتبّع.
from uav_project import checked_video  # التحقق من ملف الفيديو.


def box(x, y, w=20, h=20):  # مربع (x1, y1, x2, y2) من نقطة البداية والحجم.
    return [x, y, x + w, y + h]  # الزوايا.


class TrackerTests(unittest.TestCase):  # المتتبّع.
    def test_one_object_keeps_one_id_while_moving(self):  # جسم يتحرك يحتفظ برقم واحد.
        tr = Tracker()  # متتبّع جديد.
        ids = set()  # الأرقام التي ظهرت.
        for k in range(20):  # 20 إطاراً.
            out = tr.update(np.array([box(100 + 3 * k, 50)]), np.array([0.9]), np.array([CLASS_ID["drone"]]))  # الجسم يتحرك 3 بكسل.
            ids |= {o["id"] for o in out}  # نجمع الأرقام.
        self.assertEqual(ids, {1})  # رقم واحد فقط.

    def test_object_that_disappears_and_returns_keeps_its_id(self):  # جسم يختفي ثانيتين ويرجع قريب من مكانه.
        tr = Tracker()  # متتبّع جديد.
        for k in range(10):  # يظهر 10 إطارات.
            tr.update(np.array([box(100 + 2 * k, 50, 12, 12)]), np.array([0.9]), np.array([CLASS_ID["airplane"]]))  # طيارة صغيرة تتحرك.
        for _ in range(60):  # يختفي 60 إطاراً (ثانيتين).
            tr.update(np.zeros((0, 4)), np.zeros(0), np.zeros(0))  # ما فيه كشف.
        ids = set()  # الأرقام بعد الرجوع.
        for k in range(5):  # يرجع.
            out = tr.update(np.array([box(150 + 2 * k, 52, 12, 12)]), np.array([0.9]), np.array([CLASS_ID["airplane"]]))  # قريب من آخر مكان.
            ids |= {o["id"] for o in out}  # نجمع الأرقام.
        self.assertEqual(ids, {1})  # نفس الرقم القديم.

    def test_duplicate_boxes_on_one_object_become_one_track(self):  # مربعان على الجسم نفسه.
        tr = Tracker()  # متتبّع جديد.
        for k in range(5):  # خمسة إطارات.
            out = tr.update(np.array([box(100, 50, 60, 30), box(110, 55, 30, 15)]), np.array([0.9, 0.8]), np.array([0, 0]))  # مربع داخل مربع.
        self.assertEqual(len(out), 1)  # مسار واحد.
        self.assertGreaterEqual(tr.merged_duplicates, 1)  # وتم الدمج.

    def test_track_survives_skipped_frames_and_is_marked_predicted(self):  # إطار متخطى.
        tr = Tracker()  # متتبّع جديد.
        for k in range(3):  # ثلاثة إطارات.
            tr.update(np.array([box(100 + 5 * k, 50)]), np.array([0.9]), np.array([1]))  # الجسم يتحرك 5 بكسل.
        out = tr.predict_only()  # إطار بدون كشف.
        self.assertEqual(len(out), 1)  # المسار باقٍ.
        self.assertTrue(out[0]["predicted"])  # ومعلّم أنه متوقع.
        self.assertGreater(out[0]["box"][0], 109)  # وتحرك حسب سرعته.

    def test_predicted_ghost_hidden_when_a_measured_track_covers_it(self):  # المسار المتوقع يُخفى إذا غطّاه مسار مرئي.
        tr = Tracker()  # متتبّع جديد.
        for k in range(3):  # المسار الأول.
            tr.update(np.array([box(100, 50)]), np.array([0.9]), np.array([0]))  # ثابت عند 100.
        for k in range(2):  # الكشف ينتقل إلى مكان قريب.
            tr.update(np.array([box(140, 50)]), np.array([0.9]), np.array([0]))  # مسار جديد عند 140.
        out = tr.update(np.array([box(141, 50)]), np.array([0.9]), np.array([0]))  # إطار آخر.
        self.assertEqual([o for o in out if o["predicted"] and abs(o["box"][0] - 141) < 15], [])  # لا يوجد مسار متوقع فوقه.


class EvaluationTests(unittest.TestCase):  # حساب الدقة.
    def test_perfect_predictions_score_one(self):  # كشف مطابق تماماً.
        g = {0: (np.array([box(10, 10)], float), np.array([2]))}  # الملصق.
        p = {0: (np.array([box(10, 10)], float), np.array([2]), np.array([0.9]))}  # الكشف.
        self.assertAlmostEqual(evaluate_detections(g, p)["map50"], 1.0, places=3)  # الدقة 100%.
        self.assertEqual(counts_at_threshold(g, p)["tp"], 1)  # كشف صحيح واحد.

    def test_wrong_class_is_a_miss_and_a_false_positive(self):  # فئة خاطئة.
        g = {0: (np.array([box(10, 10)], float), np.array([2]))}  # درون.
        p = {0: (np.array([box(10, 10)], float), np.array([0]), np.array([0.9]))}  # كُشف كطائرة.
        c = counts_at_threshold(g, p)  # العدّ.
        self.assertEqual((c["tp"], c["fp"], c["fn"]), (0, 1, 1))  # كشف خاطئ وجسم فائت.
        self.assertEqual(evaluate_detections(g, p)["map50"], 0.0)  # الدقة صفر.

    def test_low_confidence_box_is_not_counted(self):  # كشف ثقته 10%.
        g = {0: (np.array([box(10, 10)], float), np.array([1]))}  # الملصق.
        p = {0: (np.array([box(10, 10)], float), np.array([1]), np.array([0.1]))}  # ثقة أقل من 25%.
        self.assertEqual(counts_at_threshold(g, p, conf=0.25)["fn"], 1)  # يُعدّ جسماً فائتاً.


class VideoTypeTests(unittest.TestCase):  # نوع الفيديو.
    def test_grey_frames_are_infrared_and_colour_frames_are_visible(self):  # رمادي = حراري، ملون = عادي.
        grey = np.full((64, 64, 3), 120, np.uint8)  # صورة رمادية.
        sky = np.zeros((64, 64, 3), np.uint8)  # صورة سماء.
        sky[...] = (200, 150, 90)  # أزرق بترتيب BGR.
        self.assertEqual(detect_modality([grey])["modality"], "infrared")  # حراري.
        self.assertEqual(detect_modality([sky])["modality"], "visible")  # عادي.

    def test_overcast_grey_sky_is_still_visible(self):  # سماء غائمة شبه رمادية (مثل V_HELICOPTER_022).
        overcast = np.zeros((64, 64, 3), np.uint8)  # صورة.
        overcast[...] = (150, 146, 143)  # لون شبه رمادي، تشبّعه حوالي 11.
        self.assertEqual(detect_modality([overcast])["modality"], "visible")  # يبقى عادي.


class InputTests(unittest.TestCase):  # المدخلات.
    def test_only_airborne_classes_are_kept_from_other_models(self):  # من فئات COCO نأخذ الطائرة والطير فقط.
        self.assertEqual(class_mapping({0: "person", 4: "airplane", 14: "bird"}), {4: "airplane", 14: "bird"})  # بدون فئات مخترعة.

    def test_camera_numbers_and_links_are_not_video_files(self):  # رقم كاميرا أو رابط ليس ملف فيديو.
        for source in ("0", "rtsp://camera/feed"):  # مدخلات غير مقبولة.
            with self.assertRaises(ValueError):  # يجب أن تُرفض.
                checked_video(source)  # التحقق.


if __name__ == "__main__":  # التشغيل المباشر.
    unittest.main()  # تشغيل الاختبارات.
