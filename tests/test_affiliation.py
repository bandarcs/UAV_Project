# اختبارات المرحلة الثانية: تصنيف مدني أو عسكري، بنموذج وهمي سريع بدل النموذج الحقيقي.
import sys  # مسار المشروع.
import unittest  # مكتبة الاختبارات.
from pathlib import Path  # المسارات.

import numpy as np  # المصفوفات.

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # حتى نستورد uav.
from uav.affiliation import AffiliationClassifier, Vote, affiliation_of, crop_box  # noqa: E402  ما نختبره.
from uav.config import CLASSES  # noqa: E402  الفئات.


class FakeProbs:  # نتيجة تصنيف وهمية.
    def __init__(self, top1, conf):  # الفئة والثقة.
        self.top1, self.top1conf = top1, conf  # نفس أسماء مكتبة YOLO.


class FakeModel:  # نموذج وهمي يرجع دائماً الفئة نفسها.
    names = {0: "civil_helicopter", 1: "civil_plane", 2: "military_helicopter", 3: "military_plane", 4: "military_uav"}  # نفس فئات النموذج الحقيقي.

    def __init__(self, top1, conf=0.9):  # الفئة التي يرجعها والثقة.
        self.top1, self.conf, self.calls = top1, conf, 0  # الحفظ.

    def predict(self, crop, **kwargs):  # مثل YOLO.predict.
        self.calls += 1  # نعدّ الاستدعاءات.
        return [type("R", (), {"probs": FakeProbs(self.top1, self.conf)})()]  # نتيجة واحدة.


def track(cls_name, box=(100, 100, 300, 220), tid=1, predicted=False):  # جسم متتبَّع بنفس شكل المتتبّع الحقيقي.
    return {"id": tid, "cls": CLASSES.index(cls_name), "score": 0.9, "box": np.array(box, np.float32), "predicted": predicted}  # القاموس.


class AffiliationTests(unittest.TestCase):  # الاختبارات.
    frame = np.zeros((480, 640, 3), np.uint8)  # إطار أسود.

    def test_class_names_map_to_civil_or_military(self):  # أسماء الفئات تتحول صح.
        self.assertEqual(affiliation_of("civil_plane"), "civil")  # مدني.
        self.assertEqual(affiliation_of("military_uav"), "military")  # عسكري.
        self.assertEqual(affiliation_of("something_else"), "unknown")  # غير معروف.

    def test_vote_ignores_unknown_and_takes_majority(self):  # التصويت بالأغلبية.
        v = Vote(5)  # آخر 5 نتائج.
        for label in ["unknown", "military", "civil", "military"]:  # النتائج.
            v.add(label)  # الإضافة.
        self.assertEqual(v.result(), "military")  # الأغلبية عسكري.
        self.assertEqual(Vote(3).result(), "unknown")  # بدون نتائج = غير محدد.

    def test_crop_stays_inside_frame(self):  # القص ما يطلع برا الإطار.
        crop = crop_box(self.frame, (-50, -50, 100, 100))  # مربع جزء منه برا.
        self.assertEqual(crop.shape[:2], (115, 115))  # من 0 إلى 115 (100 + هامش 10%).

    def test_small_objects_are_unknown(self):  # الجسم الصغير ما نخمّن نوعه.
        clf = AffiliationClassifier(model=FakeModel(3))  # النموذج يقول دائماً طيارة عسكرية.
        tracks = clf.update(self.frame, [track("airplane", box=(10, 10, 30, 30))], 0)  # جسم 20 بكسل.
        self.assertEqual(tracks[0]["affiliation"], "unknown")  # غير محدد.
        self.assertEqual(clf.model.calls, 0)  # وما استدعينا النموذج أصلاً.

    def test_low_confidence_is_unknown(self):  # الثقة الضعيفة = غير محدد.
        clf = AffiliationClassifier(model=FakeModel(1, conf=0.4))  # ثقة 40%.
        self.assertEqual(clf.update(self.frame, [track("airplane")], 0)[0]["affiliation"], "unknown")  # غير محدد.

    def test_airplane_gets_label_and_drone_is_left_alone(self):  # الطيارة تتصنف، والدرون لا.
        clf = AffiliationClassifier(model=FakeModel(1))  # النموذج يقول طيارة مدنية.
        tracks = clf.update(self.frame, [track("airplane", tid=1), track("drone", tid=2), track("fixed_wing_uav", tid=3)], 0)  # ثلاثة أجسام.
        self.assertEqual([t["affiliation"] for t in tracks], ["civil", "", "military"])  # مدني، بدون، عسكري.
        self.assertEqual(clf.model.calls, 1)  # استدعاء واحد للطيارة فقط.

    def test_classifier_runs_every_few_frames_only(self):  # توفير الوقت: مرة كل 5 إطارات.
        clf = AffiliationClassifier(model=FakeModel(3))  # طيارة عسكرية.
        for i in range(10):  # عشرة إطارات.
            clf.update(self.frame, [track("airplane")], i)  # التحديث.
        self.assertEqual(clf.model.calls, 2)  # الإطار 0 والإطار 5.

    def test_predicted_boxes_are_not_classified(self):  # المربع المتوقع (بدون كشف فعلي) ما نقصه.
        clf = AffiliationClassifier(model=FakeModel(3))  # النموذج.
        clf.update(self.frame, [track("airplane", predicted=True)], 0)  # مربع متوقع.
        self.assertEqual(clf.model.calls, 0)  # ما استدعينا النموذج.


if __name__ == "__main__":  # عند التشغيل المباشر.
    unittest.main()  # تشغيل الاختبارات.
