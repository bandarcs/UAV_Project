# اختبارات أجزاء النظام الأساسية: المتتبّع (دمج المسارات المكررة وإخفاء التتبع الوهمي)، وحساب الدقة،
# ومعرفة نوع الفيديو (عادي أو حراري)، والسياسة التكيفية، وربط ملف النموذج بنتائج التحقق ببصمته.
"""Checks for the main parts of the system: tracker, evaluator, modality, adaptive policy, validation matching."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uav.automation import AdaptivePolicy, detect_modality, file_sha256, validation_profiles
from uav.config import CLASS_ID
from uav.evaluation import counts_at_threshold, evaluate_detections
from uav.sessions import checked_stream
from uav.tracking import Tracker


def box(x, y, w=20, h=20):
    return [x, y, x + w, y + h]


class TrackerTests(unittest.TestCase):
    def test_one_object_keeps_one_id_while_moving(self):
        tr = Tracker()
        ids = set()
        for k in range(20):
            out = tr.update(np.array([box(100 + 3 * k, 50)]), np.array([0.9]), np.array([CLASS_ID["drone"]]))
            ids |= {o["id"] for o in out}
        self.assertEqual(ids, {1})

    def test_duplicate_boxes_on_one_object_become_one_track(self):
        tr = Tracker()
        for k in range(5):  # a box and a smaller box inside it, every frame
            out = tr.update(np.array([box(100, 50, 60, 30), box(110, 55, 30, 15)]), np.array([0.9, 0.8]),
                            np.array([0, 0]))
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(tr.merged_duplicates, 1)

    def test_track_survives_skipped_frames_and_is_marked_predicted(self):
        tr = Tracker()
        for k in range(3):
            tr.update(np.array([box(100 + 5 * k, 50)]), np.array([0.9]), np.array([1]))
        out = tr.predict_only()
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]["predicted"])
        self.assertGreater(out[0]["box"][0], 109)  # moved on with the motion model

    def test_predicted_ghost_hidden_when_a_measured_track_covers_it(self):
        tr = Tracker()
        for k in range(3):
            tr.update(np.array([box(100, 50)]), np.array([0.9]), np.array([0]))
        for k in range(2):  # the old track loses its detection; a new box appears on almost the same spot
            out = tr.update(np.array([box(140, 50)]), np.array([0.9]), np.array([0]))
        out = tr.update(np.array([box(141, 50)]), np.array([0.9]), np.array([0]))
        predicted_overlapping = [o for o in out if o["predicted"] and abs(o["box"][0] - 141) < 15]
        self.assertEqual(predicted_overlapping, [])


class EvaluationTests(unittest.TestCase):
    def test_perfect_predictions_score_one(self):
        g = {0: (np.array([box(10, 10)], float), np.array([2]))}
        p = {0: (np.array([box(10, 10)], float), np.array([2]), np.array([0.9]))}
        r = evaluate_detections(g, p)
        self.assertAlmostEqual(r["map50"], 1.0, places=3)
        self.assertEqual(counts_at_threshold(g, p)["tp"], 1)

    def test_wrong_class_is_a_miss_and_a_false_positive(self):
        g = {0: (np.array([box(10, 10)], float), np.array([2]))}
        p = {0: (np.array([box(10, 10)], float), np.array([0]), np.array([0.9]))}
        c = counts_at_threshold(g, p)
        self.assertEqual((c["tp"], c["fp"], c["fn"]), (0, 1, 1))
        self.assertEqual(evaluate_detections(g, p)["map50"], 0.0)

    def test_low_confidence_box_is_not_counted_at_operating_point(self):
        g = {0: (np.array([box(10, 10)], float), np.array([1]))}
        p = {0: (np.array([box(10, 10)], float), np.array([1]), np.array([0.1]))}
        self.assertEqual(counts_at_threshold(g, p, conf=0.25)["fn"], 1)


class ModalityTests(unittest.TestCase):
    def test_grey_frames_are_infrared_and_colour_frames_are_visible(self):
        grey = np.full((64, 64, 3), 120, np.uint8)
        sky = np.zeros((64, 64, 3), np.uint8)
        sky[...] = (200, 150, 90)  # blue sky in BGR
        self.assertEqual(detect_modality([grey])["modality"], "infrared")
        self.assertEqual(detect_modality([sky])["modality"], "visible")

    def test_overcast_grey_sky_is_still_visible(self):
        overcast = np.zeros((64, 64, 3), np.uint8)
        overcast[...] = (150, 146, 143)  # nearly grey, saturation about 11 (like V_HELICOPTER_022)
        self.assertEqual(detect_modality([overcast])["modality"], "visible")


def prof(size, ms, m50, m5095, small=None):
    return dict(weights="w.pt", imgsz=size, latency_ms=ms, supported_classes=["airplane", "bird", "drone", "helicopter"],
                ok=True, validation_map50=m50, validation_map50_95=m5095, validation_map_small=small)


class AdaptivePolicyTests(unittest.TestCase):
    def test_recorded_video_moves_to_the_most_accurate_validated_size(self):
        c = [prof(416, 30, 0.5, 0.20), prof(640, 60, 0.7, 0.32)]
        pol = AdaptivePolicy(c, c[0], 30, live=False)
        for f in range(40):
            pol.observe(f, 30, [], 120)
            p, _ = pol.decide(f)
        self.assertEqual(p["imgsz"], 640)

    def test_live_overload_switches_to_a_faster_size(self):
        c = [prof(416, 10, 0.5, 0.31), prof(640, 30, 0.7, 0.32)]
        pol = AdaptivePolicy(c, c[1], 30, live=True)
        for f in range(5):
            pol.observe(f, 90, [], 120)  # three times slower than calibrated
            p, _ = pol.decide(f)
        self.assertEqual(p["imgsz"], 416)
        self.assertTrue(any(d["reason"] == "latency over budget" for d in pol.decisions))

    def test_live_keeps_the_accurate_size_when_skipping_costs_less_than_it_gains(self):
        c = [prof(416, 30, 0.5, 0.20), prof(640, 60, 0.7, 0.32)]
        pol = AdaptivePolicy(c, c[0], 30, live=True)
        for f in range(40):
            pol.observe(f, 30, [], 120)
            p, _ = pol.decide(f)
        self.assertEqual(p["imgsz"], 640)  # 640 needs 3 frames per analysis, still the best trade

    def test_small_objects_prefer_the_size_that_is_clearly_better_on_small_objects(self):
        c = [prof(416, 30, 0.6, 0.26, small=0.80), prof(640, 60, 0.7, 0.32, small=0.60)]
        pol = AdaptivePolicy(c, c[1], 30, live=False)
        tiny = [{"predicted": False, "box": [0, 0, 10, 10], "score": 0.9}]
        for f in range(40):
            pol.observe(f, 60, tiny, 120)
            p, _ = pol.decide(f)
        self.assertEqual(p["imgsz"], 416)
        self.assertTrue(any(d["reason"] == "small objects" for d in pol.decisions))

    def test_dark_frames_turn_on_contrast_enhancement(self):
        c = [prof(640, 30, 0.7, 0.32)]
        pol = AdaptivePolicy(c, c[0], 30, live=False)
        pol.observe(0, 30, [], 40)
        _, clahe = pol.decide(0)
        self.assertTrue(clahe)

    def test_no_switching_without_validation_evidence(self):
        a = dict(prof(416, 20, 0, 0), validation_map50=None)
        a.pop("validation_map50")
        b = dict(a, imgsz=640, latency_ms=40)
        pol = AdaptivePolicy([a, b], a, 30, live=False)
        for f in range(40):
            pol.observe(f, 20, [], 120)
            p, _ = pol.decide(f)
        self.assertEqual(p["imgsz"], 416)


class ValidationFileTests(unittest.TestCase):
    def test_shipped_validation_file_matches_the_shipped_weights(self):
        root = Path(__file__).resolve().parents[1]
        protocol, scores, details = validation_profiles(root)
        self.assertTrue(protocol)
        for weights in sorted((root / "weights" / "academic").glob("*.pt")):
            digest = file_sha256(weights)
            self.assertIn(digest, details, f"{weights.name} has no validation entry")
            self.assertTrue(any(d == digest for d, _ in scores))

    def test_invalid_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "docs").mkdir()
            (Path(tmp) / "docs" / "validation_profiles.json").write_text(json.dumps(
                {"protocol": "x", "map50_by_weights_sha256": {"a" * 64: {"333": 0.5}}}))
            with self.assertRaises(ValueError):
                validation_profiles(tmp)


class StreamSourceTests(unittest.TestCase):
    def test_camera_numbers_and_stream_urls_are_accepted(self):
        for source in ("0", "rtsp://uav/feed", "udp://0.0.0.0:5600", "http://ground/video.mjpg"):
            self.assertEqual(checked_stream(source), source)

    def test_plain_paths_are_not_live_sources(self):
        with self.assertRaises(ValueError):
            checked_stream("video.mp4")


if __name__ == "__main__":
    unittest.main()
