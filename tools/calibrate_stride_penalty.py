# أداة قياس تكلفة تخطي الإطارات: على فيديوهات التحقق نحسب كم ينقص F1 عن كل إطار نتخطاه.
# النتيجة (حوالي 3% لكل إطار) هي قيمة stride_penalty في config.py التي يستخدمها مدير النماذج.
"""Measure, on VALIDATION videos, how much accuracy is lost for every skipped frame. The result sets
POLICY["stride_penalty"], the relative accuracy cost per skipped frame used by the live Model Manager.

For every validation video the detector runs once on every frame at each input size (cached). Analysing
1 frame in k is then simulated exactly as the running system does it: the tracker is updated on analysed
frames and only predicts on the others. Every frame is scored against the labels (F1 at confidence 0.25).

  python tools/calibrate_stride_penalty.py --videos <validation videos ...> [--sizes 416 512 640] [--max-stride 8]
Writes docs/stride_penalty.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uav.config import POLICY  # noqa: E402
from uav.datasets import find_labels, load_ground_truth  # noqa: E402
from uav.detection import Detector, select_device  # noqa: E402
from uav.evaluation import counts_at_threshold  # noqa: E402
from uav.tracking import Tracker  # noqa: E402


# تشغيل الكاشف على كل إطارات الفيديو مرة واحدة وحفظ النتائج.
def detect_all(video, weights, size, device):
    det = Detector(str(weights), imgsz=size, device=device, conf=POLICY["confidence"])
    cap, out = cv2.VideoCapture(str(video)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(det.predict(frame))
    cap.release()
    return out


# محاكاة تحليل إطار واحد من كل stride إطار، مثل النظام تماماً: المتتبّع يتحدّث في الإطارات المحللة
# ويتوقع في الإطارات المتخطاة.
def simulate(dets, stride):
    tracker, preds = Tracker(), {}
    for i, (b, s, c) in enumerate(dets):
        tracks = tracker.update(b, s, c) if i % stride == 0 else tracker.predict_only()
        preds[i] = (np.array([t["box"] for t in tracks], np.float32).reshape(-1, 4),
                    np.array([t["cls"] for t in tracks], int), np.array([t["score"] for t in tracks], np.float32))
    return preds


# لكل فيديو ولكل حجم صورة: حساب F1 عند تخطي 0 إلى 7 إطارات، ثم حساب متوسط الانخفاض لكل إطار متخطى.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--weights", default=str(ROOT / "weights/academic/halmstad_visible_yolo11n.pt"))
    ap.add_argument("--sizes", nargs="+", type=int, default=[416, 512, 640])
    ap.add_argument("--max-stride", type=int, default=8)
    a = ap.parse_args()
    device = select_device("auto")
    table = {}  # (size, stride) -> list of F1 per video
    for video in map(Path, a.videos):
        gts = load_ground_truth(find_labels(video))
        for size in a.sizes:
            dets = detect_all(video, a.weights, size, device)
            for k in range(1, a.max_stride + 1):
                p = simulate(dets, k)
                ids = sorted(set(p) & set(gts))
                f1 = counts_at_threshold({i: gts[i] for i in ids}, {i: p[i] for i in ids})["f1"]
                table.setdefault(f"{size}", {}).setdefault(str(k), []).append(f1)
            print(video.stem, size, [round(np.mean(table[str(size)][str(k)][-1:]), 3) for k in range(1, a.max_stride + 1)],
                  flush=True)
    ks = np.arange(1, a.max_stride + 1)
    rel = []  # relative F1 lost per extra skipped frame, per (video, size) with a usable F1 at stride 1
    for size, by_k in table.items():
        for j in range(len(a.videos)):
            curve = np.array([by_k[str(k)][j] for k in ks])
            if curve[0] >= 0.3:
                rel.append(float(-np.polyfit(ks, curve, 1)[0] / curve[0]))  # ميل الخط المستقيم = الانخفاض النسبي لكل إطار متخطى.
    mean = {s: {k: float(np.mean(v)) for k, v in by_k.items()} for s, by_k in table.items()}
    res = dict(videos=[Path(v).stem for v in a.videos], weights=Path(a.weights).name,
               f1_by_size_and_stride_mean=mean, f1_by_size_and_stride_per_video=table,
               curves_used=len(rel), relative_loss_per_skipped_frame=float(np.mean(rel)),
               relative_loss_std=float(np.std(rel)),
               note="Validation videos only. Curves with F1 < 0.3 at stride 1 are left out (nothing to lose).")
    (ROOT / "docs/stride_penalty.json").write_text(json.dumps(res, indent=1))  # حفظ النتيجة في docs/stride_penalty.json.
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("f1_by")}, indent=1))


if __name__ == "__main__":
    main()
