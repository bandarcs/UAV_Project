# أداة تجربة الأتمتة: تقارن النظام التلقائي بإعدادات ثابتة (حجم 416 و640) على فيديوهات اختبار معلّمة،
# في ثلاث حالات: الفيديو العادي، وجهاز أبطأ 3 مرات، وإضاءة منخفضة. نتائجها في جدول 6.6 في التقرير.
"""Fixed versus automatic processing on labelled test videos, under three conditions.

  normal       the video as recorded
  constrained  the device made three times slower (a real sleep after every detector call)
  low_light    frames darkened to 35 % brightness

Each video is replayed at its real frame rate (live replay), so the frame budget applies.
Every frame is scored against the Halmstad labels. Results: runs/automation_experiment/results.json + .csv

  python tools/automation_experiment.py --videos <V_*.mp4 ...> [--fixed 416 640]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uav.pipeline import run  # noqa: E402


# تعتيم الإطار إلى 35% من سطوعه لمحاكاة الإضاءة المنخفضة.
def darken(frame):
    return (frame.astype(np.float32) * 0.35).astype(np.uint8)


SCENARIOS = {"normal": dict(), "constrained": dict(slowdown=3.0), "low_light": dict(frame_transform=darken)}  # الحالات الثلاث: عادي، جهاز أبطأ، إضاءة منخفضة.


# لكل فيديو ولكل حالة: تشغيل النظام التلقائي ثم الإعدادات الثابتة، وحساب F1 والسرعة ونسبة الإطارات المحللة.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--weights", default="halmstad_visible_yolo11n.pt")
    ap.add_argument("--fixed", nargs="+", type=int, default=[416, 640])
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "automation_experiment")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for video in map(Path, a.videos):
        profiles = None
        for scenario, kw in SCENARIOS.items():
            modes = [("adaptive", None)] + [(f"fixed_{s}", (a.weights, s)) for s in a.fixed]  # التلقائي + الإعدادات الثابتة.
            for mode, fixed in modes:
                out = a.out / video.stem / scenario / mode
                if (out / "summary.json").exists():
                    s = json.loads((out / "summary.json").read_text())
                else:
                    s = run(video, out, ROOT, rate_limited=True, fixed=fixed, profiles=profiles, **kw)
                    profiles = json.loads((out / "calibration.json").read_text())  # نعيد استخدام المعايرة نفسها لكل التشغيلات حتى تكون المقارنة عادلة.
                acc = s.get("accuracy", {})
                c = acc.get("at_confidence_0.25", {})
                frame_ms = [float(r["frame_ms"]) for r in csv.DictReader(open(out / "frames.csv"))]
                budget = 1000 / s["source_properties"]["fps"]  # الوقت المتاح لكل إطار حتى نلحق بسرعة الفيديو.
                rows.append(dict(video=video.stem, scenario=scenario, mode=mode,
                                 f1=c.get("f1"), precision=c.get("precision"), recall=c.get("recall"),
                                 map50=acc.get("map50"), fps=round(s["end_to_end_processing_fps"], 2),
                                 analysed_pct=round(100 * s["analysed_frames"] / s["decoded_frames"], 1),
                                 deadline_met_pct=round(100 * float(np.mean(np.array(frame_ms) <= budget)), 1),
                                 decisions=s["runtime_decisions"], config_usage=s["config_usage"]))
                print(rows[-1], flush=True)
    (a.out / "results.json").write_text(json.dumps(rows, indent=2))
    with open(a.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "config_usage"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("saved", a.out / "results.csv")


if __name__ == "__main__":
    main()
