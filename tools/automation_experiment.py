# أداة تجربة الأتمتة: تقارن مدير النماذج (التلقائي) بإعدادين ثابتين (حجم 416 و640) على فيديوهات اختبار معلّمة،
# في ثلاث حالات: الفيديو كما هو، وجهاز أبطأ 3 مرات، وإضاءة منخفضة. كل فيديو يُشغّل بسرعته الحقيقية،
# وكل إطار يُقارن بملصقات Halmstad. النتائج في runs/automation_experiment/results.json و results.csv
#   مثال: python tools/automation_experiment.py --videos V_AIRPLANE_003.mp4 V_DRONE_026.mp4 V_HELICOPTER_022.mp4
import argparse  # لقراءة الأوامر.
import csv  # لكتابة الجدول.
import json  # لقراءة وكتابة JSON.
import sys  # مسارات بايثون.
from pathlib import Path  # المسارات.

import numpy as np  # مكتبة المصفوفات.

ROOT = Path(__file__).resolve().parents[1]  # مجلد المشروع.
sys.path.insert(0, str(ROOT))  # حتى نستخدم ملفات uav.

from uav.pipeline import run  # noqa: E402  خط المعالجة نفسه المستخدم في النظام.


def darken(frame):  # تعتيم الإطار إلى 35% من سطوعه لمحاكاة الإضاءة المنخفضة.
    return (frame.astype(np.float32) * 0.35).astype(np.uint8)  # ضرب كل بكسل في 0.35.


SCENARIOS = {"normal": dict(), "constrained": dict(slowdown=3.0), "low_light": dict(frame_transform=darken)}  # الحالات الثلاث.


def main():  # لكل فيديو ولكل حالة: التلقائي ثم الإعدادات الثابتة، وحساب F1 والسرعة ونسبة الإطارات المحللة.
    ap = argparse.ArgumentParser(description="Fixed versus automatic processing on labelled test videos")  # قارئ الأوامر.
    ap.add_argument("--videos", nargs="+", required=True)  # فيديوهات الاختبار.
    ap.add_argument("--weights", default="halmstad_visible_yolo11n.pt")  # النموذج في الإعدادات الثابتة.
    ap.add_argument("--fixed", nargs="+", type=int, default=[416, 640])  # أحجام الإعدادات الثابتة.
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "automation_experiment")  # مجلد النتائج.
    a = ap.parse_args()  # قراءة الأوامر.
    a.out.mkdir(parents=True, exist_ok=True)  # إنشاء المجلد.
    rows = []  # النتائج.
    for video in map(Path, a.videos):  # لكل فيديو.
        profiles = None  # المعايرة (تُقاس أول مرة ثم يُعاد استخدامها حتى تكون المقارنة عادلة).
        for scenario, kw in SCENARIOS.items():  # لكل حالة.
            modes = [("adaptive", None)] + [(f"fixed_{s}", (a.weights, s)) for s in a.fixed]  # التلقائي + الثابت.
            for mode, fixed in modes:  # لكل طريقة.
                out = a.out / video.stem / scenario / mode  # مجلد هذا التشغيل.
                if (out / "summary.json").exists():  # شُغّل من قبل.
                    s = json.loads((out / "summary.json").read_text())  # نقرأ نتيجته.
                else:  # أول مرة.
                    s = run(video, out, ROOT, rate_limited=True, fixed=fixed, profiles=profiles, **kw)  # التشغيل بالسرعة الحقيقية.
                    profiles = json.loads((out / "calibration.json").read_text())  # نحفظ المعايرة.
                c = s.get("accuracy", {}).get("at_confidence_0.25", {})  # الدقة عند ثقة 25%.
                frame_ms = [float(r["frame_ms"]) for r in csv.DictReader(open(out / "frames.csv"))]  # زمن كل إطار.
                budget = 1000 / s["source_properties"]["fps"]  # الوقت المتاح لكل إطار.
                rows.append(dict(video=video.stem, scenario=scenario, mode=mode, f1=c.get("f1"),  # النتيجة: الفيديو والحالة والطريقة وF1،
                                 precision=c.get("precision"), recall=c.get("recall"), map50=s.get("accuracy", {}).get("map50"),  # والدقة والاسترجاع وmAP50،
                                 fps=round(s["end_to_end_processing_fps"], 2),  # والسرعة،
                                 analysed_pct=round(100 * s["analysed_frames"] / s["decoded_frames"], 1),  # ونسبة الإطارات المحللة،
                                 deadline_met_pct=round(100 * float(np.mean(np.array(frame_ms) <= budget)), 1),  # ونسبة الإطارات التي لحقت بالوقت،
                                 decisions=s["runtime_decisions"], config_usage=s["config_usage"]))  # وعدد القرارات والإعدادات المستخدمة.
                print(rows[-1], flush=True)  # طباعة.
    (a.out / "results.json").write_text(json.dumps(rows, indent=2))  # حفظ JSON.
    with open(a.out / "results.csv", "w", newline="") as f:  # حفظ CSV.
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "config_usage"], extrasaction="ignore")  # الأعمدة.
        w.writeheader()  # العناوين.
        w.writerows(rows)  # الصفوف.
    print("saved", a.out / "results.csv")  # طباعة.


if __name__ == "__main__":  # عند التشغيل المباشر.
    main()  # نبدأ.
