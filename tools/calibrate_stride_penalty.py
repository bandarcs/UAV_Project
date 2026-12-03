# أداة قياس تكلفة تخطي الإطارات: على فيديوهات التحقق نحسب كم ينقص F1 عن كل إطار نتخطاه.
# النتيجة (حوالي 3% لكل إطار) هي قيمة stride_penalty في uav/config.py التي يستخدمها مدير النماذج.
#   python tools/calibrate_stride_penalty.py --videos <فيديوهات التحقق> [--sizes 416 512 640] [--max-stride 8]
import argparse  # لقراءة الأوامر.
import json  # لكتابة النتيجة.
import sys  # مسارات بايثون.
from pathlib import Path  # المسارات.

import cv2  # مكتبة OpenCV.
import numpy as np  # مكتبة المصفوفات.

ROOT = Path(__file__).resolve().parents[1]  # مجلد المشروع.
sys.path.insert(0, str(ROOT))  # حتى نستخدم ملفات uav.

from uav.datasets import find_labels, load_ground_truth  # noqa: E402  قراءة الملصقات.
from uav.detection import Detector, select_device  # noqa: E402  الكاشف.
from uav.evaluation import counts_at_threshold  # noqa: E402  حساب F1.
from uav.tracking import Tracker  # noqa: E402  المتتبّع.


def detect_all(video, weights, size, device):  # تشغيل الكاشف على كل إطارات الفيديو مرة واحدة وحفظ النتائج.
    det = Detector(str(weights), imgsz=size, device=device)  # الكاشف.
    cap, out = cv2.VideoCapture(str(video)), []  # الفيديو والنتائج.
    while True:  # حتى النهاية.
        ok, frame = cap.read()  # قراءة إطار.
        if not ok:  # انتهى.
            break  # نخرج.
        out.append(det.predict(frame))  # الكشف.
    cap.release()  # إغلاق الفيديو.
    return out  # نتائج كل الإطارات.


def simulate(dets, stride):  # محاكاة تحليل إطار من كل stride، مثل النظام: المتتبّع يتوقع في الإطارات المتخطاة.
    tracker, preds = Tracker(), {}  # متتبّع جديد والنتائج.
    for i, (b, s, c) in enumerate(dets):  # لكل إطار.
        tracks = tracker.update(b, s, c) if i % stride == 0 else tracker.predict_only()  # تحليل أو توقع.
        preds[i] = (np.array([t["box"] for t in tracks], np.float32).reshape(-1, 4),  # المربعات،
                    np.array([t["cls"] for t in tracks], int), np.array([t["score"] for t in tracks], np.float32))  # والفئات والثقة.
    return preds  # النتائج.


def main():  # لكل فيديو ولكل حجم: F1 عند تخطي 0 إلى 7 إطارات، ثم متوسط الانخفاض لكل إطار متخطى.
    ap = argparse.ArgumentParser(description="Accuracy lost per skipped frame, measured on validation videos")  # قارئ الأوامر.
    ap.add_argument("--videos", nargs="+", required=True)  # فيديوهات التحقق.
    ap.add_argument("--weights", default=str(ROOT / "weights/academic/halmstad_visible_yolo11n.pt"))  # النموذج.
    ap.add_argument("--sizes", nargs="+", type=int, default=[416, 512, 640])  # أحجام الصورة.
    ap.add_argument("--max-stride", type=int, default=8)  # أكبر تخطٍّ.
    a = ap.parse_args()  # قراءة الأوامر.
    device = select_device("auto")  # الجهاز.
    table = {}  # F1 لكل (حجم، تخطٍّ) ولكل فيديو.
    for video in map(Path, a.videos):  # لكل فيديو.
        gts = load_ground_truth(find_labels(video))  # الملصقات.
        for size in a.sizes:  # لكل حجم.
            dets = detect_all(video, a.weights, size, device)  # الكشف مرة واحدة.
            for k in range(1, a.max_stride + 1):  # لكل تخطٍّ.
                p = simulate(dets, k)  # المحاكاة.
                ids = sorted(set(p) & set(gts))  # الإطارات المشتركة.
                f1 = counts_at_threshold({i: gts[i] for i in ids}, {i: p[i] for i in ids})["f1"]  # حساب F1.
                table.setdefault(str(size), {}).setdefault(str(k), []).append(f1)  # نحفظه.
            print(video.stem, size, [round(table[str(size)][str(k)][-1], 3) for k in range(1, a.max_stride + 1)], flush=True)  # طباعة.
    ks = np.arange(1, a.max_stride + 1)  # قيم التخطي.
    rel = []  # الانخفاض النسبي لكل إطار متخطى.
    for size, by_k in table.items():  # لكل حجم.
        for j in range(len(a.videos)):  # لكل فيديو.
            curve = np.array([by_k[str(k)][j] for k in ks])  # منحنى F1 مقابل التخطي.
            if curve[0] >= 0.3:  # نتجاهل الفيديوهات التي F1 فيها ضعيف أصلاً.
                rel.append(float(-np.polyfit(ks, curve, 1)[0] / curve[0]))  # ميل الخط ÷ F1 بدون تخطٍّ.
    res = dict(videos=[Path(v).stem for v in a.videos], weights=Path(a.weights).name, f1_by_size_and_stride_per_video=table,  # النتيجة،
               curves_used=len(rel), relative_loss_per_skipped_frame=float(np.mean(rel)), relative_loss_std=float(np.std(rel)))  # والمتوسط.
    (ROOT / "docs/stride_penalty.json").write_text(json.dumps(res, indent=1))  # الحفظ في docs/stride_penalty.json.
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("f1_by")}, indent=1))  # طباعة الملخص.


if __name__ == "__main__":  # عند التشغيل المباشر.
    main()  # نبدأ.
