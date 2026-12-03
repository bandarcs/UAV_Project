# أداة الاختبار على بيانات لم يتدرب عليها النموذج، لمعرفة قدرته على التعميم:
#   dronenet: صور درون DJI قريبة (github.com/chuanenlin/drone-net)، نستخدم قائمة الاختبار test.txt الخاصة بها.
#   voc: صور اختبار PASCAL VOC 2007 التي فيها طائرة أو طير، مع ترك الأجسام المعلّمة صعبة (difficult).
#   مثال: python tools/cross_dataset_eval.py dronenet --root data/external/drone-net
#   مثال: python tools/cross_dataset_eval.py voc --root data/external/VOCdevkit/VOC2007 --weights weights/yolo11n.pt
# النتائج في runs/cross_dataset/<البيانات>__<النموذج>.json
import argparse  # لقراءة الأوامر.
import json  # لكتابة النتيجة.
import sys  # مسارات بايثون.
import time  # لقياس الزمن.
import xml.etree.ElementTree as ET  # لقراءة ملفات XML في VOC.
from pathlib import Path  # المسارات.

import cv2  # مكتبة OpenCV.
import numpy as np  # مكتبة المصفوفات.

ROOT = Path(__file__).resolve().parents[1]  # مجلد المشروع.
sys.path.insert(0, str(ROOT))  # حتى نستخدم ملفات uav.

from uav.config import CLASS_ID  # noqa: E402  أرقام الفئات.
from uav.detection import Detector, select_device  # noqa: E402  الكاشف.
from uav.evaluation import counts_at_threshold, evaluate_detections  # noqa: E402  حساب الدقة.

VOC_MAP = {"aeroplane": "airplane", "bird": "bird"}  # فئات VOC التي تقابل فئاتنا.


def load_dronenet(root):  # قراءة صور اختبار DroneNet وملصقاتها (صيغة YOLO، فئة درون فقط).
    items = []  # الصور والملصقات.
    for line in (root / "test.txt").read_text().split():  # كل صورة في قائمة الاختبار.
        name = Path(line).name  # اسم الصورة.
        img, lab = root / "images" / name, root / "normalized-labels" / (Path(name).stem + ".txt")  # الصورة وملف ملصقاتها.
        if not img.exists() or not lab.exists():  # ناقصة.
            continue  # نتجاوزها.
        h, w = cv2.imread(str(img)).shape[:2]  # أبعاد الصورة.
        boxes = []  # المربعات.
        for row in lab.read_text().split("\n"):  # كل سطر.
            p = row.split()  # القيم.
            if len(p) == 5:  # سطر كامل: الفئة والمركز والحجم.
                cx, cy, bw, bh = (float(v) for v in p[1:])  # كنسب من الصورة.
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])  # إلى زوايا بالبكسل.
        items.append((img, np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), CLASS_ID["drone"])))  # كلها درون.
    return items, ["drone"]  # الصور والفئات المقيّمة.


def load_voc(root):  # قراءة صور اختبار VOC 2007 التي فيها طائرة أو طير.
    items = []  # الصور والملصقات.
    for line in (root / "ImageSets" / "Main" / "test.txt").read_text().split():  # كل صورة اختبار.
        tree = ET.parse(root / "Annotations" / f"{line}.xml")  # ملف ملصقاتها.
        boxes, cls = [], []  # المربعات والفئات.
        for obj in tree.findall("object"):  # كل جسم.
            name = obj.findtext("name")  # اسمه.
            if name not in VOC_MAP or obj.findtext("difficult") == "1":  # ليس طائرة أو طيراً، أو صعب.
                continue  # نتجاوزه.
            b = obj.find("bndbox")  # المربع.
            boxes.append([float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])  # الزوايا.
            cls.append(CLASS_ID[VOC_MAP[name]])  # رقم الفئة.
        if boxes:  # فيها طائرة أو طير.
            items.append((root / "JPEGImages" / f"{line}.jpg", np.array(boxes, np.float32), np.array(cls)))  # نضيفها.
    return items, ["airplane", "bird"]  # الصور والفئات المقيّمة.


def main():  # تشغيل النموذج على كل الصور وحساب mAP@50 وF1 عند ثقة 25%.
    ap = argparse.ArgumentParser(description="Test a trained model on a dataset it never saw in training")  # قارئ الأوامر.
    ap.add_argument("dataset", choices=["dronenet", "voc"])  # البيانات.
    ap.add_argument("--root", required=True)  # مجلدها.
    ap.add_argument("--weights", default=str(ROOT / "weights/academic/halmstad_visible_yolo11n.pt"))  # النموذج.
    ap.add_argument("--imgsz", type=int, default=640)  # حجم الصورة.
    a = ap.parse_args()  # قراءة الأوامر.
    items, classes = (load_dronenet if a.dataset == "dronenet" else load_voc)(Path(a.root))  # قراءة البيانات.
    det = Detector(a.weights, imgsz=a.imgsz, device=select_device("auto"), conf=0.001)  # حد ثقة منخفض لحساب mAP.
    gts, preds = {}, {}  # الملصقات والكشوف.
    t0 = time.perf_counter()  # البداية.
    for i, (img, boxes, cls) in enumerate(items):  # لكل صورة.
        b, s, c = det.predict(cv2.imread(str(img)))  # الكشف.
        gts[i], preds[i] = (boxes, cls), (b, c, s)  # نحفظ.
    secs = time.perf_counter() - t0  # الزمن.
    ev = evaluate_detections(gts, preds)  # التقييم بطريقة COCO.
    keep = {c: ev["per_class"].get(c, {}).get("ap50") for c in classes}  # AP50 لكل فئة مقيّمة.
    res = dict(dataset=a.dataset, images=len(items), objects=int(sum(len(g[1]) for g in gts.values())),  # البيانات وعدد الأجسام،
               weights=Path(a.weights).name, imgsz=a.imgsz, classes=classes,  # النموذج والحجم،
               map50=float(np.mean([v for v in keep.values() if v is not None])) if any(keep.values()) else 0.0,  # mAP50،
               ap50_per_class=keep, at_conf_0_25=counts_at_threshold(gts, preds, conf=0.25, iou_thr=0.5),  # ولكل فئة، وعند ثقة 25%،
               images_per_second=len(items) / secs)  # والسرعة.
    out = ROOT / "runs" / "cross_dataset"  # مجلد النتائج.
    out.mkdir(parents=True, exist_ok=True)  # إنشاؤه.
    (out / f"{a.dataset}__{Path(a.weights).stem}.json").write_text(json.dumps(res, indent=1, default=float))  # الحفظ.
    print(json.dumps(res, indent=1, default=float))  # طباعة.


if __name__ == "__main__":  # عند التشغيل المباشر.
    main()  # نبدأ.
