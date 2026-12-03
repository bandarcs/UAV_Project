# أداة الاختبار على بيانات أخرى: تختبر النموذج على قواعد بيانات لم يتدرب عليها لمعرفة قدرته على التعميم:
# DroneNet (صور درون قريبة) وPASCAL VOC 2007 (صور طائرات وطيور). نتائجها في جدول 6.7 في التقرير.
"""Test a trained model on datasets it never saw in training.

Supported datasets
  dronenet  DroneNet (github.com/chuanenlin/drone-net): photos of DJI drones, YOLO labels, class "drone".
            The repository's own test list (test.txt) is used.
  voc       PASCAL VOC 2007 test set: only images that contain an aeroplane or a bird; the "difficult"
            objects are left out, as in the VOC protocol.

Examples
  python tools/cross_dataset_eval.py dronenet --root data/external/drone-net
  python tools/cross_dataset_eval.py voc --root data/external/VOCdevkit/VOC2007 --weights weights/yolo11n.pt

Precision, recall and F1 are reported at confidence 0.25 (the operating point of the system) and AP is
computed over every prediction down to confidence 0.001. Results go to runs/cross_dataset/<dataset>__<model>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uav.config import CLASS_ID  # noqa: E402
from uav.detection import Detector, select_device  # noqa: E402
from uav.evaluation import counts_at_threshold, evaluate_detections  # noqa: E402

VOC_MAP = {"aeroplane": "airplane", "bird": "bird"}  # فئات VOC التي تقابل فئاتنا.


# قراءة صور الاختبار في DroneNet وملصقاتها (صيغة YOLO، فئة درون فقط).
def load_dronenet(root: Path):
    items = []
    for line in (root / "test.txt").read_text().split():
        name = Path(line).name
        img, lab = root / "images" / name, root / "normalized-labels" / (Path(name).stem + ".txt")
        if not img.exists() or not lab.exists():
            continue
        h, w = cv2.imread(str(img)).shape[:2]
        boxes = []
        for row in lab.read_text().split("\n"):
            p = row.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(v) for v in p[1:])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        items.append((img, np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), CLASS_ID["drone"])))
    return items, ["drone"]


# قراءة صور اختبار VOC 2007 التي فيها طائرة أو طير، مع ترك الأجسام المعلّمة صعبة (difficult) كما في بروتوكول VOC.
def load_voc(root: Path):
    items = []
    for line in (root / "ImageSets" / "Main" / "test.txt").read_text().split():
        tree = ET.parse(root / "Annotations" / f"{line}.xml")
        boxes, cls = [], []
        for obj in tree.findall("object"):
            name = obj.findtext("name")
            if name not in VOC_MAP or obj.findtext("difficult") == "1":
                continue
            b = obj.find("bndbox")
            boxes.append([float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
            cls.append(CLASS_ID[VOC_MAP[name]])
        if boxes:
            items.append((root / "JPEGImages" / f"{line}.jpg", np.array(boxes, np.float32), np.array(cls)))
    return items, ["airplane", "bird"]


# تشغيل النموذج على كل الصور، ثم حساب mAP@50، والدقة والاسترجاع وF1 عند ثقة 25%، وحفظ النتيجة.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["dronenet", "voc"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--weights", default=str(ROOT / "weights/academic/halmstad_visible_yolo11n.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    items, classes = (load_dronenet if a.dataset == "dronenet" else load_voc)(Path(a.root))
    det = Detector(a.weights, imgsz=a.imgsz, device=select_device("auto"), conf=0.001)  # حد ثقة منخفض لحساب mAP.
    gts, preds = {}, {}
    t0 = time.perf_counter()
    for i, (img, boxes, cls) in enumerate(items):
        b, s, c = det.predict(cv2.imread(str(img)))
        gts[i], preds[i] = (boxes, cls), (b, c, s)
    secs = time.perf_counter() - t0
    ev = evaluate_detections(gts, preds)
    at = counts_at_threshold(gts, preds, conf=0.25, iou_thr=0.5)
    keep = {c: ev["per_class"].get(c, {}).get("ap50") for c in classes}
    res = dict(dataset=a.dataset, images=len(items), objects=int(sum(len(g[1]) for g in gts.values())),
               weights=Path(a.weights).name, imgsz=a.imgsz, classes=classes,
               map50=float(np.mean([v for v in keep.values() if v is not None])) if any(keep.values()) else 0.0,
               ap50_per_class=keep, at_conf_0_25=at, images_per_second=len(items) / secs)
    out = ROOT / "runs" / "cross_dataset"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.dataset}__{Path(a.weights).stem}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
