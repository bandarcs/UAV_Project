#!/usr/bin/env python3
# ملف المختبر (يعمل قبل تشغيل النظام وليس أثناءه): هنا جهزنا البيانات ودرّبنا النماذج وقيّمناها.
# الخطوات بالترتيب: تحويل فيديوهات Halmstad إلى صور وملصقات ← فحص البيانات وتنظيفها ← تقسيمها حسب المشهد
# ← التدريب ← التقييم ← كتابة نتائج التحقق (docs/validation_profiles.json) التي يستخدمها مدير النماذج.
# الأوامر (من مجلد المشروع):
#   python lab/uav_lab.py convert-halmstad --src <مجلد Video_V> --out data/raw/halmstad --modality V
#   python lab/uav_lab.py prepare --sources halmstad_vis --name halmstad_v   ← فحص وتقسيم
#   python lab/uav_lab.py experiments   ← قائمة التجارب
#   python lab/uav_lab.py train --exp H1_halmstadV_yolo11n_cpu   ← تدريب
#   python lab/uav_lab.py evaluate --exp H3_halmstadV_yolo11n_ft --data halmstad_v --split test --imgsz 512   ← تقييم
#   python lab/uav_lab.py profile --exp H3_halmstadV_yolo11n_ft --data halmstad_v --sizes 416 512 640 --modality visible   ← نتائج التحقق
import argparse  # لقراءة الأوامر من سطر الأوامر.
import csv  # لقراءة وكتابة جداول CSV.
import hashlib  # لحساب البصمات.
import json  # لقراءة وكتابة ملفات JSON.
import math  # دوال رياضية.
import os  # متغيرات النظام وروابط الملفات.
import platform  # معلومات الجهاز ونظام التشغيل.
import random  # الأرقام العشوائية (لتثبيتها).
import re  # البحث في النصوص بالأنماط.
import shutil  # نسخ الملفات.
import sys  # مسارات بايثون.
import time  # الوقت.
from collections import Counter, defaultdict  # عدادات وقواميس بقيمة افتراضية.
from pathlib import Path  # المسارات.

import numpy as np  # مكتبة المصفوفات.

os.environ.setdefault("YOLO_VERBOSE", "False")  # إخفاء الرسائل الكثيرة لمكتبة YOLO.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # حتى يستطيع المختبر استخدام ملفات مجلد uav.
from uav.automation import file_sha256  # noqa: E402  بصمة ملف النموذج.
from uav.config import CLASSES, CLASS_ID as CLS_ID  # noqa: E402  أسماء الفئات وأرقامها.
from uav.datasets import parse_halmstad_mat  # noqa: E402  قارئ ملصقات Halmstad.
from uav.detection import Detector, select_device, sync_device  # noqa: E402  الكاشف نفسه المستخدم في النظام.
from uav.evaluation import SIZE_BUCKETS, box_iou, evaluate_detections  # noqa: E402  حساب الدقة نفسه المستخدم في النظام.

ROOT = Path(__file__).resolve().parents[1]  # مجلد المشروع.
DATA_PROC = ROOT / "data" / "processed"  # البيانات بعد الفحص والتقسيم (جاهزة للتدريب).
EXP_DIR = ROOT / "lab" / "experiments"  # سجل التجارب ونتائج التدريب والتقييم.
WEIGHTS_DIR = ROOT / "weights"  # مجلد النماذج.
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}  # امتدادات الصور المقبولة.
CLASS_MAP = {"airplane": "airplane", "helicopter": "helicopter", "drone": "drone", "bird": "bird"}  # أسماء فئات Halmstad ← أسماؤنا.

SOURCES = {  # مصادر البيانات: مكانها، ونمط يستخرج اسم الفيديو من اسم الصورة، ونسب التقسيم (تدريب، تحقق، اختبار).
    "halmstad_vis": dict(root="data/raw/halmstad", group_regex=r"^(.*)_f\d+$", split_ratios=(0.70, 0.15, 0.15)),  # الفيديوهات العادية.
    "halmstad_ir": dict(root="data/raw/halmstad_ir", group_regex=r"^(.*)_f\d+$", split_ratios=(0.70, 0.15, 0.15)),  # الفيديوهات الحرارية.
}  # نهاية المصادر.

_BASE_YOLO = dict(imgsz=640, epochs=60, batch=16, optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=5e-4,  # إعدادات التدريب الأساسية،
                  warmup_epochs=3, patience=15, seed=42, cos_lr=False, close_mosaic=10)  # وكل تجربة تغيّر ما تحتاجه.
EXPERIMENTS = {  # تجارب التدريب التي نفذناها (كلها على معالج بدون كرت شاشة).
    "H1_halmstadV_yolo11n_cpu": {**_BASE_YOLO, "data": "halmstad_v", "model": "yolo11n.pt",  # H1: النموذج العادي من أوزان COCO،
                                 "imgsz": 512, "epochs": 6, "patience": 0, "workers": 2, "freeze": 10},  # 6 دورات مع تجميد أول 10 طبقات.
    "H2_halmstadIR_yolo11n_cpu": {**_BASE_YOLO, "data": "halmstad_ir", "model": "yolo11n.pt",  # H2: النموذج الحراري من أوزان COCO،
                                  "imgsz": 320, "epochs": 10, "patience": 0, "workers": 2},  # 10 دورات بحجم صورة 320.
    "H3_halmstadV_yolo11n_ft": {**_BASE_YOLO, "data": "halmstad_v", "model": "weights/academic/halmstad_visible_yolo11n.pt",  # H3: تكملة H1،
                                "imgsz": 512, "epochs": 6, "lr0": 0.003, "warmup_epochs": 0, "patience": 0, "workers": 2},  # 6 دورات بكل الطبقات (النموذج المستخدم).
    "H4_halmstadV_dronenet_ft": {**_BASE_YOLO, "data": "halmstad_v_dronenet", "model": "weights/academic/halmstad_visible_yolo11n.pt",  # H4: تكملة H3 مع DroneNet،
                                 "imgsz": 512, "epochs": 3, "lr0": 0.002, "warmup_epochs": 0, "patience": 0, "workers": 2},  # 3 دورات (نموذج تجريبي).
}  # نهاية التجارب.


def log(msg):  # تطبع رسالة مع الوقت الحالي.
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # الطباعة.


def save_json(obj, path):  # تحفظ البيانات في ملف JSON وتحوّل أنواع numpy إلى أنواع عادية.
    path.parent.mkdir(parents=True, exist_ok=True)  # إنشاء المجلد إذا لم يوجد.

    def default(o):  # تحويل الأنواع التي لا يعرفها JSON.
        if isinstance(o, np.integer):  # عدد صحيح من numpy.
            return int(o)  # عدد عادي.
        if isinstance(o, np.floating):  # عدد عشري من numpy.
            return None if not np.isfinite(o) else float(o)  # NaN تصير null.
        if isinstance(o, np.ndarray):  # مصفوفة.
            return o.tolist()  # قائمة.
        if isinstance(o, Path):  # مسار.
            return str(o)  # نص.
        raise TypeError(type(o))  # نوع غير معروف.

    with open(path, "w", encoding="utf-8") as f:  # فتح الملف للكتابة.
        json.dump(obj, f, indent=2, ensure_ascii=False, default=default)  # الكتابة.


def load_json(path, default=None):  # تقرأ ملف JSON، وإذا لم يوجد ترجع القيمة الافتراضية.
    if not Path(path).exists():  # الملف غير موجود.
        return default  # القيمة الافتراضية.
    with open(path, "r", encoding="utf-8") as f:  # فتح الملف.
        return json.load(f)  # القراءة.


def seed_everything(seed=42):  # تثبيت العشوائية حتى يعطي التدريب والتقسيم النتيجة نفسها إذا أعدناه.
    random.seed(seed)  # عشوائية بايثون.
    np.random.seed(seed)  # عشوائية numpy.
    os.environ["PYTHONHASHSEED"] = str(seed)  # ترتيب القواميس.
    import torch  # مكتبة PyTorch.
    torch.manual_seed(seed)  # عشوائية PyTorch.


def hardware_info(device):  # معلومات الجهاز تُحفظ مع كل تدريب وتقييم.
    import torch  # مكتبة PyTorch.
    import ultralytics  # مكتبة YOLO.
    gpu = str(device) not in ("cpu", "mps") and torch.cuda.is_available()  # هل يوجد كرت NVIDIA مستخدم.
    return {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,  # النظام والنسخ،
            "ultralytics": ultralytics.__version__, "cpu_cores": os.cpu_count(), "device": str(device),  # وعدد الأنوية والجهاز،
            "accelerator": torch.cuda.get_device_name(0) if gpu else "Apple Silicon GPU (MPS)" if str(device) == "mps" else "none (CPU only)"}  # وكرت الشاشة.


def sha1_lines(lines):  # بصمة قصيرة لنسخة البيانات: تتغير إذا تغيّرت أي صورة أو ملصق.
    h = hashlib.sha1()  # أداة البصمة.
    for s in lines:  # لكل سطر.
        h.update(s.encode())  # نضيفه.
        h.update(b"\n")  # مع فاصل.
    return h.hexdigest()[:12]  # أول 12 حرفاً.


def image_size(path):  # عرض الصورة وارتفاعها بدون تحميلها كاملة.
    from PIL import Image  # مكتبة الصور.
    with Image.open(path) as im:  # فتح الصورة.
        return im.size  # (العرض، الارتفاع).


def read_frames_csv(root):  # قراءة بيانات Halmstad بعد تحويلها: الصور في frames والملصقات في labels.csv.
    ann = defaultdict(list)  # لكل (فيديو، إطار) قائمة مربعات.
    with open(root / "labels.csv", newline="") as f:  # فتح ملف الملصقات.
        for r in csv.DictReader(f):  # لكل صف.
            ann[(r["video"], int(r["frame"]))].append(  # نضيف المربع للإطار.
                (r["label"].lower(), float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])))  # الفئة والمربع.
    out = []  # الصور.
    for img in sorted((root / "frames").rglob("*")):  # كل الملفات في مجلد الصور.
        if img.suffix.lower() not in IMG_EXTS:  # ليست صورة.
            continue  # نتجاوزها.
        m = re.match(r"^(.*)_f(\d+)$", img.stem)  # اسم الصورة فيه اسم الفيديو ورقم الإطار، مثل V_DRONE_001_f000030.
        if not m:  # اسم غير متوقع.
            continue  # نتجاوزها.
        rows = ann.get((m.group(1), int(m.group(2))), [])  # مربعات هذا الإطار.
        w, h = image_size(img)  # أبعاد الصورة.
        out.append(dict(image=img, labels=[r[0] for r in rows],  # الصورة والفئات،
                        boxes=np.array([[x, y, x + bw, y + bh] for _, x, y, bw, bh in rows], np.float32).reshape(-1, 4),  # والمربعات كزوايا،
                        split=None, w=w, h=h))  # والتقسيم لاحقاً.
    return out  # قائمة الصور.


def extract_frames(video, out_dir, stride=5, prefix=None):  # تحفظ إطاراً من كل stride إطار كصورة JPG.
    import cv2  # مكتبة OpenCV.
    out_dir.mkdir(parents=True, exist_ok=True)  # إنشاء المجلد.
    cap = cv2.VideoCapture(str(video))  # فتح الفيديو.
    prefix = prefix or video.stem  # بداية اسم الصورة.
    i = n = 0  # رقم الإطار، وعدد الصور المحفوظة.
    while True:  # حتى نهاية الفيديو.
        ok, frame = cap.read()  # قراءة إطار.
        if not ok:  # انتهى.
            break  # نخرج.
        if i % stride == 0:  # إطار من كل stride.
            cv2.imwrite(str(out_dir / f"{prefix}_f{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])  # الحفظ برقم الإطار الأصلي.
            n += 1  # عدّ الصورة.
        i += 1  # الإطار التالي.
    cap.release()  # إغلاق الفيديو.
    return n  # عدد الصور.


def convert_halmstad(src, out_root, modality="V", stride=30, max_per_class=None):  # تحويل فيديوهات Halmstad إلى صور + labels.csv.
    import cv2  # مكتبة OpenCV.
    per_class = Counter()  # عدد الفيديوهات لكل فئة.
    rows, stats = [], Counter()  # صفوف الملصقات والإحصائيات.
    (out_root / "frames").mkdir(parents=True, exist_ok=True)  # مجلد الصور.
    for v in sorted(src.glob(f"{modality}_*.mp4")):  # كل فيديو (V_ للعادي و IR_ للحراري).
        cls_name = v.stem.split("_")[-2].lower()  # فئة الفيديو من اسمه، مثل V_DRONE_001 ← drone.
        if max_per_class and per_class[cls_name] >= max_per_class:  # حد أعلى اختياري لعدد الفيديوهات.
            continue  # نتجاوزه.
        lab = v.with_name(v.stem + "_LABELS.mat")  # ملف ملصقات الفيديو.
        if not lab.exists():  # غير موجود.
            stats["missing_labels"] += 1  # نعدّه.
            continue  # نتجاوز الفيديو.
        frames = parse_halmstad_mat(lab)  # قراءة الملصقات بالقارئ الذي كتبناه.
        n = extract_frames(v, out_root / "frames" / v.stem, stride, prefix=v.stem)  # حفظ إطار من كل 30.
        cap = cv2.VideoCapture(str(v))  # فتح الفيديو.
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # عدد إطاراته.
        cap.release()  # إغلاقه.
        if abs(len(frames) - total) > 2:  # عدد إطارات الملصقات لا يطابق الفيديو.
            stats["frame_count_mismatch"] += 1  # نعدّه للتقرير.
        for f in range(0, min(total, len(frames)), stride):  # الإطارات المحفوظة فقط.
            for c, b in frames[f]:  # كل مربع في الإطار.
                rows.append(dict(video=v.stem, frame=f, label=c, x=b[0], y=b[1], w=b[2], h=b[3]))  # صف في labels.csv.
                stats[f"boxes_{c}"] += 1  # عدد المربعات لكل فئة.
        per_class[cls_name] += 1  # عدّ الفيديو.
        stats["videos"] += 1  # عدد الفيديوهات.
        stats["frames"] += n  # عدد الصور.
    with open(out_root / "labels.csv", "w", newline="") as fcsv:  # كتابة ملف الملصقات.
        w = csv.DictWriter(fcsv, fieldnames=["video", "frame", "label", "x", "y", "w", "h"])  # الأعمدة.
        w.writeheader()  # العناوين.
        w.writerows(rows)  # الصفوف.
    res = {"modality": modality, "stride": stride, "videos_per_class": dict(per_class), **stats}  # تقرير التحويل.
    save_json(res, out_root / "conversion_report.json")  # حفظه.
    log(f"Halmstad {modality}: {res}")  # طباعته.
    return res  # التقرير.


def phash64(path):  # بصمة الصورة (perceptual hash): رقم من 64 بت يبقى متقارباً للصور المتشابهة حتى لو تغيّر حجمها.
    import cv2  # مكتبة OpenCV.
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)  # قراءة الصورة بالرمادي.
    if img is None:  # تعذرت القراءة.
        return None  # لا بصمة.
    img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)  # تصغيرها إلى 32×32.
    d = cv2.dct(img)[:8, :8]  # تحويل DCT ونأخذ أهم 8×8 قيم (الشكل العام للصورة).
    bits = (d > np.median(d[1:].ravel() if d.size > 1 else d)).ravel()  # كل قيمة أكبر من الوسيط = 1، وإلا 0.
    return int("".join("1" if b else "0" for b in bits), 2)  # الـ64 بت كرقم واحد.


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # جدول جاهز: عدد البتات 1 في كل رقم من 0 إلى 255.


def hamming_neighbors(hashes, thr, chunk=512):  # أزواج الصور التي تختلف بصمتها في thr بت أو أقل (صور متشابهة جداً).
    n = len(hashes)  # عدد الصور.
    for s in range(0, n, chunk):  # نقارن 512 صورة في كل مرة لتوفير الذاكرة.
        a = hashes[s:s + chunk]  # الدفعة الحالية.
        x = (a[:, None] ^ hashes[None, :]).view(np.uint8).reshape(len(a), n, 8)  # XOR يعطي البتات المختلفة.
        dist = _POP8[x].sum(axis=2)  # عدد البتات المختلفة = مسافة هامنج.
        ii, jj = np.nonzero(dist <= thr)  # الأزواج القريبة.
        for i, j in zip(ii + s, jj):  # لكل زوج.
            if i < j:  # كل زوج مرة واحدة.
                yield int(i), int(j)  # نعطي الزوج.


def same_objects(a, b):  # هل في الصورتين الفئات نفسها في الأماكن نفسها تقريباً؟ (تأكيد أنهما شبه نسخة).
    if len(a["cls"]) != len(b["cls"]) or sorted(a["cls"].tolist()) != sorted(b["cls"].tolist()):  # فئات مختلفة.
        return False  # ليستا نسخة.
    if len(a["cls"]) == 0:  # صورتان بدون أجسام.
        return True  # متشابهتان.
    na = a["boxes"] / np.array([a["w"], a["h"], a["w"], a["h"]], np.float32)  # المربعات كنسب من حجم الصورة الأولى.
    nb = b["boxes"] / np.array([b["w"], b["h"], b["w"], b["h"]], np.float32)  # وكذلك الثانية.
    ca, cb = (na[:, :2] + na[:, 2:]) / 2, (nb[:, :2] + nb[:, 2:]) / 2  # مراكز المربعات.
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2).min(axis=1)  # أقرب مسافة لكل جسم.
    return bool((d < 0.03).all())  # كل الأجسام في المكان نفسه تقريباً (أقل من 3% من الصورة).


class UnionFind:  # أداة لتجميع العناصر المترابطة: إذا كانت أ تشبه ب، وب تشبه ج، فالثلاث في مجموعة واحدة.
    def __init__(self, n):  # n عنصر.
        self.p = list(range(n))  # كل عنصر في مجموعته الخاصة في البداية.

    def find(self, x):  # تعطي رئيس مجموعة العنصر.
        while self.p[x] != x:  # نصعد حتى نصل للرئيس.
            self.p[x] = self.p[self.p[x]]  # نختصر الطريق للمرات القادمة.
            x = self.p[x]  # نصعد خطوة.
        return x  # الرئيس.

    def union(self, a, b):  # تدمج مجموعتي عنصرين.
        ra, rb = self.find(a), self.find(b)  # رئيسا المجموعتين.
        if ra != rb:  # مجموعتان مختلفتان.
            self.p[rb] = ra  # ندمجهما.


def inspect_and_clean(samples, cfg, source, near_dup_thr=4):  # فحص كل صورة وملصقاتها وتنظيفها، مع تقرير بكل مشكلة.
    import cv2  # مكتبة OpenCV.
    from PIL import Image  # مكتبة الصور.
    rep = Counter()  # عدادات التقرير.
    issues = defaultdict(list)  # أمثلة على المشاكل.
    raw_classes = Counter()  # أسماء الفئات الأصلية.
    clean = []  # الصور السليمة.
    for s in samples:  # لكل صورة.
        rep["images_found"] += 1  # عدّها.
        try:  # فحص التلف.
            with Image.open(s["image"]) as im:  # فتح الصورة.
                im.verify()  # التأكد أن الملف غير تالف.
            if cv2.imread(str(s["image"])) is None:  # OpenCV لا يستطيع قراءتها.
                raise ValueError("cv2 cannot decode")  # نعدّها تالفة.
        except Exception as e:  # صورة تالفة.
            rep["corrupted_images"] += 1  # عدّها.
            issues["corrupted"].append(f"{s['image'].name}: {e}")  # مثال.
            continue  # نتجاوزها.
        w, h = s["w"], s["h"]  # أبعاد الصورة.
        boxes, labels = [], []  # المربعات والفئات السليمة.
        for b, lab in zip(s["boxes"], s["labels"]):  # لكل مربع.
            raw_classes[lab] += 1  # عدّ الفئة الأصلية.
            rep["annotations_raw"] += 1  # عدّ المربع.
            if lab not in CLASS_MAP:  # فئة غير معروفة.
                rep["unknown_class"] += 1  # عدّها.
                issues["unknown_class"].append(f"{s['image'].name}: '{lab}'")  # مثال.
                continue  # نتجاوز المربع.
            x1, y1, x2, y2 = map(float, b)  # الزوايا.
            if not all(map(math.isfinite, (x1, y1, x2, y2))):  # قيم غير صحيحة.
                rep["invalid_box_nan"] += 1  # عدّها.
                continue  # نتجاوز المربع.
            if x1 < -2 or y1 < -2 or x2 > w + 2 or y2 > h + 2:  # المربع خارج الصورة.
                rep["box_out_of_bounds_clipped"] += 1  # عدّه (سيُقص).
            x1, x2 = sorted((np.clip(x1, 0, w), np.clip(x2, 0, w)))  # قص المربع داخل حدود الصورة أفقياً.
            y1, y2 = sorted((np.clip(y1, 0, h), np.clip(y2, 0, h)))  # وعمودياً.
            if (x2 - x1) < 1 or (y2 - y1) < 1:  # مربع أصغر من بكسل.
                rep["degenerate_box_removed"] += 1  # عدّه.
                issues["degenerate_box"].append(s["image"].name)  # مثال.
                continue  # نحذفه.
            boxes.append([x1, y1, x2, y2])  # مربع سليم.
            labels.append(CLS_ID[CLASS_MAP[lab]])  # رقم فئته.
        boxes = np.array(boxes, np.float32).reshape(-1, 4)  # مصفوفة المربعات.
        labels = np.array(labels, np.int64)  # مصفوفة الفئات.
        if len(boxes) > 1:  # أكثر من مربع: نبحث عن المكرر.
            iou = box_iou(boxes, boxes)  # التداخل بين كل مربعين.
            keep = np.ones(len(boxes), bool)  # المربعات الباقية.
            for i in range(len(boxes)):  # لكل مربع.
                if keep[i]:  # ما زال باقياً.
                    dup = (iou[i] > 0.95) & (labels == labels[i]) & (np.arange(len(boxes)) > i)  # نفس الجسم (تداخل أكثر من 95%).
                    rep["duplicate_box_removed"] += int(dup.sum())  # عدّ المكرر.
                    keep &= ~dup  # حذفه.
            boxes, labels = boxes[keep], labels[keep]  # الباقي.
        if len(boxes) == 0:  # صورة بدون أجسام.
            rep["background_images"] += 1  # عدّها.
        m = re.match(cfg["group_regex"], s["image"].stem)  # اسم الفيديو من اسم الصورة.
        clean.append(dict(image=s["image"], boxes=boxes, cls=labels, w=int(w), h=int(h), source=source,  # الصورة السليمة،
                          group=m.group(1) if m else None, split=None))  # ومجموعتها (الفيديو).
    exact_drop, seen_md5 = set(), {}  # الصور المتطابقة تماماً.
    for i, s in enumerate(clean):  # لكل صورة.
        md5 = hashlib.md5(Path(s["image"]).read_bytes()).hexdigest()  # بصمة محتوى الملف.
        if md5 in seen_md5:  # رأيناها من قبل.
            exact_drop.add(i)  # نحذفها.
            issues["exact_duplicate"].append(f"{s['image'].name} == {clean[seen_md5[md5]]['image'].name}")  # مثال.
        else:  # أول مرة.
            seen_md5[md5] = i  # نحفظها.
    rep["exact_duplicates_removed"] = len(exact_drop)  # عدد المحذوف.
    hashes = [phash64(s["image"]) for s in clean]  # بصمة الشكل لكل صورة.
    hv = np.array([h if h is not None else 0 for h in hashes], dtype=np.uint64)  # كمصفوفة.
    uf = UnionFind(len(clean))  # تجميع الصور شبه المتطابقة.
    for i, j in hamming_neighbors(hv, near_dup_thr):  # الأزواج المتشابهة.
        if i in exact_drop or j in exact_drop:  # محذوفة.
            continue  # نتجاوز.
        if same_objects(clean[i], clean[j]):  # نفس الأجسام في نفس الأماكن.
            uf.union(i, j)  # في مجموعة واحدة (لا تُحذف، لكن لا تُفصل بين التدريب والاختبار).
            rep["near_duplicate_pairs"] += 1  # عدّها.
    for i, s in enumerate(clean):  # لكل صورة.
        s["phash"] = int(hv[i])  # نحفظ بصمتها.
        s["group"] = f"{source}_cluster{uf.find(i)}" if s["group"] is None else f"{source}_{s['group']}"  # اسم مجموعتها.
    names = sorted({s["group"] for s in clean})  # أسماء الفيديوهات.
    gid = {g: k for k, g in enumerate(names)}  # رقم لكل فيديو.
    guf = UnionFind(len(names))  # تجميع الفيديوهات المصورة من المشهد نفسه.
    for i, j in hamming_neighbors(hv, near_dup_thr):  # الأزواج المتشابهة.
        a, b = clean[i], clean[j]  # الصورتان.
        if a["group"] != b["group"] and same_objects(a, b):  # من فيديوهين مختلفين لكنهما شبه نسخة.
            guf.union(gid[a["group"]], gid[b["group"]])  # الفيديوهان في مشهد واحد.
            rep["cross_video_near_duplicate_pairs"] += 1  # عدّها.
    for s in clean:  # لكل صورة.
        s["video"] = s["group"]  # نحفظ اسم الفيديو.
        s["group"] = f"{source}_scene{guf.find(gid[s['group']])}"  # المجموعة النهائية = المشهد.
    rep["videos"] = len(names)  # عدد الفيديوهات.
    rep["scene_groups"] = len({s["group"] for s in clean})  # عدد المشاهد.
    clean = [s for i, s in enumerate(clean) if i not in exact_drop]  # حذف المتطابق تماماً.
    rep["images_valid"] = len(clean)  # عدد الصور السليمة.
    rep["annotations_valid"] = int(sum(len(s["cls"]) for s in clean))  # عدد المربعات السليمة.
    report = dict(source=source, counts=dict(rep), raw_class_names=dict(raw_classes),  # التقرير: العدادات والفئات،
                  class_mapping=CLASS_MAP, issue_examples={k: v[:20] for k, v in issues.items()})  # وأمثلة المشاكل.
    return clean, report  # الصور السليمة والتقرير.


def group_split(samples, ratios=(0.7, 0.15, 0.15), seed=42):  # توزيع المشاهد كاملة على التدريب والتحقق والاختبار.
    splits = ["train", "val", "test"]  # الأقسام.
    groups = defaultdict(list)  # صور كل مشهد.
    for s in samples:  # لكل صورة.
        groups[s["group"]].append(s)  # نضيفها لمشهدها.
    nc = len(CLASSES)  # عدد الفئات.
    gvec = {g: np.bincount(np.concatenate([x["cls"] for x in ss] + [np.zeros(0, np.int64)]), minlength=nc)[:nc]  # عدد الأجسام لكل فئة،
            .astype(float) for g, ss in groups.items()}  # في كل مشهد.
    gimg = {g: len(ss) for g, ss in groups.items()}  # عدد الصور في كل مشهد.
    tot_c = sum(gvec.values()) + 1e-9  # مجموع الأجسام لكل فئة.
    tot_i = sum(gimg.values())  # مجموع الصور.
    r = np.array(ratios, float) / sum(ratios)  # النسب (70% و15% و15%).
    target_c = np.outer(r, tot_c)  # الأجسام المطلوبة في كل قسم.
    target_i = r * tot_i  # الصور المطلوبة في كل قسم.
    cur_c = np.zeros((3, nc))  # الأجسام الحالية في كل قسم.
    cur_i = np.zeros(3)  # الصور الحالية في كل قسم.
    rng = random.Random(seed)  # عشوائية ثابتة.
    order = list(groups)  # المشاهد.
    rng.shuffle(order)  # ترتيب عشوائي ثابت.
    order.sort(key=lambda g: -gimg[g])  # المشاهد الكبيرة أولاً.
    for g in order:  # لكل مشهد.
        best, best_score = 0, -1e18  # أفضل قسم.
        for k in range(3):  # لكل قسم.
            if r[k] == 0:  # قسم نسبته صفر.
                continue  # نتجاوزه.
            need_c = ((target_c[k] - cur_c[k]) / (target_c[k] + 1e-9) * (gvec[g] > 0)).sum()  # حاجة القسم لفئات هذا المشهد.
            need_i = (target_i[k] - cur_i[k]) / (target_i[k] + 1e-9)  # حاجة القسم للصور.
            score = need_c + 2.0 * need_i  # التقييم.
            if score > best_score:  # أكثر حاجة.
                best, best_score = k, score  # نحفظه.
        cur_c[best] += gvec[g]  # نضيف أجسام المشهد للقسم.
        cur_i[best] += gimg[g]  # ونضيف صوره.
        for s in groups[g]:  # كل صور المشهد.
            s["split"] = splits[best]  # في القسم نفسه.


def leakage_report(samples, thr=4):  # كم صورة تحقق أو اختبار هي شبه نسخة من صورة تدريب؟ (المطلوب صفر).
    train = [s for s in samples if s["split"] == "train"]  # صور التدريب.
    tr = np.array([s["phash"] for s in train], dtype=np.uint64)  # بصماتها.
    res = {}  # النتيجة.
    for sp in ("val", "test"):  # التحقق والاختبار.
        ev = [s for s in samples if s["split"] == sp]  # صور القسم.
        if len(tr) == 0 or not ev:  # قسم فارغ.
            res[sp] = {"images": len(ev), "near_duplicates_of_train": 0}  # صفر.
            continue  # ننتقل.
        hv = np.array([s["phash"] for s in ev], dtype=np.uint64)  # بصماتها.
        cnt = 0  # عدد الصور المسرّبة.
        for s0 in range(0, len(hv), 256):  # 256 صورة في كل مرة.
            x = (hv[s0:s0 + 256, None] ^ tr[None, :]).view(np.uint8).reshape(len(hv[s0:s0 + 256]), len(tr), 8)  # البتات المختلفة.
            dist = _POP8[x].sum(axis=2)  # مسافة هامنج.
            for a, row in enumerate(dist):  # لكل صورة.
                cand = np.nonzero(row <= thr)[0]  # صور التدريب القريبة.
                if any(same_objects(ev[s0 + a], train[j]) for j in cand[:200]):  # إحداها شبه نسخة.
                    cnt += 1  # صورة مسرّبة.
        res[sp] = {"images": len(ev), "near_duplicates_of_train": cnt, "leakage_rate": round(cnt / max(1, len(ev)), 4)}  # النتيجة.
    groups = defaultdict(set)  # الأقسام التي ظهر فيها كل مشهد.
    for s in samples:  # لكل صورة.
        groups[s["group"]].add(s["split"])  # نضيف قسمها.
    res["groups_in_multiple_splits"] = sum(1 for v in groups.values() if len(v) > 1)  # مشاهد في أكثر من قسم (المطلوب صفر).
    return res  # التقرير.


def prepare_dataset(sources, name, copy=False, inspect_only=False, seed=42):  # تجهيز البيانات: قراءة ← فحص ← تقسيم ← فحص التسريب ← كتابة.
    out = DATA_PROC / name  # مجلد البيانات الجاهزة.
    all_samples, reports = [], []  # كل الصور والتقارير.
    for src in sources:  # لكل مصدر.
        cfg = SOURCES[src]  # إعداداته.
        root = ROOT / cfg["root"]  # مكانه.
        if not root.exists():  # غير موجود.
            raise SystemExit(f"Raw data for '{src}' not found at {root}. See docs/dataset_sources.md.")  # رسالة.
        raw = read_frames_csv(root)  # القراءة.
        log(f"[{src}] {len(raw)} images found — validating …")  # طباعة.
        clean, rep = inspect_and_clean(raw, cfg, src)  # الفحص والتنظيف.
        group_split(clean, cfg["split_ratios"], seed)  # التقسيم حسب المشهد.
        reports.append(rep)  # التقرير.
        all_samples += clean  # الصور.
        log(f"[{src}] valid={rep['counts'].get('images_valid', 0)} corrupted={rep['counts'].get('corrupted_images', 0)} "  # طباعة،
            f"exact_dup={rep['counts'].get('exact_duplicates_removed', 0)}")  # النتيجة.
    leak = leakage_report(all_samples)  # فحص التسريب بعد التقسيم.
    out.mkdir(parents=True, exist_ok=True)  # إنشاء المجلد.
    save_json({"sources": sources, "inspection": reports, "leakage_check": leak}, out / "inspection_report.json")  # تقرير الفحص.
    if inspect_only:  # فحص فقط.
        log(f"Inspection only → {out / 'inspection_report.json'}")  # طباعة.
        return out  # نتوقف.
    for sp in ("train", "val", "test"):  # لكل قسم.
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)  # مجلد الصور.
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)  # مجلد الملصقات.
    manifest, hash_lines = [], []  # قائمة الصور، وأسطر البصمة.
    for s in all_samples:  # لكل صورة.
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{s['source']}__{s['image'].stem}")  # اسم آمن للملف.
        dst = out / "images" / s["split"] / (safe + s["image"].suffix.lower())  # مكانها في القسم.
        if not dst.exists():  # لم تُنسخ بعد.
            if copy:  # طُلب النسخ.
                shutil.copy2(s["image"], dst)  # نسخ.
            else:  # افتراضياً.
                try:  # نحاول.
                    os.symlink(s["image"].resolve(), dst)  # رابط للصورة بدل نسخها لتوفير المساحة.
                except OSError:  # الروابط غير مدعومة.
                    shutil.copy2(s["image"], dst)  # نسخ.
        w, h = s["w"], s["h"]  # أبعاد الصورة.
        lines = [f"{c} {((b[0] + b[2]) / 2) / w:.6f} {((b[1] + b[3]) / 2) / h:.6f} "  # صيغة YOLO: الفئة ثم المركز،
                 f"{(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}" for b, c in zip(s["boxes"], s["cls"])]  # والعرض والارتفاع كنسب.
        (out / "labels" / s["split"] / (safe + ".txt")).write_text("\n".join(lines))  # ملف الملصقات.
        manifest.append(dict(file=dst.name, split=s["split"], source=s["source"], group=s["group"], w=w, h=h,  # بيانات الصورة،
                             n_boxes=len(s["cls"]), classes=s["cls"].tolist(),  # وأجسامها،
                             sizes=np.sqrt((s["boxes"][:, 2] - s["boxes"][:, 0]) *  # وأحجامها
                                           (s["boxes"][:, 3] - s["boxes"][:, 1])).round(2).tolist()))  # بالبكسل.
        hash_lines.append(f"{s['split']}/{dst.name}:" + ";".join(lines))  # سطر للبصمة.
    version = sha1_lines(sorted(hash_lines))  # بصمة نسخة البيانات.
    yaml_txt = (f"# generated by lab/uav_lab.py prepare — dataset version {version}\n"  # ملف data.yaml الذي تقرؤه YOLO:
                f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"  # المسارات،
                "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))  # وأسماء الفئات.
    (out / "data.yaml").write_text(yaml_txt)  # كتابته.
    save_json({"name": name, "version": version, "sources": sources, "created": time.strftime("%Y-%m-%d %H:%M"),  # قائمة البيانات،
               "images": manifest}, out / "manifest.json")  # في manifest.json.
    log(f"Dataset '{name}' ready (version {version}) → {out}")  # طباعة.
    analyze_dataset(name)  # الإحصائيات.
    return out  # المجلد.


def analyze_dataset(name):  # إحصائيات البيانات (عدد الصور والأجسام لكل فئة ولكل حجم) في dataset_stats.json.
    out = DATA_PROC / name  # مجلد البيانات.
    man = load_json(out / "manifest.json")  # قائمة الصور.
    rows = man["images"]  # الصور.
    adir = out / "analysis"  # مجلد التحليل.
    adir.mkdir(exist_ok=True)  # إنشاؤه.
    splits = ["train", "val", "test"]  # الأقسام.
    img_cnt = Counter(r["split"] for r in rows)  # عدد الصور في كل قسم.
    ann = {sp: Counter() for sp in splits}  # عدد الأجسام لكل فئة في كل قسم.
    sizes = {sp: [] for sp in splits}  # أحجام الأجسام في كل قسم.
    for r in rows:  # لكل صورة.
        for c, sz in zip(r["classes"], r["sizes"]):  # لكل جسم.
            ann[r["split"]][c] += 1  # عدّه.
            sizes[r["split"]].append(sz)  # حجمه.
    total_cls = sum((ann[sp] for sp in splits), Counter())  # المجموع لكل فئة.
    counts = [total_cls.get(i, 0) for i in range(len(CLASSES))]  # كقائمة.
    present = [c for c in counts if c > 0]  # الفئات الموجودة.
    all_sizes = np.array(sum(sizes.values(), []))  # كل الأحجام.
    stats = dict(images=dict(img_cnt), total_images=len(rows),  # عدد الصور،
                 annotations={sp: {CLASSES[k]: v for k, v in ann[sp].items()} for sp in splits},  # الأجسام لكل قسم،
                 total_annotations=int(sum(counts)), class_totals=dict(zip(CLASSES, counts)),  # المجموع لكل فئة،
                 imbalance_ratio_max_min=round(max(present) / min(present), 2) if present else None,  # أكثر فئة ÷ أقل فئة،
                 background_images=sum(1 for r in rows if r["n_boxes"] == 0),  # الصور بدون أجسام،
                 size_buckets={b: int(((all_sizes >= lo) & (all_sizes < hi)).sum()) for b, (lo, hi) in SIZE_BUCKETS.items()},  # الأحجام،
                 version=man["version"])  # ونسخة البيانات.
    save_json(stats, adir / "dataset_stats.json")  # الحفظ.
    log(f"Dataset statistics → {adir / 'dataset_stats.json'}")  # طباعة.
    return stats  # الإحصائيات.


def load_split(name, split):  # تقرأ صور قسم معيّن (تحقق أو اختبار) وملصقاته الصحيحة.
    d = DATA_PROC / name  # مجلد البيانات.
    man = load_json(d / "manifest.json")  # قائمة الصور.
    if man is None:  # البيانات غير مجهزة.
        raise SystemExit(f"Dataset '{name}' not prepared. Run: python lab/uav_lab.py prepare --sources ... --name {name}")  # رسالة.
    rows = [r for r in man["images"] if r["split"] == split]  # صور هذا القسم.
    gts = {}  # الملصقات.
    for r in rows:  # لكل صورة.
        lbl = d / "labels" / split / (Path(r["file"]).stem + ".txt")  # ملف ملصقاتها.
        b, c = [], []  # المربعات والفئات.
        for line in lbl.read_text().strip().splitlines() if lbl.exists() else []:  # لكل سطر.
            k, cx, cy, bw, bh = line.split()  # الفئة والمركز والحجم (نسب).
            cx, cy, bw, bh = float(cx) * r["w"], float(cy) * r["h"], float(bw) * r["w"], float(bh) * r["h"]  # إلى بكسلات.
            b.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])  # المربع كزوايا.
            c.append(int(k))  # رقم الفئة.
        gts[r["file"]] = (np.array(b, np.float32).reshape(-1, 4), np.array(c, int))  # ملصقات الصورة.
    return rows, gts  # الصور والملصقات.


def benchmark_speed(det, image_paths, n=100, warmup=10):  # قياس السرعة على 100 صورة بعد 10 صور للتسخين.
    import cv2  # مكتبة OpenCV.
    imgs = [cv2.imread(str(p)) for p in image_paths[:max(n, 1)]]  # قراءة الصور.
    imgs = [i for i in imgs if i is not None]  # الصور المقروءة.
    if not imgs:  # لا صور.
        return {}  # لا قياس.
    for i in range(warmup):  # التسخين.
        det.predict(imgs[i % len(imgs)])  # كشف بدون قياس.
    sync_device(det.device)  # انتظار كرت الشاشة.
    lat = []  # الأزمنة.
    for img in imgs:  # لكل صورة.
        t0 = time.perf_counter()  # البداية.
        det.predict(img)  # الكشف.
        sync_device(det.device)  # الانتظار.
        lat.append((time.perf_counter() - t0) * 1000)  # الزمن بالملي ثانية.
    return dict(fps=float(1000 / np.mean(lat)), latency_ms=float(np.mean(lat)), frames=len(lat), device=str(det.device))  # النتيجة.


def resolve_weights(w):  # تحويل اسم التجربة أو اسم الملف إلى مسار ملف النموذج.
    ckpt = EXP_DIR / "checkpoints" / f"{w}_best.pt"  # أفضل نموذج لتجربة بهذا الاسم.
    if w in EXPERIMENTS or ckpt.exists():  # اسم تجربة.
        if not ckpt.exists():  # لم تُدرّب بعد.
            raise SystemExit(f"Experiment {w} has no checkpoint yet. Train it first: python lab/uav_lab.py train --exp {w}")  # رسالة.
        return str(ckpt)  # مسار النموذج.
    for candidate in (Path(w), WEIGHTS_DIR / w, WEIGHTS_DIR / "academic" / w):  # أماكن البحث عن الملف.
        if candidate.exists():  # وُجد.
            return str(candidate)  # مساره.
    return w  # اسم نموذج رسمي (مثل yolo11n.pt) تنزّله مكتبة Ultralytics.


def evaluate_model(weights, data, split="test", imgsz=640, device="auto", exp_id=None, bench_frames=100, tag=""):  # تقييم نموذج على قسم.
    import cv2  # مكتبة OpenCV.
    rows, gts = load_split(data, split)  # الصور والملصقات.
    if not rows:  # قسم فارغ.
        raise SystemExit(f"Split '{split}' of dataset '{data}' is empty.")  # رسالة.
    dev = select_device(device)  # الجهاز.
    path = resolve_weights(weights)  # ملف النموذج.
    det = Detector(path, imgsz=imgsz, device=dev, conf=0.001)  # الكاشف نفسه في النظام، بحد ثقة منخفض لأن mAP يحتاج كل الكشوف.
    img_dir = DATA_PROC / data / "images" / split  # مجلد الصور.
    log(f"Evaluating {Path(path).stem}@{imgsz} on {data}/{split} ({len(rows)} images) ...")  # طباعة.
    t0 = time.time()  # البداية.
    preds = {}  # الكشوف.
    for r in rows:  # لكل صورة.
        b, sc, c = det.predict(cv2.imread(str(img_dir / r["file"])))  # الكشف.
        preds[r["file"]] = (b, c, sc)  # نحفظه.
    overall = evaluate_detections(gts, preds)  # التقييم العام بطريقة COCO.
    by_size = {b: evaluate_detections(gts, preds, area_range=rng) for b, rng in SIZE_BUCKETS.items()}  # حسب حجم الجسم.
    det.conf = 0.25  # قياس السرعة بحد الثقة المستخدم في التشغيل.
    speed = benchmark_speed(det, [img_dir / r["file"] for r in rows], n=bench_frames)  # السرعة.
    eval_id = (exp_id or Path(path).stem) + f"__{data}__{split}__{imgsz}" + tag  # اسم ملف النتيجة.
    res = dict(eval_id=eval_id, experiment_id=exp_id, weights=path, data=data, split=split, imgsz=imgsz,  # بيانات التقييم،
               data_version=load_json(DATA_PROC / data / "manifest.json")["version"], supported_classes=det.supported_classes,  # ونسخة البيانات،
               overall=overall, by_size=by_size, speed=speed, eval_seconds=round(time.time() - t0, 1),  # والنتائج والزمن،
               hardware=hardware_info(dev), date=time.strftime("%Y-%m-%d %H:%M"))  # والجهاز والتاريخ.
    save_json(res, EXP_DIR / "evals" / f"{eval_id}.json")  # الحفظ في lab/experiments/evals.
    log(f"  mAP50={overall['map50']:.3f} mAP50-95={overall['map50_95']:.3f} P={overall['precision']:.3f} "  # طباعة النتيجة،
        f"R={overall['recall']:.3f} F1={overall['f1']:.3f} | {speed.get('fps', 0):.1f} FPS")  # والسرعة.
    return res  # النتيجة.


VALIDATION_FILE = ROOT / "docs" / "validation_profiles.json"  # ملف نتائج التحقق الذي يقرؤه مدير النماذج.
PROTOCOL = ("Scene-grouped validation split (no scene shared with training); COCO 101-point AP at IoU 0.5 and "  # وصف طريقة القياس،
            "0.5:0.95; detections down to confidence 0.001; same detector settings as the runtime; "  # يُكتب في الملف
            "scores apply only to the exact weights file (SHA-256) and input size.")  # مع النتائج.


def build_validation_profiles(weights, data, sizes, modality, install=None, device="auto", exp_id=None):  # نتائج التحقق لكل حجم صورة.
    path = Path(resolve_weights(weights))  # ملف النموذج.
    if install:  # نسخ النموذج إلى weights/academic حتى يستخدمه النظام.
        target = WEIGHTS_DIR / "academic" / install  # المكان الجديد.
        target.parent.mkdir(parents=True, exist_ok=True)  # إنشاء المجلد.
        shutil.copy2(path, target)  # النسخ.
        path = target  # نستخدم النسخة.
    digest = file_sha256(path)  # بصمة الملف: النتائج تخص هذا الملف بالضبط.
    store = load_json(VALIDATION_FILE, {}) or {}  # الملف الحالي.
    store["protocol"] = PROTOCOL  # طريقة القياس.
    store.setdefault("map50_by_weights_sha256", {})  # جدول mAP50 لكل بصمة.
    store.setdefault("details_by_weights_sha256", {})  # التفاصيل لكل بصمة.
    details = {"name": exp_id or path.stem, "file": path.name, "modality": modality, "data": data, "sizes": {}}  # تفاصيل النموذج.
    for size in sizes:  # لكل حجم صورة.
        r = evaluate_model(str(path), data, "val", imgsz=size, device=device, exp_id=exp_id, tag="_profile")  # التقييم على التحقق.
        o = r["overall"]  # النتيجة العامة.
        small = [r["by_size"][b]["map50"] for b in ("tiny", "small") if np.isfinite(r["by_size"][b]["map50"])]  # دقة الأجسام الصغيرة.
        details["sizes"][str(size)] = {"map50": round(o["map50"], 4), "map50_95": round(o["map50_95"], 4),  # الدقة،
                                       "map_small": round(float(np.mean(small)), 4) if small else None,  # ودقة الأجسام الصغيرة،
                                       "latency_ms": round(r["speed"].get("latency_ms", 0), 1), "device": r["speed"].get("device")}  # والزمن.
        store["map50_by_weights_sha256"].setdefault(digest, {})[str(size)] = round(o["map50"], 4)  # في الجدول.
    details["classes"] = r["supported_classes"]  # الفئات التي يعرفها.
    store["details_by_weights_sha256"][digest] = details  # نحفظ التفاصيل.
    save_json(store, VALIDATION_FILE)  # كتابة الملف.
    log(f"Validation profiles for {path.name} ({modality}) written to {VALIDATION_FILE}")  # طباعة.
    return details  # التفاصيل.


REGISTRY = EXP_DIR / "registry.json"  # سجل التجارب.


def registry_update(exp_id, **fields):  # تحديث سجل التجارب: تاريخ التدريب وبياناته ونموذجه وزمنه والجهاز ونتيجته.
    reg = load_json(REGISTRY, {})  # السجل الحالي.
    reg.setdefault(exp_id, {"experiment_id": exp_id}).update(fields)  # تحديث التجربة.
    save_json(reg, REGISTRY)  # الحفظ.


def train_experiment(exp_id, device="auto", evaluate_after=True):  # تدريب تجربة من EXPERIMENTS بنقل التعلم.
    from ultralytics import YOLO  # مكتبة YOLO.
    if exp_id not in EXPERIMENTS:  # اسم غير معروف.
        raise SystemExit(f"Unknown experiment {exp_id}. See: python lab/uav_lab.py experiments")  # رسالة.
    cfg = EXPERIMENTS[exp_id]  # إعدادات التجربة.
    data_yaml = DATA_PROC / cfg["data"] / "data.yaml"  # ملف البيانات الذي جهزناه بأمر prepare.
    if not data_yaml.exists():  # غير موجود.
        raise SystemExit(f"Dataset '{cfg['data']}' not prepared yet (missing {data_yaml}).")  # رسالة.
    dev = select_device(device)  # الجهاز.
    seed_everything(cfg["seed"])  # تثبيت العشوائية.
    hw = hardware_info(dev)  # معلومات الجهاز.
    version = load_json(DATA_PROC / cfg["data"] / "manifest.json")["version"]  # نسخة البيانات.
    registry_update(exp_id, status="running", date=time.strftime("%Y-%m-%d %H:%M"), dataset=cfg["data"],  # تسجيل البداية،
                    dataset_version=version, model=cfg["model"], imgsz=cfg["imgsz"], epochs_planned=cfg["epochs"],  # والإعدادات،
                    batch=cfg["batch"], optimizer=cfg["optimizer"], lr0=cfg["lr0"], accelerator=hw["accelerator"],  # والجهاز،
                    hardware=hw, config=cfg)  # وكل التفاصيل.
    model = YOLO(resolve_weights(cfg["model"]))  # نبدأ من أوزان مدرّبة مسبقاً (COCO أو نموذج سابق).
    log(f"Training {exp_id}: {cfg['model']} on {cfg['data']} (v{version}) | device={dev} ({hw['accelerator']})")  # طباعة.
    model.train(data=str(data_yaml), epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"],  # التدريب: البيانات والدورات والحجم،
                optimizer=cfg["optimizer"], lr0=cfg["lr0"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"],  # والمحسّن ومعدل التعلم،
                warmup_epochs=cfg["warmup_epochs"], patience=cfg["patience"] or 100, seed=cfg["seed"], deterministic=True,  # والتسخين والعشوائية،
                cos_lr=cfg["cos_lr"], close_mosaic=cfg["close_mosaic"], device=dev, workers=cfg.get("workers", 4),  # والجهاز،
                freeze=cfg.get("freeze"), project=str(EXP_DIR / "runs"), name=exp_id, exist_ok=True, plots=True,  # وتجميد الطبقات ومكان الحفظ،
                verbose=False, amp=dev != "cpu")  # بدون طباعة كثيرة.
    save_dir = Path(model.trainer.save_dir)  # مجلد نتائج التدريب.
    hist = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(save_dir / "results.csv"))]  # سجل كل دورة.
    train_hours = float(hist[-1]["time"]) / 3600  # زمن التدريب بالساعات من سجل المكتبة نفسها.
    best = save_dir / "weights" / "best.pt"  # أفضل نموذج حسب التحقق.
    ckpt = EXP_DIR / "checkpoints" / f"{exp_id}_best.pt"  # مكان حفظه.
    ckpt.parent.mkdir(parents=True, exist_ok=True)  # إنشاء المجلد.
    shutil.copy2(best if best.exists() else save_dir / "weights" / "last.pt", ckpt)  # الحفظ.
    best_row = max(hist, key=lambda r: float(r.get("metrics/mAP50-95(B)", 0) or 0))  # الدورة صاحبة أعلى mAP50-95 على التحقق.
    val = dict(val_map50=float(best_row["metrics/mAP50(B)"]), val_map50_95=float(best_row["metrics/mAP50-95(B)"]),  # نتيجة التحقق،
               best_epoch=int(float(best_row["epoch"])))  # ورقم الدورة.
    registry_update(exp_id, status="trained", epochs_run=len(hist), train_hours=round(train_hours, 3),  # تسجيل النهاية والزمن،
                    checkpoint=str(ckpt.relative_to(ROOT)), run_dir=str(save_dir.relative_to(ROOT)), **val)  # ومكان النموذج والنتيجة.
    log(f"Done in {train_hours:.2f} h → {ckpt}  (val mAP50-95={val['val_map50_95']:.3f})")  # طباعة.
    if evaluate_after:  # التقييم بعد التدريب.
        for sp in ("val", "test"):  # على التحقق والاختبار.
            r = evaluate_model(exp_id, cfg["data"], sp, imgsz=cfg["imgsz"], device=device, exp_id=exp_id)  # التقييم.
            registry_update(exp_id, **{f"{sp}_eval": r["eval_id"]})  # اسم ملف النتيجة في السجل.
        registry_update(exp_id, status="done")  # انتهت التجربة.
    return load_json(REGISTRY)[exp_id]  # سجل التجربة.


def cmd_experiments():  # تطبع قائمة تجارب التدريب وحالة كل تجربة وزمن تدريبها.
    reg = load_json(REGISTRY, {})  # السجل.
    print(f"{'ID':28s} {'data':20s} {'imgsz':5s} {'ep':4s} {'status':10s} {'train h':8s}")  # العناوين.
    for k, v in EXPERIMENTS.items():  # لكل تجربة.
        e = reg.get(k, {})  # سجلها.
        print(f"{k:28s} {v['data']:20s} {v['imgsz']:<5d} {v['epochs']:<4d} {e.get('status', 'not run'):10s} {str(e.get('train_hours', '-')):8s}")  # سطرها.


def main():  # قراءة الأمر المكتوب وتشغيل الدالة المناسبة.
    ap = argparse.ArgumentParser(description="UAV Project offline lab")  # قارئ الأوامر.
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | 0 (CUDA GPU index)")  # الجهاز.
    sub = ap.add_subparsers(dest="cmd", required=True)  # الأوامر الفرعية.
    s = sub.add_parser("convert-halmstad", help="Halmstad videos + *_LABELS.mat -> frames + labels.csv")  # أمر التحويل:
    s.add_argument("--src", required=True)  # مجلد فيديوهات Halmstad.
    s.add_argument("--out", required=True)  # مجلد الناتج.
    s.add_argument("--modality", choices=["V", "IR"], default="V")  # عادي أو حراري.
    s.add_argument("--stride", type=int, default=30)  # إطار من كل 30.
    s.add_argument("--max-per-class", type=int)  # حد اختياري للفيديوهات لكل فئة.
    s = sub.add_parser("prepare", help="inspect, clean, split by scene and build a YOLO dataset")  # أمر التجهيز:
    s.add_argument("--sources", nargs="+", required=True, choices=list(SOURCES))  # المصادر.
    s.add_argument("--name", required=True)  # اسم البيانات الناتجة.
    s.add_argument("--copy", action="store_true")  # نسخ الصور بدل الروابط.
    s.add_argument("--inspect-only", action="store_true")  # فحص فقط.
    s.add_argument("--seed", type=int, default=42)  # العشوائية.
    s = sub.add_parser("analyze", help="dataset statistics")  # أمر الإحصائيات:
    s.add_argument("--name", required=True)  # اسم البيانات.
    sub.add_parser("experiments", help="training experiments and their status")  # أمر قائمة التجارب.
    s = sub.add_parser("train", help="train one or more experiments")  # أمر التدريب:
    s.add_argument("--exp", required=True, nargs="+")  # أسماء التجارب.
    s.add_argument("--no-eval", action="store_true")  # بدون تقييم بعد التدريب.
    s = sub.add_parser("evaluate", help="metrics and speed of a model on a dataset split")  # أمر التقييم:
    s.add_argument("--exp")  # اسم التجربة،
    s.add_argument("--weights")  # أو ملف النموذج.
    s.add_argument("--data", required=True)  # البيانات.
    s.add_argument("--split", default="test")  # القسم.
    s.add_argument("--imgsz", type=int, default=640)  # حجم الصورة.
    s = sub.add_parser("profile", help="validation results per input size -> docs/validation_profiles.json")  # أمر نتائج التحقق:
    s.add_argument("--exp")  # اسم التجربة،
    s.add_argument("--weights")  # أو ملف النموذج.
    s.add_argument("--data", required=True)  # البيانات.
    s.add_argument("--sizes", type=int, nargs="+", required=True)  # أحجام الصورة.
    s.add_argument("--modality", choices=["visible", "infrared"], required=True)  # نوع الفيديو الذي يخصه النموذج.
    s.add_argument("--install", help="copy the weights to weights/academic/<name> first")  # اسم النسخة في weights/academic.
    a = ap.parse_args()  # قراءة الأمر.
    if a.cmd == "convert-halmstad":  # التحويل.
        convert_halmstad(Path(a.src), Path(a.out), a.modality, a.stride, a.max_per_class)  # تشغيله.
    elif a.cmd == "prepare":  # التجهيز.
        prepare_dataset(a.sources, a.name, a.copy, a.inspect_only, a.seed)  # تشغيله.
    elif a.cmd == "analyze":  # الإحصائيات.
        analyze_dataset(a.name)  # تشغيلها.
    elif a.cmd == "experiments":  # قائمة التجارب.
        cmd_experiments()  # طباعتها.
    elif a.cmd == "train":  # التدريب.
        for e in a.exp:  # لكل تجربة.
            train_experiment(e, a.device, not a.no_eval)  # تدريبها.
    elif a.cmd in ("evaluate", "profile"):  # التقييم أو نتائج التحقق.
        w = a.exp or a.weights  # النموذج.
        if not w:  # لم يُحدد.
            raise SystemExit("give --exp or --weights")  # رسالة.
        if a.cmd == "evaluate":  # التقييم.
            evaluate_model(w, a.data, a.split, a.imgsz, a.device, exp_id=a.exp)  # تشغيله.
        else:  # نتائج التحقق.
            build_validation_profiles(w, a.data, a.sizes, a.modality, a.install, a.device, exp_id=a.exp)  # تشغيلها.


if __name__ == "__main__":  # عند تشغيل الملف مباشرة.
    main()  # نبدأ.
