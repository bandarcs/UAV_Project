# ملف الكاشف: يحمّل نموذج YOLO ويشغّله على الإطار، ثم يحوّل أسماء فئات النموذج
# إلى فئاتنا الأربع (طائرة، هليكوبتر، درون، طير).
"""Detector wrapper: Ultralytics YOLO weights, mapped to the unified airborne classes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import CLASS_ID, POLICY, TARGET_ALIASES


# تختار الجهاز الذي يشتغل عليه النموذج: كرت الشاشة (CUDA) أولاً، ثم كرت ماك (MPS)، وإلا المعالج (CPU).
def select_device(preference: str = "auto"):
    """CUDA GPU first, then Apple-Silicon GPU (MPS, for Mac), then the CPU."""
    import torch

    if preference and preference != "auto":  # إذا حدد المستخدم الجهاز بنفسه نستخدم اختياره.
        return preference
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# تنتظر حتى ينهي كرت الشاشة عمله، حتى يكون الوقت المقاس للكشف صحيحاً.
def sync_device(device):
    """GPU calls return before the work ends; wait so the measured time covers the real work."""
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device != "cpu":
        torch.cuda.synchronize()


# تربط رقم كل فئة في النموذج بإحدى فئاتنا الأربع. مثال: فئة aeroplane في نموذج آخر تصبح airplane.
# الفئات الأخرى (مثل سيارة أو شخص) تُهمل.
def class_mapping(names):
    """Model class index → canonical class name, only for the airborne classes we track."""
    pairs = names.items() if isinstance(names, dict) else enumerate(names)
    mapping = {}
    for index, name in pairs:
        normal = str(name).strip().lower().replace("-", "").replace("_", "")  # توحيد كتابة الاسم: حروف صغيرة وبدون شرطات.
        for canonical, aliases in TARGET_ALIASES.items():
            if normal in aliases:
                mapping[int(index)] = canonical
                break
    return mapping


# تحسين التباين في المشاهد المظلمة (CLAHE): يرفع وضوح الصورة دون أن يغيّر ألوانها.
def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Contrast-limited histogram equalisation on the lightness channel (used in low light)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# تحمّل ملف النموذج (.pt) باستخدام مكتبة Ultralytics.
def load_model(weights: str | Path):
    from ultralytics import YOLO

    return YOLO(str(weights))


# الكاشف: يأخذ إطاراً ويرجع المربعات (x1, y1, x2, y2) ودرجة الثقة ورقم الفئة لكل جسم.
class Detector:
    """predict(frame) → (boxes Nx4 xyxy, scores N, class ids N) in the unified label space."""

    def __init__(self, weights, imgsz=640, device="cpu", conf=None, tiles=False, tile_overlap=0.2, model=None):
        self.weights = str(weights)
        self.model = model if model is not None else load_model(weights)  # تحميل النموذج مرة واحدة فقط عند الإنشاء.
        self.mapping = class_mapping(self.model.names)  # معرفة أي فئات النموذج تقابل فئاتنا.
        if not self.mapping:
            raise ValueError(f"{Path(self.weights).name} has none of the airborne classes.")  # النموذج لا يعرف أي فئة من الفئات الأربع فلا فائدة منه.
        self.to_unified = {k: CLASS_ID[v] for k, v in self.mapping.items()}
        self.imgsz, self.device = int(imgsz), device
        self.conf = POLICY["confidence"] if conf is None else conf  # حد الثقة الافتراضي 25%.
        self.tiles, self.tile_overlap = tiles, tile_overlap

    @property
    def supported_classes(self):  # قائمة الفئات التي يعرفها هذا النموذج.
        return sorted(set(self.mapping.values()))

    # تشغيل النموذج فعلياً على صورة أو أكثر، وتحويل النتيجة إلى مصفوفات numpy بفئاتنا الموحدة.
    def _run(self, images):
        results = self.model.predict(images, imgsz=self.imgsz, conf=self.conf, iou=POLICY["nms_iou"],  # حجم الصورة وحد الثقة وإزالة التكرار كلها من إعدادات السياسة.
                                     classes=sorted(self.mapping), agnostic_nms=POLICY["class_agnostic_nms"],
                                     device=self.device, verbose=False)
        out = []
        for r in results:
            b = r.boxes
            cls = b.cls.int().cpu().numpy()
            out.append((b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                        np.array([self.to_unified[int(c)] for c in cls], int)))
        return out

    # الدالة التي يستدعيها النظام لكل إطار. إذا كان المشهد مظلماً يُحسَّن التباين أولاً.
    def predict(self, frame, clahe=False):
        if clahe:
            frame = apply_clahe(frame)
        if not self.tiles:
            return self._run([frame])[0]
        return self._predict_tiled(frame)

    # خيار اختياري للأجسام الصغيرة جداً: تقسيم الإطار إلى مربعات متداخلة وكشف كل مربع على حدة،
    # ثم جمع النتائج وحذف المكرر.
    def _predict_tiled(self, frame):
        """SAHI-style slicing for tiny targets: full frame + overlapping native-resolution tiles, merged by NMS."""
        import torch
        import torchvision

        h, w = frame.shape[:2]
        t = self.imgsz
        step = max(1, int(t * (1 - self.tile_overlap)))  # المسافة بين المربعات بحيث يتداخل كل مربعين بنسبة 20%.
        crops, offsets = [frame], [(0, 0)]
        if max(h, w) > t:
            for y in sorted(set(list(range(0, max(1, h - t), step)) + [max(0, h - t)])):
                for x in sorted(set(list(range(0, max(1, w - t), step)) + [max(0, w - t)])):
                    crops.append(frame[y:y + t, x:x + t])
                    offsets.append((x, y))
        boxes, scores, classes = [], [], []
        for (b, s, c), (ox, oy) in zip(self._run(crops), offsets):
            if len(b):
                boxes.append(b + np.array([ox, oy, ox, oy], np.float32))  # إرجاع إحداثيات المربع إلى مكانها في الإطار الكامل.
                scores.append(s)
                classes.append(c)
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        b, s, c = np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)
        keep = torchvision.ops.nms(torch.from_numpy(b), torch.from_numpy(s), POLICY["nms_iou"]).numpy()  # حذف المربعات المكررة الناتجة من المربعات المتداخلة.
        return b[keep], s[keep], c[keep]
