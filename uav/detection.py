"""Detector wrapper: any Ultralytics YOLO / RT-DETR weights, mapped to the unified airborne classes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import CLASS_ID, POLICY, TARGET_ALIASES


def select_device(preference: str = "auto"):
    """CUDA GPU first, then Apple-Silicon GPU (MPS, for Mac), then the CPU."""
    import torch

    if preference and preference != "auto":
        return preference
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device):
    """GPU calls return before the work ends; wait so the measured time covers the real work."""
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device != "cpu":
        torch.cuda.synchronize()


def class_mapping(names):
    """Model class index → canonical class name, only for the airborne classes we track."""
    pairs = names.items() if isinstance(names, dict) else enumerate(names)
    mapping = {}
    for index, name in pairs:
        normal = str(name).strip().lower().replace("-", "").replace("_", "")
        for canonical, aliases in TARGET_ALIASES.items():
            if normal in aliases:
                mapping[int(index)] = canonical
                break
    return mapping


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Contrast-limited histogram equalisation on the lightness channel (used in low light)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def load_model(weights: str | Path):
    from ultralytics import RTDETR, YOLO

    return (RTDETR if "rtdetr" in Path(weights).name.lower() else YOLO)(str(weights))


class Detector:
    """predict(frame) → (boxes Nx4 xyxy, scores N, class ids N) in the unified label space."""

    def __init__(self, weights, imgsz=640, device="cpu", conf=None, tiles=False, tile_overlap=0.2, model=None):
        self.weights = str(weights)
        self.model = model if model is not None else load_model(weights)
        self.mapping = class_mapping(self.model.names)
        if not self.mapping:
            raise ValueError(f"{Path(self.weights).name} has none of the airborne classes.")
        self.to_unified = {k: CLASS_ID[v] for k, v in self.mapping.items()}
        self.imgsz, self.device = int(imgsz), device
        self.conf = POLICY["confidence"] if conf is None else conf
        self.tiles, self.tile_overlap = tiles, tile_overlap

    @property
    def supported_classes(self):
        return sorted(set(self.mapping.values()))

    def _run(self, images):
        results = self.model.predict(images, imgsz=self.imgsz, conf=self.conf, iou=POLICY["nms_iou"],
                                     classes=sorted(self.mapping), agnostic_nms=POLICY["class_agnostic_nms"],
                                     device=self.device, verbose=False)
        out = []
        for r in results:
            b = r.boxes
            cls = b.cls.int().cpu().numpy()
            out.append((b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                        np.array([self.to_unified[int(c)] for c in cls], int)))
        return out

    def predict(self, frame, clahe=False):
        if clahe:
            frame = apply_clahe(frame)
        if not self.tiles:
            return self._run([frame])[0]
        return self._predict_tiled(frame)

    def _predict_tiled(self, frame):
        """SAHI-style slicing for tiny targets: full frame + overlapping native-resolution tiles, merged by NMS."""
        import torch
        import torchvision

        h, w = frame.shape[:2]
        t = self.imgsz
        step = max(1, int(t * (1 - self.tile_overlap)))
        crops, offsets = [frame], [(0, 0)]
        if max(h, w) > t:
            for y in sorted(set(list(range(0, max(1, h - t), step)) + [max(0, h - t)])):
                for x in sorted(set(list(range(0, max(1, w - t), step)) + [max(0, w - t)])):
                    crops.append(frame[y:y + t, x:x + t])
                    offsets.append((x, y))
        boxes, scores, classes = [], [], []
        for (b, s, c), (ox, oy) in zip(self._run(crops), offsets):
            if len(b):
                boxes.append(b + np.array([ox, oy, ox, oy], np.float32))
                scores.append(s)
                classes.append(c)
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
        b, s, c = np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)
        keep = torchvision.ops.nms(torch.from_numpy(b), torch.from_numpy(s), POLICY["nms_iou"]).numpy()
        return b[keep], s[keep], c[keep]
