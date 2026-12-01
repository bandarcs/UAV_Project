#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UAV Project - offline lab: data preparation, training, evaluation and validation profiles.

The runtime system (uav_project.py + uav/) only uses what this lab produces:
  weights/academic/*.pt           trained detectors
  docs/validation_profiles.json   labelled validation results, matched to each weights file by SHA-256

Commands (run from the project folder):
  python lab/uav_lab.py convert-halmstad --src <Video_V folder> --out data/raw/halmstad --modality V
  python lab/uav_lab.py prepare --sources halmstad_vis --name halmstad_v
  python lab/uav_lab.py analyze --name halmstad_v
  python lab/uav_lab.py experiments --list
  python lab/uav_lab.py train --exp H1_halmstadV_yolo11n_cpu
  python lab/uav_lab.py evaluate --exp H1_halmstadV_yolo11n_cpu --data halmstad_v --split test
  python lab/uav_lab.py profile --exp H1_halmstadV_yolo11n_cpu --data halmstad_v --sizes 416 512 640 \
        --modality visible --install halmstad_visible_yolo11n.pt

Every number written by this lab is measured. Online learning is NOT implemented: weights never change
while the system runs.
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("YOLO_VERBOSE", "False")


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uav.config import CLASSES, CLASS_ID as CLS_ID  # noqa: E402
from uav.datasets import parse_halmstad_mat  # noqa: E402
from uav.detection import Detector  # noqa: E402
from uav.evaluation import SIZE_BUCKETS, box_iou, evaluate_detections  # noqa: E402
from uav.automation import file_sha256  # noqa: E402

# =============================================================================
# 0. PROJECT CONFIGURATION
# =============================================================================
ROOT = Path(__file__).resolve().parents[1]  # project folder (lab/ sits inside it)
DATA_RAW = ROOT / "data" / "raw"          # datasets are not shipped; see docs/dataset_sources.md
DATA_PROC = ROOT / "data" / "processed"
EXP_DIR = ROOT / "lab" / "experiments"   # registry, runs, checkpoints, evaluations
REPORT_DIR = ROOT / "lab" / "reports"
WEIGHTS_DIR = ROOT / "weights"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# Object size buckets on sqrt(box area) in ORIGINAL image pixels.

# COCO-pretrained baseline: only these COCO classes exist in our label space.

# -----------------------------------------------------------------------------
# Raw dataset sources (see docs/01_dataset_survey.md for the research behind them)
#   format:          yolo | voc | coco | frames_csv | dvb_txt | antiuav_json
#   class_map:       original label (lower-case) -> unified label, None = drop
#   group_regex:     capture group on the file stem = video/sequence id; frames of one
#                    video never go to different splits (prevents data leakage)
#   official_splits: keep the authors' train/val/test folders
#   split_ratios:    train/val/test ratios used otherwise
# -----------------------------------------------------------------------------
SOURCES: dict[str, dict] = {
    "aod4": dict(root="data/raw/aod4", format="yolo",
                 yolo_names=["airplane", "bird", "drone", "helicopter"],  # CONFIRM after download
                 class_map={"airplane": "airplane", "helicopter": "helicopter", "drone": "drone", "bird": "bird"},
                 group_regex="", official_splits=False, split_ratios=(0.70, 0.15, 0.15)),
    "dut_antiuav": dict(root="data/raw/dut_antiuav", format="voc",
                        class_map={"uav": "drone", "drone": "drone"},
                        group_regex="", official_splits=True, split_ratios=(0.70, 0.15, 0.15)),
    "halmstad_vis": dict(root="data/raw/halmstad", format="frames_csv",
                         class_map={"airplane": "airplane", "helicopter": "helicopter", "drone": "drone", "bird": "bird"},
                         group_regex=r"^(.*)_f\d+$", official_splits=False, split_ratios=(0.70, 0.15, 0.15)),
    "halmstad_ir": dict(root="data/raw/halmstad_ir", format="frames_csv",
                        class_map={"airplane": "airplane", "helicopter": "helicopter", "drone": "drone", "bird": "bird"},
                        group_regex=r"^(.*)_f\d+$", official_splits=False, split_ratios=(0.70, 0.15, 0.15)),
    "detfly": dict(root="data/raw/detfly", format="voc",
                   class_map={"drone": "drone", "uav": "drone"},
                   group_regex="", official_splits=False, split_ratios=(0.0, 0.0, 1.0)),
    "antiuav_rgb": dict(root="data/raw/antiuav", format="antiuav_json", class_map={"drone": "drone"},
                        group_regex=r"^(.*)_f\d+$", official_splits=False, split_ratios=(0.0, 0.0, 1.0),
                        frame_stride=10),
    "drone_vs_bird": dict(root="data/raw/drone_vs_bird", format="dvb_txt", class_map={"drone": "drone"},
                          group_regex=r"^(.*)_f\d+$", official_splits=False, split_ratios=(0.0, 0.0, 1.0),
                          frame_stride=10),
}

# -----------------------------------------------------------------------------
# Planned experiments (brief §18-C/D/G). Training experiments are run with
# `train --exp <ID>`; evaluation-only experiments (E5–E7) re-use trained models.
# Hyper-parameters are explicit so every run is reproducible.
# -----------------------------------------------------------------------------
_BASE_YOLO = dict(arch="yolo", imgsz=640, epochs=60, batch=16, optimizer="SGD", lr0=0.01,
                  momentum=0.937, weight_decay=5e-4, warmup_epochs=3, patience=15, seed=42,
                  cos_lr=False, close_mosaic=10)
_BASE_DETR = dict(arch="rtdetr", imgsz=640, epochs=40, batch=8, optimizer="AdamW", lr0=1e-4,
                  momentum=0.9, weight_decay=1e-4, warmup_epochs=3, patience=15, seed=42,
                  cos_lr=False, close_mosaic=0)

EXPERIMENTS: dict[str, dict] = {
    # E1 — Dataset A (AOD4) + architecture comparison
    "E1_aod4_yolo11n":  {**_BASE_YOLO, "group": "E1", "data": "aod4", "model": "yolo11n.pt"},
    "E1_aod4_yolo11s":  {**_BASE_YOLO, "group": "E1", "data": "aod4", "model": "yolo11s.pt"},
    "E1_aod4_yolo26s":  {**_BASE_YOLO, "group": "E1", "data": "aod4", "model": "yolo26s.pt"},
    "E1_aod4_rtdetr-l": {**_BASE_DETR, "group": "E1", "data": "aod4", "model": "rtdetr-l.pt"},
    # Resolution study (training at a higher image size)
    "E1_aod4_yolo11s_960": {**_BASE_YOLO, "group": "E1", "data": "aod4", "model": "yolo11s.pt",
                            "imgsz": 960, "batch": 8, "optional": True},
    # E2 / E3 — Dataset B and C
    "E2_dut_yolo11s":      {**_BASE_YOLO, "group": "E2", "data": "dut", "model": "yolo11s.pt"},
    "E3_halmstad_yolo11s": {**_BASE_YOLO, "group": "E3", "data": "halmstad", "model": "yolo11s.pt"},
    # E4 — combined compatible datasets
    "E4_combined_yolo11s": {**_BASE_YOLO, "group": "E4", "data": "combined", "model": "yolo11s.pt"},
    "E4_combined_rtdetr-l": {**_BASE_DETR, "group": "E4", "data": "combined", "model": "rtdetr-l.pt",
                             "optional": True},
    # CPU runs on the real Halmstad data (done in this phase; short schedules because no GPU was available)
    # visible set: backbone frozen (first 10 layers) and image size 512 to fit a CPU-only time budget
    "H1_halmstadV_yolo11n_cpu":  {**_BASE_YOLO, "group": "H", "data": "halmstad_v", "model": "yolo11n.pt",
                                  "imgsz": 512, "epochs": 6, "batch": 16, "patience": 0, "workers": 2, "freeze": 10},
    "H2_halmstadIR_yolo11n_cpu": {**_BASE_YOLO, "group": "H", "data": "halmstad_ir", "model": "yolo11n.pt",
                                  "imgsz": 320, "epochs": 10, "batch": 16, "patience": 0, "workers": 2},
    # H1 continued with the whole network unfrozen (bird / drone confusion on small targets)
    "H3_halmstadV_yolo11n_ft":   {**_BASE_YOLO, "group": "H", "data": "halmstad_v",
                                  "model": "weights/academic/halmstad_visible_yolo11n.pt", "imgsz": 512,
                                  "epochs": 6, "batch": 16, "lr0": 0.003, "warmup_epochs": 0, "patience": 0,
                                  "workers": 2},
    # second dataset: Halmstad visible + DroneNet (close-up drone photos), continued from H3
    "H4_halmstadV_dronenet_ft":  {**_BASE_YOLO, "group": "H", "data": "halmstad_v_dronenet",
                                  "model": "weights/academic/halmstad_visible_yolo11n.pt", "imgsz": 512,
                                  "epochs": 3, "batch": 16, "lr0": 0.002, "warmup_epochs": 0, "patience": 0,
                                  "workers": 2},
}

EVAL_PLAN = {
    "E5": "Cross-dataset generalisation: every trained model on an unseen dataset (detfly / antiuav_rgb)",
    "E6": "Small & distant objects: AP per size bucket (tiny/small/medium/large) + inference resolution + tiling",
    "E7": "Lighting & background: AP per condition bucket (dark/normal/bright × clear-sky/cluttered)",
}

# =============================================================================
# 1. GENERAL UTILITIES
# =============================================================================


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=default)


def load_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def select_device(pref: str = "auto") -> str:
    """'auto' → CUDA GPU ('0') if present, else Apple-Silicon GPU ('mps'), else 'cpu'."""
    import torch
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_kind(device: str) -> str:
    d = str(device).lower()
    return "mps" if d == "mps" else "cpu" if d == "cpu" else "cuda"


def synchronize(device: str) -> None:
    import torch
    k = device_kind(device)
    if k == "cuda":
        torch.cuda.synchronize()
    elif k == "mps":
        torch.mps.synchronize()


class MemoryMeter:
    """Peak memory in MB. CUDA → allocator peak; MPS → max sampled Metal driver memory;
    CPU → process RSS (labelled separately because it is not GPU memory)."""

    def __init__(self, device: str):
        self.kind = device_kind(device)
        self.peak_mb = 0.0

    def reset(self):
        import torch
        self.peak_mb = 0.0
        if self.kind == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def sample(self):
        import torch
        if self.kind == "cuda":
            v = torch.cuda.max_memory_allocated() / 2**20
        elif self.kind == "mps":
            v = torch.mps.driver_allocated_memory() / 2**20
        else:
            import psutil
            v = psutil.Process().memory_info().rss / 2**20
        self.peak_mb = max(self.peak_mb, v)

    @property
    def label(self) -> str:
        return {"cuda": "GPU", "mps": "GPU (MPS)", "cpu": "CPU RSS"}[self.kind]


def hardware_info(device: str) -> dict:
    import torch
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "cpu": platform.processor() or platform.machine(),
            "cpu_cores": os.cpu_count(), "device": str(device)}
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    k = device_kind(device)
    if k == "cuda" and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["accelerator"] = torch.cuda.get_device_name(0)
        info["accelerator_mem_gb"] = round(p.total_memory / 2**30, 1)
    elif k == "mps":
        info["accelerator"] = "Apple Silicon GPU (MPS)"
    else:
        info["accelerator"] = "none (CPU only)"
    return info


def sha1_lines(lines) -> str:
    import hashlib
    h = hashlib.sha1()
    for s in lines:
        h.update(s.encode())
        h.update(b"\n")
    return h.hexdigest()[:12]



def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


# =============================================================================
# 2. DATASET READERS  →  common sample format
#    sample = {image, boxes (N,4 xyxy px), labels [str], group, split, w, h}
# =============================================================================


def _split_from_path(p: Path) -> str | None:
    parts = [x.lower() for x in p.parts]
    for name, canon in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
        if name in parts:
            return canon
    return None


def _index_images(root: Path) -> dict[str, Path]:
    return {p.stem: p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS}


def read_yolo(root: Path, cfg: dict) -> list[dict]:
    names = cfg["yolo_names"]
    out = []
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS):
        parts = list(img.parts)
        if "images" in parts:
            i = len(parts) - 1 - parts[::-1].index("images")
            parts[i] = "labels"
        lbl = Path(*parts).with_suffix(".txt")
        try:
            w, h = image_size(img)
        except Exception:
            w = h = 0
        boxes, labels = [], []
        if lbl.exists() and w > 0:
            for line in lbl.read_text().strip().splitlines():
                v = line.split()
                if len(v) < 5:
                    continue
                c, cx, cy, bw, bh = int(float(v[0])), *map(float, v[1:5])
                labels.append(names[c].lower() if 0 <= c < len(names) else f"unknown_{c}")
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        out.append(dict(image=img, boxes=np.array(boxes, dtype=np.float32).reshape(-1, 4), labels=labels,
                        split=_split_from_path(img), w=w, h=h))
    return out


def read_voc(root: Path, cfg: dict) -> list[dict]:
    images = _index_images(root)
    out, seen = [], set()
    for xml in sorted(root.rglob("*.xml")):
        try:
            t = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        fname = (t.findtext("filename") or xml.stem)
        img = images.get(Path(fname).stem) or images.get(xml.stem)
        if img is None:
            continue
        seen.add(img)
        boxes, labels = [], []
        for o in t.findall("object"):
            bb = o.find("bndbox")
            if bb is None:
                continue
            labels.append((o.findtext("name") or "").strip().lower())
            boxes.append([float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
        size = t.find("size")
        w = int(float(size.findtext("width"))) if size is not None and size.findtext("width") else 0
        h = int(float(size.findtext("height"))) if size is not None and size.findtext("height") else 0
        if w <= 0 or h <= 0:
            try:
                w, h = image_size(img)
            except Exception:
                w = h = 0
        out.append(dict(image=img, boxes=np.array(boxes, dtype=np.float32).reshape(-1, 4), labels=labels,
                        split=_split_from_path(xml) or _split_from_path(img), w=w, h=h))
    for img in images.values():  # background images without XML
        if img not in seen:
            try:
                w, h = image_size(img)
            except Exception:
                w = h = 0
            out.append(dict(image=img, boxes=np.zeros((0, 4), np.float32), labels=[],
                            split=_split_from_path(img), w=w, h=h))
    return out


def read_coco(root: Path, cfg: dict) -> list[dict]:
    out = []
    for js in root.rglob("*.json"):
        d = load_json(js)
        if not isinstance(d, dict) or "images" not in d:
            continue
        cats = {c["id"]: c["name"].lower() for c in d.get("categories", [])}
        anns = defaultdict(list)
        for a in d.get("annotations", []):
            anns[a["image_id"]].append(a)
        for im in d["images"]:
            img = js.parent / im["file_name"]
            if not img.exists():
                cand = list(root.rglob(Path(im["file_name"]).name))
                if not cand:
                    continue
                img = cand[0]
            b = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                 for a in anns[im["id"]]]
            out.append(dict(image=img, boxes=np.array(b, np.float32).reshape(-1, 4),
                            labels=[cats.get(a["category_id"], "?") for a in anns[im["id"]]],
                            split=_split_from_path(js), w=im.get("width", 0), h=im.get("height", 0)))
    return out


def read_frames_csv(root: Path, cfg: dict) -> list[dict]:
    """root/frames/<video>/<video>_f000123.jpg + root/labels.csv (video,frame,label,x,y,w,h).
    labels.csv comes from tools/halmstad_export_labels.m; frames from `extract-frames`."""
    labels_csv = root / "labels.csv"
    ann = defaultdict(list)
    if labels_csv.exists():
        with open(labels_csv, newline="") as f:
            for r in csv.DictReader(f):
                ann[(r["video"], int(r["frame"]))].append(
                    (r["label"].lower(), float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])))
    out = []
    for img in sorted((root / "frames").rglob("*")):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        m = re.match(r"^(.*)_f(\d+)$", img.stem)
        if not m:
            continue
        video, frame = m.group(1), int(m.group(2))
        rows = ann.get((video, frame), [])
        w, h = image_size(img)
        out.append(dict(image=img, labels=[r[0] for r in rows],
                        boxes=np.array([[x, y, x + bw, y + bh] for _, x, y, bw, bh in rows], np.float32).reshape(-1, 4),
                        split=None, w=w, h=h))
    return out


def read_dvb_txt(root: Path, cfg: dict) -> list[dict]:
    """Drone-vs-Bird: <video>.txt lines 'frame n x y w h cls [x y w h cls]...' + frames/<video>/..."""
    out = []
    for txt in sorted(root.glob("*.txt")):
        video = txt.stem
        ann = {}
        for line in txt.read_text().splitlines():
            v = line.split()
            if len(v) < 2:
                continue
            fr, n = int(v[0]), int(v[1])
            objs = [v[2 + 5 * k: 7 + 5 * k] for k in range(n)]
            ann[fr] = [(o[4].lower(), *map(float, o[:4])) for o in objs if len(o) == 5]
        for img in sorted((root / "frames" / video).glob("*")):
            m = re.match(r"^(.*)_f(\d+)$", img.stem)
            if not m or img.suffix.lower() not in IMG_EXTS:
                continue
            rows = ann.get(int(m.group(2)), [])
            w, h = image_size(img)
            out.append(dict(image=img, labels=[r[0] for r in rows],
                            boxes=np.array([[x, y, x + bw, y + bh] for _, x, y, bw, bh in rows], np.float32).reshape(-1, 4),
                            split=None, w=w, h=h))
    return out


def read_antiuav_json(root: Path, cfg: dict) -> list[dict]:
    """Anti-UAV: <seq>/visible.mp4 + visible.json {exist:[..], gt_rect:[[x,y,w,h],..]}"""
    import cv2
    stride = int(cfg.get("frame_stride", 10))
    out = []
    for js in sorted(root.rglob("visible.json")):
        seq = js.parent.name
        d = load_json(js)
        vid = js.with_suffix(".mp4")
        fdir = root / "frames" / seq
        if not fdir.exists() and vid.exists():
            extract_frames(vid, fdir, stride, prefix=seq)
        for img in sorted(fdir.glob("*.jpg")):
            fr = int(re.match(r"^.*_f(\d+)$", img.stem).group(1))
            ok = fr < len(d["exist"]) and d["exist"][fr] and len(d["gt_rect"][fr]) == 4
            x, y, bw, bh = d["gt_rect"][fr] if ok else (0, 0, 0, 0)
            h, w = cv2.imread(str(img)).shape[:2]
            out.append(dict(image=img, labels=["drone"] if ok else [],
                            boxes=np.array([[x, y, x + bw, y + bh]] if ok else [], np.float32).reshape(-1, 4),
                            split=None, w=w, h=h))
    return out


READERS = dict(yolo=read_yolo, voc=read_voc, coco=read_coco, frames_csv=read_frames_csv,
               dvb_txt=read_dvb_txt, antiuav_json=read_antiuav_json)


def extract_frames(video: Path, out_dir: Path, stride: int = 5, prefix: str | None = None) -> int:
    """Save every `stride`-th frame as <prefix>_f000123.jpg (frame index = original index)."""
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    prefix = prefix or video.stem
    i = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            cv2.imwrite(str(out_dir / f"{prefix}_f{i:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
        i += 1
    cap.release()
    return n


# -----------------------------------------------------------------------------
# Halmstad label decoder. The labels are MATLAB groundTruth objects (MCOS) that SciPy
# cannot read directly. The object data is stored in the file's subsystem stream; we walk
# that stream and collect, for every video frame, one row = [marker, AIRPLANE, BIRD, DRONE,
# HELICOPTER] where each class cell is empty or a k x 4 array [x y w h] (1-based pixels).
# Verified on one file per class: the box always sits in the column of the video's class.
# -----------------------------------------------------------------------------
def convert_halmstad(src: Path, out_root: Path, modality: str = "V", stride: int = 30,
                     classes: list[str] | None = None, max_per_class: int | None = None) -> dict:
    """Halmstad repository folder (Data/Video_V or Data/Video_IR) -> frames/ + labels.csv for `prepare`."""
    import cv2
    vids = sorted(src.glob(f"{modality}_*.mp4"))
    if classes:
        vids = [v for v in vids if v.stem.split("_")[-2].lower() in classes]
    per_class = Counter()
    rows, stats = [], Counter()
    (out_root / "frames").mkdir(parents=True, exist_ok=True)
    for v in vids:
        cls_name = v.stem.split("_")[-2].lower()
        if max_per_class and per_class[cls_name] >= max_per_class:
            continue
        lab = v.with_name(v.stem + "_LABELS.mat")
        if not lab.exists():
            stats["missing_labels"] += 1
            continue
        frames = parse_halmstad_mat(lab)
        n = extract_frames(v, out_root / "frames" / v.stem, stride, prefix=v.stem)
        cap = cv2.VideoCapture(str(v))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if abs(len(frames) - total) > 2:
            stats["frame_count_mismatch"] += 1
        for f in range(0, min(total, len(frames)), stride):
            for c, b in frames[f]:
                rows.append(dict(video=v.stem, frame=f, label=c, x=b[0], y=b[1], w=b[2], h=b[3]))
                stats[f"boxes_{c}"] += 1
        per_class[cls_name] += 1
        stats["videos"] += 1
        stats["frames"] += n
    with open(out_root / "labels.csv", "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=["video", "frame", "label", "x", "y", "w", "h"])
        w.writeheader()
        w.writerows(rows)
    res = {"modality": modality, "stride": stride, "videos_per_class": dict(per_class), **stats}
    save_json(res, out_root / "conversion_report.json")
    log(f"Halmstad {modality}: {res}")
    return res


# =============================================================================
# 3. DATASET INSPECTION & VALIDATION
#    corrupted files · annotation validity · class mapping · duplicates
# =============================================================================


def phash64(path: Path) -> int | None:
    """64-bit perceptual hash (DCT) — robust to resizing/compression."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(img)[:8, :8]
    bits = (d > np.median(d[1:].ravel() if d.size > 1 else d)).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_neighbors(hashes: np.ndarray, thr: int, chunk: int = 512):
    """Yield (i, j) pairs with Hamming distance <= thr (i < j). Vectorised numpy popcount."""
    h8 = hashes.view(np.uint8).reshape(-1, 8)
    n = len(hashes)
    for s in range(0, n, chunk):
        a = hashes[s:s + chunk]
        x = (a[:, None] ^ hashes[None, :]).view(np.uint8).reshape(len(a), n, 8)
        dist = _POP8[x].sum(axis=2)
        ii, jj = np.nonzero(dist <= thr)
        for i, j in zip(ii + s, jj):
            if i < j:
                yield int(i), int(j)
    del h8


def same_objects(a, b) -> bool:
    """True if two samples contain the same classes at (almost) the same normalised positions."""
    if len(a["cls"]) != len(b["cls"]) or sorted(a["cls"].tolist()) != sorted(b["cls"].tolist()):
        return False
    if len(a["cls"]) == 0:
        return True
    na = a["boxes"] / np.array([a["w"], a["h"], a["w"], a["h"]], np.float32)
    nb = b["boxes"] / np.array([b["w"], b["h"], b["w"], b["h"]], np.float32)
    ca, cb = (na[:, :2] + na[:, 2:]) / 2, (nb[:, :2] + nb[:, 2:]) / 2
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2).min(axis=1)
    return bool((d < 0.03).all())


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def inspect_and_clean(samples: list[dict], cfg: dict, source: str, near_dup_thr: int = 4) -> tuple[list[dict], dict]:
    """Validate every sample; return cleaned samples (unified labels) and an inspection report."""
    import cv2
    from PIL import Image
    rep = Counter()
    issues = defaultdict(list)
    class_map = cfg["class_map"]
    raw_classes = Counter()
    clean = []
    for s in samples:
        rep["images_found"] += 1
        # -- corrupted / unreadable files
        try:
            with Image.open(s["image"]) as im:
                im.verify()
            if cv2.imread(str(s["image"])) is None:
                raise ValueError("cv2 cannot decode")
        except Exception as e:
            rep["corrupted_images"] += 1
            issues["corrupted"].append(f"{s['image'].name}: {e}")
            continue
        w, h = s["w"], s["h"]
        if not w or not h:
            w, h = image_size(s["image"])
        boxes, labels = [], []
        for b, lab in zip(s["boxes"], s["labels"]):
            raw_classes[lab] += 1
            rep["annotations_raw"] += 1
            if lab not in class_map:
                rep["unknown_class"] += 1
                issues["unknown_class"].append(f"{s['image'].name}: '{lab}'")
                continue
            if class_map[lab] is None:
                rep["dropped_by_mapping"] += 1
                continue
            x1, y1, x2, y2 = map(float, b)
            if not all(map(math.isfinite, (x1, y1, x2, y2))):
                rep["invalid_box_nan"] += 1
                continue
            if x1 < -2 or y1 < -2 or x2 > w + 2 or y2 > h + 2:
                rep["box_out_of_bounds_clipped"] += 1
            x1, x2 = sorted((np.clip(x1, 0, w), np.clip(x2, 0, w)))
            y1, y2 = sorted((np.clip(y1, 0, h), np.clip(y2, 0, h)))
            if (x2 - x1) < 1 or (y2 - y1) < 1:
                rep["degenerate_box_removed"] += 1
                issues["degenerate_box"].append(s["image"].name)
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(CLS_ID[class_map[lab]])
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        labels = np.array(labels, np.int64)
        # -- duplicated boxes (same class, IoU > 0.95)
        if len(boxes) > 1:
            iou = box_iou(boxes, boxes)
            keep = np.ones(len(boxes), bool)
            for i in range(len(boxes)):
                if keep[i]:
                    dup = (iou[i] > 0.95) & (labels == labels[i]) & (np.arange(len(boxes)) > i)
                    rep["duplicate_box_removed"] += int(dup.sum())
                    keep &= ~dup
            boxes, labels = boxes[keep], labels[keep]
        if len(boxes) == 0:
            rep["background_images"] += 1
        stem = s["image"].stem
        group = None
        if cfg.get("group_regex"):
            m = re.match(cfg["group_regex"], stem)
            group = m.group(1) if m else None
        clean.append(dict(image=s["image"], boxes=boxes, cls=labels, w=int(w), h=int(h), source=source,
                          group=group, split=s.get("split") if cfg.get("official_splits") else None))
    # -- exact duplicates: identical file bytes (MD5). Perceptual hashes are NOT used for deletion,
    #    because sky images with small targets share almost the same hash while being different frames.
    import hashlib
    exact_drop, seen_md5 = set(), {}
    for i, s in enumerate(clean):
        md5 = hashlib.md5(Path(s["image"]).read_bytes()).hexdigest()
        if md5 in seen_md5:
            exact_drop.add(i)
            issues["exact_duplicate"].append(f"{s['image'].name} == {clean[seen_md5[md5]]['image'].name}")
        else:
            seen_md5[md5] = i
    rep["exact_duplicates_removed"] = len(exact_drop)
    # -- near-duplicates (e.g. consecutive frames re-published as stills): similar perceptual hash AND
    #    the same objects at almost the same place/size. Near-duplicates are kept but forced into the
    #    same split group, so they cannot leak between train and test.
    hashes = [phash64(s["image"]) for s in clean]
    hv = np.array([h if h is not None else 0 for h in hashes], dtype=np.uint64)
    uf = UnionFind(len(clean))

    for i, j in hamming_neighbors(hv, near_dup_thr):
        if i in exact_drop or j in exact_drop:
            continue
        if same_objects(clean[i], clean[j]):
            uf.union(i, j)
            rep["near_duplicate_pairs"] += 1
    for i, s in enumerate(clean):
        s["phash"] = int(hv[i])
        if s["group"] is None:  # still images: near-duplicates must stay together
            s["group"] = f"{source}_cluster{uf.find(i)}"
        else:
            s["group"] = f"{source}_{s['group']}"
    # Video datasets: different recordings of the same scene (same camera position, same
    # session) can contain near-identical frames. Videos linked by near-duplicate frames are
    # merged into one "scene" group, so a scene never appears in two splits.
    if cfg.get("group_regex") and cfg.get("merge_scenes", True):
        names = sorted({s["group"] for s in clean})
        gid = {g: k for k, g in enumerate(names)}
        guf = UnionFind(len(names))
        for i, j in hamming_neighbors(hv, near_dup_thr):
            a, b = clean[i], clean[j]
            if a["group"] != b["group"] and same_objects(a, b):
                guf.union(gid[a["group"]], gid[b["group"]])
                rep["cross_video_near_duplicate_pairs"] += 1
        for s in clean:
            s["video"] = s["group"]
            s["group"] = f"{source}_scene{guf.find(gid[s['group']])}"
        rep["videos"] = len(names)
        rep["scene_groups"] = len({s["group"] for s in clean})
    clean = [s for i, s in enumerate(clean) if i not in exact_drop]
    rep["images_valid"] = len(clean)
    rep["annotations_valid"] = int(sum(len(s["cls"]) for s in clean))
    report = dict(source=source, counts=dict(rep), raw_class_names=dict(raw_classes),
                  class_mapping=cfg["class_map"], issue_examples={k: v[:20] for k, v in issues.items()})
    return clean, report


# =============================================================================
# 4. LEAKAGE-SAFE TRAIN / VAL / TEST SPLIT
#    Whole groups (videos, sequences, near-duplicate clusters) are assigned to a
#    split; a greedy stratification keeps class proportions close to the target.
# =============================================================================


def group_split(samples: list[dict], ratios=(0.7, 0.15, 0.15), seed: int = 42) -> None:
    splits = ["train", "val", "test"]
    pre = [s for s in samples if s.get("split") in splits]
    todo = [s for s in samples if s.get("split") not in splits]
    if not todo:
        return
    groups = defaultdict(list)
    for s in todo:
        groups[s["group"]].append(s)
    nc = len(CLASSES)
    gvec = {g: np.bincount(np.concatenate([x["cls"] for x in ss] + [np.zeros(0, np.int64)]), minlength=nc)[:nc]
            .astype(float) for g, ss in groups.items()}
    gimg = {g: len(ss) for g, ss in groups.items()}
    tot_c = sum(gvec.values()) + 1e-9
    tot_i = sum(gimg.values())
    r = np.array(ratios, float) / sum(ratios)
    target_c = np.outer(r, tot_c)
    target_i = r * tot_i
    cur_c = np.zeros((3, nc))
    cur_i = np.zeros(3)
    rng = random.Random(seed)
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -gimg[g])  # big groups first (stable after shuffle)
    for g in order:
        best, best_score = 0, -1e18
        for k in range(3):
            if r[k] == 0:
                continue
            need_c = ((target_c[k] - cur_c[k]) / (target_c[k] + 1e-9) * (gvec[g] > 0)).sum()
            need_i = (target_i[k] - cur_i[k]) / (target_i[k] + 1e-9)
            score = need_c + 2.0 * need_i
            if score > best_score:
                best, best_score = k, score
        cur_c[best] += gvec[g]
        cur_i[best] += gimg[g]
        for s in groups[g]:
            s["split"] = splits[best]
    _ = pre


def leakage_report(samples: list[dict], thr: int = 4) -> dict:
    """Count val/test images that are near-duplicates of a TRAIN image (should be ~0)."""
    train = [s for s in samples if s["split"] == "train"]
    tr = np.array([s["phash"] for s in train], dtype=np.uint64)
    res = {}
    for sp in ("val", "test"):
        ev = [s for s in samples if s["split"] == sp]
        if len(tr) == 0 or not ev:
            res[sp] = {"images": len(ev), "near_duplicates_of_train": 0}
            continue
        hv = np.array([s["phash"] for s in ev], dtype=np.uint64)
        cnt = 0
        for s0 in range(0, len(hv), 256):
            x = (hv[s0:s0 + 256, None] ^ tr[None, :]).view(np.uint8).reshape(len(hv[s0:s0 + 256]), len(tr), 8)
            dist = _POP8[x].sum(axis=2)
            for a, row in enumerate(dist):
                cand = np.nonzero(row <= thr)[0]
                if any(same_objects(ev[s0 + a], train[j]) for j in cand[:200]):
                    cnt += 1
        res[sp] = {"images": len(ev), "near_duplicates_of_train": cnt,
                   "leakage_rate": round(cnt / max(1, len(ev)), 4)}
    groups = defaultdict(set)
    for s in samples:
        groups[s["group"]].add(s["split"])
    res["groups_in_multiple_splits"] = sum(1 for v in groups.values() if len(v) > 1)
    return res


# =============================================================================
# 5. IMAGE CONDITIONS (shared by dataset analysis, E7 and the runtime analyser)
# =============================================================================


def image_conditions(img_bgr: np.ndarray) -> dict:
    import cv2
    h, w = img_bgr.shape[:2]
    s = 320 / max(h, w)
    small = cv2.resize(img_bgr, (max(1, int(w * s)), max(1, int(h * s)))) if s < 1 else img_bgr
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(g, 80, 160)
    return dict(brightness=float(g.mean()), contrast=float(g.std()),
                sharpness=float(cv2.Laplacian(g, cv2.CV_64F).var()),
                edge_density=float((edges > 0).mean()))


def condition_buckets(c: dict) -> dict:
    light = "dark" if c["brightness"] < 70 else "bright" if c["brightness"] > 180 else "normal"
    bg = "clear_sky" if c["edge_density"] < 0.02 else "cluttered" if c["edge_density"] > 0.08 else "mixed"
    return {"lighting": light, "background": bg}


# =============================================================================
# 6. BUILD THE UNIFIED YOLO DATASET  (+ manifest, data.yaml, version hash)
# =============================================================================


def prepare_dataset(sources: list[str], name: str, copy: bool = False, inspect_only: bool = False,
                    seed: int = 42) -> Path:
    out = DATA_PROC / name
    all_samples, reports = [], []
    for src in sources:
        cfg = SOURCES[src]
        root = ROOT / cfg["root"]
        if not root.exists():
            raise SystemExit(f"Raw data for '{src}' not found at {root}. See docs/01_dataset_survey.md.")
        log(f"[{src}] reading ({cfg['format']}) …")
        raw = READERS[cfg["format"]](root, cfg)
        log(f"[{src}] {len(raw)} images found — validating …")
        clean, rep = inspect_and_clean(raw, cfg, src)
        if not cfg.get("official_splits"):
            group_split(clean, cfg["split_ratios"], seed)
        else:
            missing = [s for s in clean if s["split"] is None]
            if missing:
                group_split(missing, cfg["split_ratios"], seed)
        reports.append(rep)
        all_samples += clean
        log(f"[{src}] valid={rep['counts'].get('images_valid', 0)} "
            f"corrupted={rep['counts'].get('corrupted_images', 0)} "
            f"exact_dup={rep['counts'].get('exact_duplicates_removed', 0)}")
    leak = leakage_report(all_samples)
    out.mkdir(parents=True, exist_ok=True)
    save_json({"sources": sources, "inspection": reports, "leakage_check": leak}, out / "inspection_report.json")
    if inspect_only:
        log(f"Inspection only → {out / 'inspection_report.json'}")
        return out
    for sp in ("train", "val", "test"):
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    manifest, hash_lines = [], []
    import cv2
    for s in all_samples:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{s['source']}__{s['image'].stem}")
        dst = out / "images" / s["split"] / (safe + s["image"].suffix.lower())
        if not dst.exists():
            if copy:
                shutil.copy2(s["image"], dst)
            else:
                try:
                    os.symlink(s["image"].resolve(), dst)
                except OSError:
                    shutil.copy2(s["image"], dst)
        w, h = s["w"], s["h"]
        lines = [f"{c} {((b[0] + b[2]) / 2) / w:.6f} {((b[1] + b[3]) / 2) / h:.6f} "
                 f"{(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}" for b, c in zip(s["boxes"], s["cls"])]
        (out / "labels" / s["split"] / (safe + ".txt")).write_text("\n".join(lines))
        img = cv2.imread(str(s["image"]))
        cond = image_conditions(img)
        manifest.append(dict(file=dst.name, split=s["split"], source=s["source"], group=s["group"], w=w, h=h,
                             n_boxes=len(s["cls"]), classes=s["cls"].tolist(),
                             sizes=np.sqrt((s["boxes"][:, 2] - s["boxes"][:, 0]) *
                                           (s["boxes"][:, 3] - s["boxes"][:, 1])).round(2).tolist(),
                             **cond, **condition_buckets(cond)))
        hash_lines.append(f"{s['split']}/{dst.name}:" + ";".join(lines))
    version = sha1_lines(sorted(hash_lines))
    yaml_txt = (f"# generated by lab/uav_lab.py prepare — dataset version {version}\n"
                f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    (out / "data.yaml").write_text(yaml_txt)
    save_json({"name": name, "version": version, "sources": sources, "created": time.strftime("%Y-%m-%d %H:%M"),
               "images": manifest}, out / "manifest.json")
    log(f"Dataset '{name}' ready (version {version}) → {out}")
    analyze_dataset(name)
    return out


# =============================================================================
# 7. DATASET ANALYSIS & VISUALISATION
# =============================================================================


def analyze_dataset(name: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = DATA_PROC / name
    man = load_json(out / "manifest.json")
    rows = man["images"]
    adir = out / "analysis"
    adir.mkdir(exist_ok=True)
    splits = ["train", "val", "test"]
    img_cnt = Counter(r["split"] for r in rows)
    ann = {sp: Counter() for sp in splits}
    sizes = {sp: [] for sp in splits}
    rel = []
    for r in rows:
        for c, sz in zip(r["classes"], r["sizes"]):
            ann[r["split"]][c] += 1
            sizes[r["split"]].append(sz)
            rel.append(sz / math.sqrt(r["w"] * r["h"]))
    total_cls = sum((ann[sp] for sp in splits), Counter())
    counts = [total_cls.get(i, 0) for i in range(len(CLASSES))]
    present = [c for c in counts if c > 0]
    imbalance = (max(present) / min(present)) if present else float("nan")
    all_sizes = np.array(sum(sizes.values(), []))
    bucket_cnt = {b: int(((all_sizes >= lo) & (all_sizes < hi)).sum()) for b, (lo, hi) in SIZE_BUCKETS.items()}
    stats = dict(images=dict(img_cnt), total_images=len(rows),
                 annotations={sp: {CLASSES[k]: v for k, v in ann[sp].items()} for sp in splits},
                 total_annotations=int(sum(counts)), class_totals=dict(zip(CLASSES, counts)),
                 imbalance_ratio_max_min=round(imbalance, 2) if present else None,
                 background_images=sum(1 for r in rows if r["n_boxes"] == 0),
                 size_buckets=bucket_cnt,
                 lighting=dict(Counter(r["lighting"] for r in rows)),
                 background=dict(Counter(r["background"] for r in rows)),
                 version=man["version"])
    save_json(stats, adir / "dataset_stats.json")
    colors = ["#2f6db5", "#e07b39", "#3a9a5b", "#8a63b8"]
    # 1. images per split
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(splits, [img_cnt.get(s, 0) for s in splits], color="#2f6db5")
    for i, s in enumerate(splits):
        ax.text(i, img_cnt.get(s, 0), str(img_cnt.get(s, 0)), ha="center", va="bottom")
    ax.set_title(f"{name}: images per split"); ax.set_ylabel("images")
    fig.tight_layout(); fig.savefig(adir / "01_images_per_split.png", dpi=150); plt.close(fig)
    # 2. annotations per class per split (train/val distribution)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(CLASSES)); wbar = 0.27
    for k, sp in enumerate(splits):
        v = [ann[sp].get(i, 0) for i in range(len(CLASSES))]
        ax.bar(x + (k - 1) * wbar, v, wbar, label=sp, color=colors[k])
    ax.set_xticks(x, CLASSES); ax.set_ylabel("annotations"); ax.legend()
    ax.set_title(f"{name}: class distribution per split")
    fig.tight_layout(); fig.savefig(adir / "02_class_distribution_per_split.png", dpi=150); plt.close(fig)
    # 3. class balance
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(CLASSES, counts, color=colors)
    ax.set_title(f"{name}: class balance (max/min = {stats['imbalance_ratio_max_min']})")
    ax.set_xlabel("annotations")
    fig.tight_layout(); fig.savefig(adir / "03_class_balance.png", dpi=150); plt.close(fig)
    # 4. object size distribution
    if len(all_sizes):
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.logspace(np.log10(max(1, all_sizes.min())), np.log10(all_sizes.max() + 1), 40)
        ax.hist(all_sizes, bins=bins, color="#2f6db5")
        ax.set_xscale("log")
        for b, (lo, hi) in SIZE_BUCKETS.items():
            if lo > 0:
                ax.axvline(lo, color="k", ls="--", lw=0.8)
        ax.set_xlabel("object size  √(w·h)  [pixels, log]"); ax.set_ylabel("objects")
        ax.set_title(f"{name}: object size — " + ", ".join(f"{k}={v}" for k, v in bucket_cnt.items()))
        fig.tight_layout(); fig.savefig(adir / "04_object_size_distribution.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(rel, bins=40, color="#3a9a5b")
        ax.set_xlabel("relative object size  √(box area / image area)"); ax.set_ylabel("objects")
        ax.set_title(f"{name}: apparent (relative) size")
        fig.tight_layout(); fig.savefig(adir / "05_relative_size.png", dpi=150); plt.close(fig)
    # 6. objects per image + conditions
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
    axs[0].hist([r["n_boxes"] for r in rows], bins=range(0, max(r["n_boxes"] for r in rows) + 2), color="#8a63b8")
    axs[0].set_title("objects per image")
    lc = Counter(r["lighting"] for r in rows); axs[1].bar(lc.keys(), lc.values(), color="#e07b39")
    axs[1].set_title("lighting condition")
    bc = Counter(r["background"] for r in rows); axs[2].bar(bc.keys(), bc.values(), color="#2f6db5")
    axs[2].set_title("background condition")
    fig.tight_layout(); fig.savefig(adir / "06_objects_and_conditions.png", dpi=150); plt.close(fig)
    log(f"Analysis plots → {adir}")
    return stats


# =============================================================================
# 10. DATASET-LEVEL EVALUATION + SPEED BENCHMARK
# =============================================================================


def load_split(name: str, split: str) -> tuple[list[dict], dict]:
    d = DATA_PROC / name
    man = load_json(d / "manifest.json")
    if man is None:
        raise SystemExit(f"Dataset '{name}' not prepared. Run: python lab/uav_lab.py prepare --sources ... --name {name}")
    rows = [r for r in man["images"] if r["split"] == split]
    gts = {}
    for r in rows:
        lbl = d / "labels" / split / (Path(r["file"]).stem + ".txt")
        b, c = [], []
        for line in lbl.read_text().strip().splitlines() if lbl.exists() else []:
            k, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * r["w"], float(cy) * r["h"], float(bw) * r["w"], float(bh) * r["h"]
            b.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]); c.append(int(k))
        gts[r["file"]] = (np.array(b, np.float32).reshape(-1, 4), np.array(c, int))
    return rows, gts


def benchmark_speed(det: Detector, image_paths: list[Path], n: int = 100, warmup: int = 10) -> dict:
    """End-to-end latency per frame (pre-processing + inference + NMS/post-processing)."""
    import cv2
    paths = image_paths[:max(n, 1)]
    imgs = [cv2.imread(str(p)) for p in paths]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return {}
    mem = MemoryMeter(det.device)
    for i in range(warmup):
        det.predict(imgs[i % len(imgs)])
    synchronize(det.device)
    mem.reset()
    lat = []
    for img in imgs:
        t0 = time.perf_counter()
        det.predict(img)
        synchronize(det.device)
        lat.append((time.perf_counter() - t0) * 1000)
        mem.sample()
    lat = np.array(lat)
    return dict(fps=float(1000 / lat.mean()), latency_ms=float(lat.mean()), latency_p50_ms=float(np.median(lat)),
                latency_p95_ms=float(np.percentile(lat, 95)), memory_mb=round(mem.peak_mb, 1),
                memory_type=mem.label, frames=len(lat), device=det.device)


def resolve_weights(w: str) -> str:
    """Accept an experiment id, a path, or an Ultralytics model name."""
    ckpt = EXP_DIR / "checkpoints" / f"{w}_best.pt"
    if w in EXPERIMENTS or ckpt.exists():
        if not ckpt.exists():
            raise SystemExit(f"Experiment {w} has no checkpoint yet. Train it first: python lab/uav_lab.py train --exp {w}")
        return str(ckpt)
    for candidate in (Path(w), WEIGHTS_DIR / w, WEIGHTS_DIR / "academic" / w):
        if candidate.exists():
            return str(candidate)
    return w  # Ultralytics downloads official weights by name


def evaluate_model(weights: str, data: str, split: str = "test", imgsz: int = 640, tiles: bool = False,
                   clahe: bool = False, device: str = "auto", exp_id: str | None = None,
                   bench_frames: int = 100, tag: str = "") -> dict:
    """Score a model on a prepared split with the runtime detector (same NMS and class mapping as deployed)."""
    import cv2
    rows, gts = load_split(data, split)
    if not rows:
        raise SystemExit(f"Split '{split}' of dataset '{data}' is empty.")
    dev = select_device(device)
    path = resolve_weights(weights)
    det = Detector(path, imgsz=imgsz, device=dev, conf=0.001, tiles=tiles)
    name = f"{Path(path).stem}@{imgsz}" + ("+tiles" if tiles else "") + ("+clahe" if clahe else "")
    img_dir = DATA_PROC / data / "images" / split
    preds = {}
    log(f"Evaluating {name} on {data}/{split} ({len(rows)} images) ...")
    t0 = time.time()
    for k, r in enumerate(rows):
        b, sc, c = det.predict(cv2.imread(str(img_dir / r["file"])), clahe=clahe)
        preds[r["file"]] = (b, c, sc)
        if (k + 1) % 500 == 0:
            log(f"  {k + 1}/{len(rows)}")
    overall = evaluate_detections(gts, preds)
    by_size = {b: evaluate_detections(gts, preds, area_range=rng) for b, rng in SIZE_BUCKETS.items()}
    by_cond = {}
    for key in ("lighting", "background"):
        for val in sorted(set(r[key] for r in rows)):
            ids = [r["file"] for r in rows if r[key] == val]
            by_cond[f"{key}={val}"] = evaluate_detections(gts, preds, image_ids=ids)
    det.conf = 0.25
    speed = benchmark_speed(det, [img_dir / r["file"] for r in rows], n=bench_frames)
    eval_id = (exp_id or Path(path).stem) + f"__{data}__{split}__{imgsz}" + \
        ("_tiles" if tiles else "") + ("_clahe" if clahe else "") + tag
    res = dict(eval_id=eval_id, experiment_id=exp_id, weights=path, data=data,
               data_version=load_json(DATA_PROC / data / "manifest.json")["version"], split=split, imgsz=imgsz,
               tiles=tiles, clahe=clahe, supported_classes=det.supported_classes, overall=overall,
               by_size=by_size, by_condition=by_cond, speed=speed, eval_seconds=round(time.time() - t0, 1),
               hardware=hardware_info(dev), date=time.strftime("%Y-%m-%d %H:%M"))
    missing = sorted(set(CLASSES) - set(det.supported_classes))
    if missing:
        res["note"] = "These weights cannot detect: " + ", ".join(missing) + " (AP reported as 0)."
    save_json(res, EXP_DIR / "evals" / f"{eval_id}.json")
    o = overall
    log(f"  mAP50={o['map50']:.3f} mAP50-95={o['map50_95']:.3f} P={o['precision']:.3f} R={o['recall']:.3f} "
        f"F1={o['f1']:.3f} | {speed.get('fps', 0):.1f} FPS, {speed.get('latency_ms', 0):.1f} ms")
    return res


VALIDATION_FILE = ROOT / "docs" / "validation_profiles.json"
PROTOCOL = ("Scene-grouped validation split (no scene shared with training); COCO 101-point AP at IoU 0.5 and "
            "0.5:0.95; detections down to confidence 0.001; same detector settings as the runtime "
            "(class-agnostic NMS, IoU 0.5); scores apply only to the exact weights file (SHA-256) and input size.")


def build_validation_profiles(weights: str, data: str, sizes: list[int], modality: str, install: str | None = None,
                              device: str = "auto", exp_id: str | None = None) -> dict:
    """Measure each input size on the VALIDATION split and record it for the runtime Model Manager."""
    path = Path(resolve_weights(weights))
    if install:
        target = WEIGHTS_DIR / "academic" / install
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        path = target
    digest = file_sha256(path)
    store = load_json(VALIDATION_FILE, {}) or {}
    store["protocol"] = PROTOCOL
    store.setdefault("map50_by_weights_sha256", {})
    store.setdefault("details_by_weights_sha256", {})
    reg = load_json(REGISTRY, {}).get(exp_id or "", {})
    details = {"name": exp_id or path.stem, "file": path.name, "modality": modality, "data": data,
               "training": {k: reg.get(k) for k in ("dataset", "dataset_version", "epochs_run", "train_hours",
                                                     "accelerator", "imgsz")} if reg else None,
               "sizes": {}}
    for size in sizes:
        r = evaluate_model(str(path), data, "val", imgsz=size, device=device, exp_id=exp_id, tag="_profile")
        o = r["overall"]
        small = [r["by_size"][b]["map50"] for b in ("tiny", "small") if np.isfinite(r["by_size"][b]["map50"])]
        details["sizes"][str(size)] = {"map50": round(o["map50"], 4), "map50_95": round(o["map50_95"], 4),
                                       "map_small": round(float(np.mean(small)), 4) if small else None,
                                       "latency_ms": round(r["speed"].get("latency_ms", 0), 1),
                                       "device": r["speed"].get("device")}
        store["map50_by_weights_sha256"].setdefault(digest, {})[str(size)] = round(o["map50"], 4)
    details["classes"] = r["supported_classes"]
    store["details_by_weights_sha256"][digest] = details
    save_json(store, VALIDATION_FILE)
    log(f"Validation profiles for {path.name} ({modality}) written to {VALIDATION_FILE}")
    return details


# =============================================================================
# 11. EXPERIMENT REGISTRY (reproducibility) + optional MLflow
# =============================================================================
REGISTRY = EXP_DIR / "registry.json"


def registry_update(exp_id: str, **fields) -> None:
    reg = load_json(REGISTRY, {})
    e = reg.get(exp_id, {"experiment_id": exp_id})
    e.update(fields)
    reg[exp_id] = e
    save_json(reg, REGISTRY)
    # flat CSV copy for Excel / the report
    keys = ["experiment_id", "status", "date", "group", "dataset", "dataset_version", "model", "arch", "imgsz",
            "epochs_planned", "epochs_run", "batch", "optimizer", "lr0", "train_hours", "accelerator",
            "val_map50", "val_map50_95", "checkpoint"]
    with open(EXP_DIR / "registry.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for v in reg.values():
            wr.writerow(v)


def mlflow_log(exp_id: str, params: dict, metrics: dict, artifacts: list[Path]) -> None:
    """Optional MLflow tracking (SQLite backend). View with:
    mlflow ui --backend-store-uri sqlite:///experiments/mlflow.db"""
    try:
        import mlflow
        EXP_DIR.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(EXP_DIR / 'mlflow.db').resolve()}")
        mlflow.set_experiment("UAV-Project")
        with mlflow.start_run(run_name=exp_id):
            mlflow.log_params({k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if isinstance(v, (int, float)) and math.isfinite(v)})
            for a in artifacts:
                if Path(a).exists():
                    mlflow.log_artifact(str(a))
        log("MLflow run logged → experiments/mlflow.db")
    except Exception as e:  # tracking must never break training
        log(f"MLflow logging skipped: {e}")


# =============================================================================
# 12. TRAINING (offline)  — transfer learning from COCO-pretrained weights
# =============================================================================


def train_experiment(exp_id: str, device: str = "auto", overrides: dict | None = None, use_mlflow: bool = False,
                     evaluate_after: bool = True) -> dict:
    from ultralytics import YOLO, RTDETR, settings
    settings.update({"mlflow": False})  # we log to MLflow ourselves with full metadata
    if exp_id not in EXPERIMENTS:
        raise SystemExit(f"Unknown experiment {exp_id}. See: python lab/uav_lab.py experiments --list")
    cfg = {**EXPERIMENTS[exp_id], **(overrides or {})}
    data_yaml = DATA_PROC / cfg["data"] / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"Dataset '{cfg['data']}' not prepared yet (missing {data_yaml}).")
    dev = select_device(device)
    seed_everything(cfg["seed"])
    hw = hardware_info(dev)
    version = load_json(DATA_PROC / cfg["data"] / "manifest.json")["version"]
    weights = resolve_weights(cfg["model"])
    registry_update(exp_id, status="running", date=time.strftime("%Y-%m-%d %H:%M"), group=cfg["group"],
                    dataset=cfg["data"], dataset_version=version, model=cfg["model"], arch=cfg["arch"],
                    imgsz=cfg["imgsz"], epochs_planned=cfg["epochs"], batch=cfg["batch"],
                    optimizer=cfg["optimizer"], lr0=cfg["lr0"], accelerator=hw["accelerator"], hardware=hw,
                    config=cfg)
    run_dir = EXP_DIR / "runs" / exp_id
    last = run_dir / "weights" / "last.pt"
    prev = load_json(REGISTRY, {}).get(exp_id, {})
    done_epochs = len(list(csv.DictReader(open(run_dir / "results.csv")))) if (run_dir / "results.csv").exists() else 0
    t0 = time.time() - float(prev.get("elapsed_before_resume_s", 0))
    if last.exists() and 0 < done_epochs < cfg["epochs"]:
        # interrupted run: continue from the last checkpoint (same optimizer state and schedule)
        log(f"Resuming {exp_id} from epoch {done_epochs} ({last})")
        model = (RTDETR if cfg["arch"] == "rtdetr" else YOLO)(str(last))
        model.train(resume=True)
    else:
        model = (RTDETR if cfg["arch"] == "rtdetr" else YOLO)(weights)
        log(f"Training {exp_id}: {cfg['model']} on {cfg['data']} (v{version}) | device={dev} ({hw['accelerator']})")
        model.train(data=str(data_yaml), epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"],
                    optimizer=cfg["optimizer"], lr0=cfg["lr0"], momentum=cfg["momentum"],
                    weight_decay=cfg["weight_decay"], warmup_epochs=cfg["warmup_epochs"],
                    patience=cfg["patience"] or 100, seed=cfg["seed"], deterministic=True, cos_lr=cfg["cos_lr"],
                    close_mosaic=cfg["close_mosaic"], fraction=cfg.get("fraction", 1.0), device=dev,
                    workers=cfg.get("workers", 4), freeze=cfg.get("freeze"),
                    project=str(EXP_DIR / "runs"), name=exp_id, exist_ok=True, plots=True, verbose=False,
                    amp=dev != "cpu")
    # training time = sum of the per-epoch times Ultralytics logs (correct across resumes)
    rows_t = list(csv.DictReader(open(run_dir / "results.csv"))) if (run_dir / "results.csv").exists() else []
    if rows_t and "time" in rows_t[-1]:
        # the "time" column is cumulative within one run and restarts after a resume: add the segments
        total, prev_t = 0.0, 0.0
        for r in rows_t:
            t = float(r["time"])
            if t < prev_t:
                total += prev_t
            prev_t = t
        train_hours = (total + prev_t) / 3600
    else:
        train_hours = (time.time() - t0) / 3600
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    ckpt = EXP_DIR / "checkpoints" / f"{exp_id}_best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best if best.exists() else save_dir / "weights" / "last.pt", ckpt)
    # parse training log
    hist = list(csv.DictReader(open(save_dir / "results.csv"))) if (save_dir / "results.csv").exists() else []
    hist = [{k.strip(): v for k, v in r.items()} for r in hist]
    best_row = max(hist, key=lambda r: float(r.get("metrics/mAP50-95(B)", 0) or 0)) if hist else {}
    val = dict(val_map50=float(best_row.get("metrics/mAP50(B)", "nan") or "nan"),
               val_map50_95=float(best_row.get("metrics/mAP50-95(B)", "nan") or "nan"),
               val_precision=float(best_row.get("metrics/precision(B)", "nan") or "nan"),
               val_recall=float(best_row.get("metrics/recall(B)", "nan") or "nan"),
               best_epoch=int(float(best_row.get("epoch", -1))) if best_row else None)
    plot_training_curves(save_dir / "results.csv", REPORT_DIR / "figures" / f"train_{exp_id}.png", exp_id)
    registry_update(exp_id, status="trained", epochs_run=len(hist), train_hours=round(train_hours, 3),
                    train_gpu_hours=round(train_hours, 3) if device_kind(dev) != "cpu" else 0.0,
                    checkpoint=str(ckpt.relative_to(ROOT)), run_dir=str(save_dir.relative_to(ROOT)), **val)
    log(f"Done in {train_hours:.2f} h → {ckpt}  (val mAP50-95={val['val_map50_95']:.3f})")
    if use_mlflow:
        mlflow_log(exp_id, cfg, {**val, "train_hours": train_hours},
                   [ckpt, save_dir / "results.csv", REPORT_DIR / "figures" / f"train_{exp_id}.png"])
    if evaluate_after:
        for sp in ("val", "test"):
            r = evaluate_model(exp_id, cfg["data"], sp, imgsz=cfg["imgsz"], device=device, exp_id=exp_id)
            registry_update(exp_id, **{f"{sp}_eval": r["eval_id"]})
        registry_update(exp_id, status="done")
    return load_json(REGISTRY)[exp_id]


def plot_training_curves(results_csv: Path, out_png: Path, title: str) -> None:
    if not results_csv.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(results_csv))]
    if not rows:
        return
    ep = [int(float(r["epoch"])) for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for key in [k for k in rows[0] if k.startswith("train/")]:
        axs[0].plot(ep, [float(r[key]) for r in rows], label=key.replace("train/", ""))
    axs[0].set_title("training loss"); axs[0].legend(fontsize=7)
    for key in [k for k in rows[0] if k.startswith("val/")]:
        axs[1].plot(ep, [float(r[key]) for r in rows], label=key.replace("val/", ""))
    axs[1].set_title("validation loss"); axs[1].legend(fontsize=7)
    for key in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        if key in rows[0]:
            axs[2].plot(ep, [float(r[key]) for r in rows], label=key.split("/")[1])
    axs[2].set_title("validation metrics"); axs[2].legend(fontsize=7); axs[2].set_ylim(0, 1)
    for a in axs:
        a.set_xlabel("epoch")
    fig.suptitle(title)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out_png, dpi=150); plt.close(fig)



# =============================================================================
# COMMAND-LINE INTERFACE
# =============================================================================


def cmd_experiments(a):
    reg = load_json(REGISTRY, {})
    print(f"{'ID':28s} {'group':6s} {'data':12s} {'model':14s} {'imgsz':5s} {'ep':4s} {'status':10s} {'train h':8s}")
    for k, v in EXPERIMENTS.items():
        e = reg.get(k, {})
        print(f"{k:28s} {v['group']:6s} {v['data']:12s} {v['model']:14s} {v['imgsz']:<5d} {v['epochs']:<4d} "
              f"{e.get('status', 'planned'):10s} {str(e.get('train_hours', '-')):8s}")
    print("\nEvaluation-only experiments:")
    for k, v in EVAL_PLAN.items():
        print(f"  {k}: {v}")


def main():
    ap = argparse.ArgumentParser(description="UAV Project offline lab", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | 0 (CUDA GPU index)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract-frames", help="video(s) -> frames named <video>_f000123.jpg")
    s.add_argument("--videos", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--stride", type=int, default=5)
    s = sub.add_parser("convert-halmstad", help="Halmstad videos + *_LABELS.mat -> frames + labels.csv")
    s.add_argument("--src", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--modality", choices=["V", "IR"], default="V")
    s.add_argument("--stride", type=int, default=30)
    s.add_argument("--max-per-class", type=int)
    s = sub.add_parser("prepare", help="inspect, clean, split (leakage-safe) and build a YOLO dataset")
    s.add_argument("--sources", nargs="+", required=True, choices=list(SOURCES))
    s.add_argument("--name", required=True)
    s.add_argument("--copy", action="store_true")
    s.add_argument("--inspect-only", action="store_true")
    s.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("analyze", help="dataset statistics and plots")
    s.add_argument("--name", required=True)
    s = sub.add_parser("experiments", help="planned experiments and their status")
    s.add_argument("--list", action="store_true")
    s = sub.add_parser("train", help="offline training of one or more experiments")
    s.add_argument("--exp", required=True, nargs="+")
    s.add_argument("--epochs", type=int)
    s.add_argument("--batch", type=int)
    s.add_argument("--imgsz", type=int)
    s.add_argument("--fraction", type=float)
    s.add_argument("--workers", type=int)
    s.add_argument("--mlflow", action="store_true")
    s.add_argument("--no-eval", action="store_true")
    s = sub.add_parser("evaluate", help="metrics + speed of a model on a dataset split")
    s.add_argument("--exp")
    s.add_argument("--weights")
    s.add_argument("--data", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--tiles", action="store_true")
    s.add_argument("--clahe", action="store_true")
    s = sub.add_parser("profile", help="validation results per input size -> docs/validation_profiles.json")
    s.add_argument("--exp")
    s.add_argument("--weights")
    s.add_argument("--data", required=True)
    s.add_argument("--sizes", type=int, nargs="+", required=True)
    s.add_argument("--modality", choices=["visible", "infrared", "any"], required=True)
    s.add_argument("--install", help="copy the weights to weights/academic/<name> before profiling")
    a = ap.parse_args()
    if a.cmd == "extract-frames":
        for v in a.videos:
            log(f"{v}: {extract_frames(Path(v), Path(a.out) / Path(v).stem, a.stride)} frames")
    elif a.cmd == "convert-halmstad":
        convert_halmstad(Path(a.src), Path(a.out), a.modality, a.stride, max_per_class=a.max_per_class)
    elif a.cmd == "prepare":
        prepare_dataset(a.sources, a.name, a.copy, a.inspect_only, a.seed)
    elif a.cmd == "analyze":
        analyze_dataset(a.name)
    elif a.cmd == "experiments":
        cmd_experiments(a)
    elif a.cmd == "train":
        ov = {k: v for k, v in dict(epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, fraction=a.fraction,
                                    workers=a.workers).items() if v is not None}
        for e in a.exp:
            train_experiment(e, a.device, ov, a.mlflow, not a.no_eval)
    elif a.cmd == "evaluate":
        w = a.exp or a.weights
        if not w:
            raise SystemExit("give --exp or --weights")
        evaluate_model(w, a.data, a.split, a.imgsz, a.tiles, a.clahe, a.device, exp_id=a.exp)
    elif a.cmd == "profile":
        w = a.exp or a.weights
        if not w:
            raise SystemExit("give --exp or --weights")
        build_validation_profiles(w, a.data, a.sizes, a.modality, a.install, a.device, exp_id=a.exp)


if __name__ == "__main__":
    main()
