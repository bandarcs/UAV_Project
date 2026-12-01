"""Automated model management.

Before processing:  measure every local model on this device (calibration), match it to its labelled
                    validation results by SHA-256, detect whether the video is visible or infrared, and pick
                    the starting configuration (select_profile).
During processing:  AdaptivePolicy switches model / input size / contrast enhancement from measured latency,
                    object size, confidence and brightness; RateController sets the frame stride in live mode.
Every decision is written with its measured inputs and a reason.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import POLICY, WEIGHT_PATTERNS
from .detection import class_mapping, load_model, sync_device


# ----------------------------------------------------------------------------------------------
# Frame-rate scheduling (live / replay)
# ----------------------------------------------------------------------------------------------
def frame_stride(source_fps, latency_ms):
    rate_limit = math.ceil(source_fps / POLICY["max_analysis_fps"])
    time_limit = math.ceil(source_fps * latency_ms * POLICY["timing_margin"] / 1000)
    return max(1, rate_limit, time_limit)


def skip_factor(stride):
    """Share of accuracy kept when only 1 frame in `stride` is analysed and the tracker predicts the rest
    (relative loss per skipped frame measured on validation videos: tools/calibrate_stride_penalty.py)."""
    return max(0.1, 1.0 - POLICY["stride_penalty"] * (stride - 1))


@dataclass
class RateController:
    source_fps: float
    stride: int
    lower_windows: int = 0

    def update(self, median_ms):
        suggested = frame_stride(self.source_fps, median_ms)
        if suggested > self.stride:
            self.stride, self.lower_windows = suggested, 0  # slow down at once when latency rises
            return self.stride
        if suggested < self.stride:
            self.lower_windows += 1
            if self.lower_windows >= 2:  # speed up only after two faster windows in a row
                self.stride, self.lower_windows = suggested, 0
                return self.stride
        else:
            self.lower_windows = 0
        return None


# ----------------------------------------------------------------------------------------------
# Video modality
# ----------------------------------------------------------------------------------------------
def detect_modality(samples) -> dict:
    """Infrared cameras give grey frames (R = G = B), so colour saturation is close to zero."""
    sats = [float(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean()) for f in samples]
    mean = statistics.mean(sats) if sats else 0.0
    return {"modality": "infrared" if mean < POLICY["infrared_saturation"] else "visible",
            "mean_saturation": round(mean, 2), "threshold": POLICY["infrared_saturation"]}


# ----------------------------------------------------------------------------------------------
# Labelled validation results, matched to the exact weights file by SHA-256
# ----------------------------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validation_profiles(project_root):
    """Returns (protocol, {(sha256, size): mAP50}, {sha256: details})."""
    path = Path(project_root) / "docs" / "validation_profiles.json"
    if not path.is_file():
        return None, {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Validation profiles must be a JSON object.")
    protocol = data.get("protocol")
    by_hash = data.get("map50_by_weights_sha256")
    if not isinstance(protocol, str) or not protocol.strip() or not isinstance(by_hash, dict):
        raise ValueError("Validation profiles require a named protocol and scores by fingerprint.")
    allowed = {str(v) for v in POLICY["validation_sizes"]}
    scores = {}
    for digest, sizes in by_hash.items():
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest) or not isinstance(sizes, dict):
            raise ValueError("Invalid weights fingerprint in validation profiles.")
        for size, score in sizes.items():
            if size not in allowed or type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError("Invalid size or mAP50 in validation profiles.")
            scores[digest, int(size)] = score
    details = data.get("details_by_weights_sha256", {})
    if not isinstance(details, dict):
        raise ValueError("details_by_weights_sha256 must be an object.")
    return protocol, scores, details


# ----------------------------------------------------------------------------------------------
# Calibration on this device
# ----------------------------------------------------------------------------------------------
def candidate_weights(project_root):
    weights = Path(project_root) / "weights"
    found = {}
    for pattern in WEIGHT_PATTERNS:
        for path in sorted(weights.glob(pattern)):
            found[path.name] = path
    academic = sorted((weights / "academic").glob("*.pt"))
    return [found[name] for name in sorted(found)], academic


def calibrate_models(project_root, output, samples, video_long_edge, device, modality="visible"):
    """Time every compatible (weights, size) on the sample frames; attach validation and modality facts."""
    official, academic = candidate_weights(project_root)
    paths = official + academic
    if not paths:
        raise ValueError("Put YOLO model files in weights/, or trained models in weights/academic/.")
    protocol, scores, details = validation_profiles(project_root)

    # pass 1: read class lists and fingerprints (cheap), decide what is worth timing
    entries = []
    for path in paths:
        entry = {"path": path, "academic": path in academic}
        try:
            model = load_model(path)
            if model.task != "detect":
                entry["error"] = "Not a detection model."
            else:
                entry["mapping"] = class_mapping(model.names)
                entry["parameters"] = sum(p.numel() for p in model.model.parameters())
                if not entry["mapping"]:
                    entry["error"] = "No requested classes in weights."
            del model
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["sha256"] = file_sha256(path)
        entry["details"] = details.get(entry["sha256"], {})
        entry["modality"] = entry["details"].get("modality", "any")
        if "error" not in entry and entry["modality"] not in ("any", modality):
            entry["error"] = f"Trained for {entry['modality']} video; this video is {modality}."
        entries.append(entry)
    validated_cover = [len(set(e["mapping"].values())) for e in entries
                       if "error" not in e and any((e["sha256"], s) in scores for s in POLICY["validation_sizes"])]
    best_cover = max(validated_cover, default=0)

    profiles = []
    for e in entries:
        base = {"weights": str(e["path"]), "weights_sha256": e["sha256"], "modality": e["modality"]}
        if "error" in e:
            profiles.append({**base, "ok": False, "error": e["error"]})
            continue
        classes = sorted(set(e["mapping"].values()))
        if len(classes) < best_cover:
            profiles.append({**base, "ok": False, "supported_classes": classes,
                             "error": f"Skipped: covers {len(classes)} classes; a validated {best_cover}-class model is available."})
            continue
        validated_sizes = [s for s in POLICY["validation_sizes"] if (e["sha256"], s) in scores]
        sizes = validated_sizes or [s for s in POLICY["sizes"] if s == 640 or video_long_edge >= s]
        model = None
        try:
            model = load_model(e["path"])
            for size in sizes:
                trial = {**base, "imgsz": size, "parameters": e["parameters"], "supported_classes": classes,
                         "name": e["details"].get("name", e["path"].stem)}
                if (e["sha256"], size) in scores:
                    sd = e["details"].get("sizes", {}).get(str(size), {})
                    trial.update(validation_map50=scores[e["sha256"], size], validation_protocol=protocol,
                                 validation_map50_95=sd.get("map50_95"), validation_map_small=sd.get("map_small"))
                if trial.get("validation_map50") == 0:
                    trial["recorded_selection_error"] = "No correct detections in labelled validation."
                elif e["academic"] and "validation_map50" not in trial:
                    trial["recorded_selection_error"] = "Custom weights and input size lack matching labelled validation."
                try:
                    kwargs = dict(imgsz=size, conf=POLICY["confidence"], classes=sorted(e["mapping"]),
                                  agnostic_nms=POLICY["class_agnostic_nms"], device=device, verbose=False)
                    model.predict(samples[0], **kwargs)  # warm-up is not measured
                    times = []
                    for frame in samples * 2:            # 6 measured frames
                        sync_device(device)
                        tick = time.perf_counter()
                        model.predict(frame, **kwargs)
                        sync_device(device)
                        times.append((time.perf_counter() - tick) * 1000)
                    trial.update(ok=True, latency_ms=statistics.median(times))
                    print(f"Calibrated {e['path'].name}, size {size}: {trial['latency_ms']:.1f} ms", flush=True)
                except Exception as exc:
                    trial.update(ok=False, error=f"{type(exc).__name__}: {exc}")
                profiles.append(trial)
        except Exception as exc:
            profiles.append({**base, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del model
            gc.collect()
            if device not in ("cpu", "mps"):
                import torch
                torch.cuda.empty_cache()
        _write(output / "calibration.json", profiles)
    _write(output / "calibration.json", profiles)
    return profiles


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------
# Starting configuration
# ----------------------------------------------------------------------------------------------
def usable_profiles(profiles, recorded):
    good = [p for p in profiles if p.get("ok") and p.get("latency_ms", 0) > 0
            and math.isfinite(p["latency_ms"]) and p.get("supported_classes")]
    if recorded:
        good = [p for p in good if p.get("recorded_selection_error") is None]
    return good


def select_profile(profiles, source_fps, difficult, *, recorded=False):
    good = [p for p in profiles if p.get("ok") and p["latency_ms"] > 0
            and math.isfinite(p["latency_ms"]) and p["supported_classes"]]
    if not good:
        raise ValueError("No local detection model completed a valid calibration trial.")
    if recorded:
        good = [p for p in good if p.get("recorded_selection_error") is None]
        if not good:
            raise ValueError("No model is eligible for recorded analysis. Install baseline weights or validate the custom weights and input size first.")
    groups = {}
    for p in good:
        groups.setdefault(tuple(sorted(p["supported_classes"])), []).append(p)
    supported = max(sorted(groups), key=lambda key: (len(key), len(groups[key])))
    comparable = groups[supported]  # never trade away supported classes for speed  لا نضحي بفئة مدعومة مقابل السرعة.
    target_fps = min(source_fps, POLICY["max_analysis_fps"])
    budget_ms = 1000 / target_fps
    feasible = [p for p in comparable if p["latency_ms"] * POLICY["timing_margin"] <= budget_ms]
    eligible = comparable if recorded else feasible
    validated = [p for p in eligible if "validation_map50" in p]
    live_validated = [p for p in comparable if "validation_map50" in p] if not recorded else []
    if live_validated:
        def live_score(p):  # validated accuracy minus the frames this configuration would have to skip
            acc = p.get("validation_map50_95") or p["validation_map50"]
            return acc * skip_factor(frame_stride(source_fps, p["latency_ms"]))
        selected = max(live_validated, key=lambda p: (live_score(p), -p["latency_ms"]))
        reason = "Selected by validated accuracy, reduced for the frame skipping it needs at the measured speed."
    elif validated:
        selected = max(validated, key=lambda p: (p["validation_map50"], -p["latency_ms"]))
        reason = "Selected by labelled validation mAP50 within the eligible class coverage and timing constraints."
    elif feasible:
        if difficult:
            selected = max(feasible, key=lambda p: (p["parameters"], p["imgsz"], -p["latency_ms"]))
        else:
            selected = max(feasible, key=lambda p: (p["imgsz"], p["parameters"], -p["latency_ms"]))
        reason = "Measured timing fits the source-rate budget; detail/model preference is heuristic."
    else:
        selected = min(comparable, key=lambda p: p["latency_ms"])
        reason = "No profile meets the timing budget; selected the fastest compatible profile."
    stride = 1 if recorded else frame_stride(source_fps, selected["latency_ms"])
    return dict(selected), stride, reason


# ----------------------------------------------------------------------------------------------
# Runtime adaptation
# ----------------------------------------------------------------------------------------------
def _key(p):
    return f"{Path(p['weights']).name}@{p['imgsz']}"


@dataclass
class AdaptivePolicy:
    """Switches between validated configurations while the video is processed.

    candidates : calibrated profiles with the same class coverage as the starting one
    live       : True for live / replay (frame budget applies), False for recorded analysis
    """

    candidates: list
    start: dict
    source_fps: float
    live: bool
    stride: int = 1
    manage_stride: bool = True   # False for live streams: the reader already keeps only the newest frame
    enable_clahe: bool = True    # False only for the fixed-configuration experiment baseline
    decisions: list = field(default_factory=list)

    def __post_init__(self):
        self.candidates = sorted(self.candidates, key=lambda p: p["latency_ms"])
        self.idx = next((i for i, p in enumerate(self.candidates) if _key(p) == _key(self.start)), 0)
        self.validated = all("validation_map50" in p for p in self.candidates) and len(self.candidates) > 1
        self.rate = RateController(self.source_fps, self.stride)
        self.budget_ms = (1000 / min(self.source_fps, POLICY["max_analysis_fps"]) / POLICY["timing_margin"]
                          if self.live else math.inf)
        self.clahe = False
        self.dwell = 0
        self.lat_ema = None
        self.window = []
        self.small = deque(maxlen=60)
        self.conf = deque(maxlen=60)
        self.low_conf_run = 0
        self.brightness = 128.0
        self.slow_ref = 1.0

    @property
    def current(self):
        return self.candidates[self.idx]

    def utility(self, p, small_mode):
        """Validated mAP50-95. With mostly small objects, sizes that are weaker on small objects lose half of
        their small-object gap, so the small-object score breaks ties without replacing the main score."""
        base = float(p.get("validation_map50_95") or p.get("validation_map50") or 0.0)
        smalls = [c.get("validation_map_small") for c in self.candidates if c.get("validation_map_small") is not None]
        if small_mode and smalls and p.get("validation_map_small") is not None:
            base -= 0.5 * (max(smalls) - float(p["validation_map_small"]))
        return base

    def observe(self, frame, latency_ms, tracks, brightness):
        self.brightness = brightness
        if latency_ms is not None:
            self.lat_ema = latency_ms if self.lat_ema is None else 0.8 * self.lat_ema + 0.2 * latency_ms
            self.window.append(latency_ms)
            if self.live and self.manage_stride and len(self.window) >= POLICY["schedule_window"]:
                new = self.rate.update(statistics.median(self.window))
                self.window.clear()
                if new is not None:
                    self.stride = new
                    self._log(frame, "stride", f"measured latency → analyse 1 of every {new} frames")
        seen = [t for t in tracks if not t["predicted"]]
        if seen:
            sizes = [math.sqrt(max(1.0, (t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]))) for t in seen]
            self.small.append(float(np.mean([s < POLICY["small_object_px"] for s in sizes])))
            self.conf.append(float(np.mean([t["score"] for t in seen])))
            self.low_conf_run = self.low_conf_run + 1 if self.conf[-1] < POLICY["low_confidence"] else 0

    def needed_stride(self, p, slowdown):
        """Frames per analysis a configuration needs to keep up with a live source (1 for recorded video)."""
        if not self.live:
            return 1
        return max(1, math.ceil(p["latency_ms"] * slowdown / self.budget_ms))

    def score(self, p, slowdown, small_mode):
        """Validated accuracy, reduced by the measured relative loss for every frame it would have to skip."""
        return self.utility(p, small_mode) * skip_factor(self.needed_stride(p, slowdown))

    def decide(self, frame):
        """Called before each analysed frame. Returns (profile, use_clahe)."""
        self.dwell += 1
        dark = self.enable_clahe and self.brightness < POLICY["dark_brightness"]
        if dark != self.clahe:
            self.clahe = dark
            self._log(frame, "clahe", "low light → contrast enhancement on" if dark else "light normal → enhancement off")
        if not self.validated:
            return self.current, self.clahe
        cur = self.current
        slowdown = float(np.clip((self.lat_ema / cur["latency_ms"]) if self.lat_ema else 1.0, 0.25, 10))
        small_mode = bool(self.small) and float(np.mean(self.small)) > POLICY["small_ratio"]
        low_conf = self.low_conf_run >= POLICY["low_confidence_frames"]
        load_changed = (self.live and self.lat_ema is not None and
                        max(slowdown / self.slow_ref, self.slow_ref / slowdown) >= POLICY["load_change"])
        if not (self.dwell >= POLICY["dwell_frames"] or load_changed or low_conf):  # يثبت 30 إطارًا قبل أي تبديل حتى لا يتذبذب.
            return cur, self.clahe
        # live: every configuration is scored with the frame skipping it would need on this computer right now
        scores = [self.score(p, slowdown, small_mode) - (0.05 if low_conf and i == self.idx else 0.0)
                  for i, p in enumerate(self.candidates)]
        best = int(np.argmax(scores))
        if best != self.idx and (scores[best] > scores[self.idx] + 0.005 or low_conf):
            reason = ("latency over budget" if load_changed and slowdown > self.slow_ref else
                      "device faster again" if load_changed else "low confidence" if low_conf else
                      "small objects" if small_mode else "higher validated accuracy fits")
            self._log(frame, "model", reason, previous=_key(cur), selected=_key(self.candidates[best]),
                      slowdown=round(slowdown, 2), small_mode=small_mode,
                      needed_stride=self.needed_stride(self.candidates[best], slowdown))
            self.idx = best
        self.slow_ref = slowdown
        self.dwell = 0
        self.low_conf_run = 0 if low_conf else self.low_conf_run
        return self.current, self.clahe

    def _log(self, frame, kind, reason, **extra):
        self.decisions.append({"frame": frame, "kind": kind, "reason": reason, "config": _key(self.current),
                               "stride": self.stride, "clahe": self.clahe,
                               "latency_ema_ms": round(self.lat_ema or 0.0, 2), **extra})
