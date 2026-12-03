# ملف مدير النماذج (الأتمتة): هذا الجزء الذي يتخذ القرارات بدل الأدمن.
# قبل التحليل: يقيس سرعة كل نموذج على هذا الجهاز، ويربطه بنتائج التحقق، ويعرف نوع الكاميرا، ويختار نقطة البداية.
# أثناء التحليل: يغيّر النموذج وحجم الصورة وتحسين التباين حسب السرعة وحجم الأجسام والثقة والإضاءة، ويكتب سبب كل قرار.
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
# تحسب كل كم إطار نحلل إطاراً واحداً (stride). مثال: 3 تعني نحلل إطاراً ونتخطى اثنين.
# تعتمد على سرعة الفيديو وزمن الكشف على هذا الجهاز.
def frame_stride(source_fps, latency_ms):
    rate_limit = math.ceil(source_fps / POLICY["max_analysis_fps"])  # حتى لا نتجاوز 30 إطاراً محللاً في الثانية.
    time_limit = math.ceil(source_fps * latency_ms * POLICY["timing_margin"] / 1000)  # عدد الإطارات التي تمر أثناء تحليل إطار واحد.
    return max(1, rate_limit, time_limit)


# نسبة الدقة التي تبقى عند تخطي الإطارات: كل إطار متخطى يُنقص الدقة 3% (قيمة مقاسة)، ولا تنزل عن 10%.
def skip_factor(stride):
    """Share of accuracy kept when only 1 frame in `stride` is analysed and the tracker predicts the rest
    (relative loss per skipped frame measured on validation videos: tools/calibrate_stride_penalty.py)."""
    return max(0.1, 1.0 - POLICY["stride_penalty"] * (stride - 1))


# يتحكم في عدد الإطارات المتخطاة أثناء البث: يبطئ فوراً إذا زاد زمن الكشف، ويسرّع فقط بعد قياسين أسرع متتاليين.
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
# تعرف هل الفيديو حراري أم عادي: الكاميرا الحرارية تعطي صوراً رمادية تشبّع ألوانها قريب من الصفر،
# فإذا كان متوسط التشبّع أقل من 2 فالفيديو حراري.
def detect_modality(samples) -> dict:
    """Infrared cameras give grey frames (R = G = B), so colour saturation is close to zero."""
    sats = [float(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean()) for f in samples]  # متوسط التشبّع لكل عيّنة.
    mean = statistics.mean(sats) if sats else 0.0
    return {"modality": "infrared" if mean < POLICY["infrared_saturation"] else "visible",
            "mean_saturation": round(mean, 2), "threshold": POLICY["infrared_saturation"]}


# ----------------------------------------------------------------------------------------------
# Labelled validation results, matched to the exact weights file by SHA-256
# ----------------------------------------------------------------------------------------------
# تحسب بصمة SHA-256 لملف النموذج. البصمة تتغير إذا تغيّر الملف ولو ببايت واحد،
# فنتأكد أن نتائج التحقق تخص هذا الملف بالضبط. القراءة على أجزاء (1 ميجابايت) لتوفير الذاكرة.
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# تقرأ ملف docs/validation_profiles.json الذي فيه دقة كل نموذج مدرّب على بيانات التحقق لكل حجم صورة،
# وتتأكد أن الملف سليم (البصمة 64 حرفاً، والدقة بين 0 و1، والأحجام مسموحة).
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
# تبحث عن ملفات النماذج: النماذج الجاهزة في weights/ والنماذج المدرّبة في weights/academic/.
def candidate_weights(project_root):
    weights = Path(project_root) / "weights"
    found = {}
    for pattern in WEIGHT_PATTERNS:
        for path in sorted(weights.glob(pattern)):
            found[path.name] = path
    academic = sorted((weights / "academic").glob("*.pt"))
    return [found[name] for name in sorted(found)], academic


# المعايرة: تجرب كل نموذج وكل حجم صورة على عيّنات الفيديو وتقيس زمن الكشف على هذا الجهاز،
# وتضيف لكل تجربة دقة التحقق إن وجدت. النتيجة تُحفظ في calibration.json.
def calibrate_models(project_root, output, samples, video_long_edge, device, modality="visible"):
    """Time every compatible (weights, size) on the sample frames; attach validation and modality facts."""
    official, academic = candidate_weights(project_root)
    paths = official + academic
    if not paths:
        raise ValueError("Put YOLO model files in weights/, or trained models in weights/academic/.")
    protocol, scores, details = validation_profiles(project_root)

    # المرور الأول: قراءة فئات كل نموذج وبصمته، واستبعاد النماذج غير المناسبة قبل قياس سرعتها.
    # pass 1: read class lists and fingerprints (cheap), decide what is worth timing
    entries = []
    for path in paths:
        entry = {"path": path, "academic": path in academic}
        try:
            model = load_model(path)
            if model.task != "detect":  # نقبل نماذج الكشف فقط.
                entry["error"] = "Not a detection model."
            else:
                entry["mapping"] = class_mapping(model.names)
                entry["parameters"] = sum(p.numel() for p in model.model.parameters())  # عدد معاملات النموذج (حجمه).
                if not entry["mapping"]:
                    entry["error"] = "No requested classes in weights."
            del model
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["sha256"] = file_sha256(path)
        entry["details"] = details.get(entry["sha256"], {})
        entry["modality"] = entry["details"].get("modality", "any")
        if "error" not in entry and entry["modality"] not in ("any", modality):
            entry["error"] = f"Trained for {entry['modality']} video; this video is {modality}."  # نموذج الحراري لا يُستخدم للفيديو العادي والعكس.
        entries.append(entry)
    validated_cover = [len(set(e["mapping"].values())) for e in entries
                       if "error" not in e and any((e["sha256"], s) in scores for s in POLICY["validation_sizes"])]
    best_cover = max(validated_cover, default=0)  # أكبر عدد فئات يغطيه نموذج له نتائج تحقق.

    # المرور الثاني: قياس زمن كل نموذج مناسب عند كل حجم صورة.
    profiles = []
    for e in entries:
        base = {"weights": str(e["path"]), "weights_sha256": e["sha256"], "modality": e["modality"]}
        if "error" in e:
            profiles.append({**base, "ok": False, "error": e["error"]})
            continue
        classes = sorted(set(e["mapping"].values()))
        if len(classes) < best_cover:  # نستبعد النموذج الذي يعرف فئات أقل من نموذج آخر موثّق.
            profiles.append({**base, "ok": False, "supported_classes": classes,
                             "error": f"Skipped: covers {len(classes)} classes; a validated {best_cover}-class model is available."})
            continue
        validated_sizes = [s for s in POLICY["validation_sizes"] if (e["sha256"], s) in scores]
        sizes = validated_sizes or [s for s in POLICY["sizes"] if s == 640 or video_long_edge >= s]  # نجرب الأحجام التي لها نتائج تحقق، وإلا الأحجام الافتراضية.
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
                    trial["recorded_selection_error"] = "No correct detections in labelled validation."  # نموذج دقته صفر لا يُختار.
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
                        times.append((time.perf_counter() - tick) * 1000)  # الزمن بالملي ثانية.
                    trial.update(ok=True, latency_ms=statistics.median(times))  # نأخذ الوسيط حتى لا تؤثر قراءة شاذة.
                    print(f"Calibrated {e['path'].name}, size {size}: {trial['latency_ms']:.1f} ms", flush=True)
                except Exception as exc:
                    trial.update(ok=False, error=f"{type(exc).__name__}: {exc}")
                profiles.append(trial)
        except Exception as exc:
            profiles.append({**base, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del model
            gc.collect()  # تحرير الذاكرة بعد كل نموذج.
            if device not in ("cpu", "mps"):
                import torch
                torch.cuda.empty_cache()
        _write(output / "calibration.json", profiles)
    _write(output / "calibration.json", profiles)
    return profiles


# تحفظ نتائج المعايرة في ملف JSON.
def _write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------
# Starting configuration
# ----------------------------------------------------------------------------------------------
# تُرجع التجارب الصالحة فقط (نجحت، ولها زمن صحيح، وتعرف فئة واحدة على الأقل).
def usable_profiles(profiles, recorded):
    good = [p for p in profiles if p.get("ok") and p.get("latency_ms", 0) > 0
            and math.isfinite(p["latency_ms"]) and p.get("supported_classes")]
    if recorded:
        good = [p for p in good if p.get("recorded_selection_error") is None]
    return good


# تختار الإعداد الذي يبدأ به التحليل (النموذج + حجم الصورة):
# 1) نبقي النماذج التي تغطي أكثر عدد من الفئات.
# 2) في البث: نختار أعلى دقة تحقق بعد خصم الإطارات التي سيتخطاها بسبب بطئه.
# 3) في الفيديو المحفوظ: نختار أعلى دقة تحقق.
# 4) إذا لم توجد نتائج تحقق: نختار حسب السرعة ووضوح الفيديو.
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
    supported = max(sorted(groups), key=lambda key: (len(key), len(groups[key])))  # مجموعة النماذج التي تعرف أكثر عدد من الفئات.
    comparable = groups[supported]  # never trade away supported classes for speed  لا نضحي بفئة مدعومة مقابل السرعة.
    target_fps = min(source_fps, POLICY["max_analysis_fps"])
    budget_ms = 1000 / target_fps  # الوقت المتاح لكل إطار حتى نلحق بالبث.
    feasible = [p for p in comparable if p["latency_ms"] * POLICY["timing_margin"] <= budget_ms]  # الإعدادات التي يكفي وقتها.
    eligible = comparable if recorded else feasible
    validated = [p for p in eligible if "validation_map50" in p]
    live_validated = [p for p in comparable if "validation_map50" in p] if not recorded else []
    if live_validated:
        def live_score(p):  # validated accuracy minus the frames this configuration would have to skip
            acc = p.get("validation_map50_95") or p["validation_map50"]
            return acc * skip_factor(frame_stride(source_fps, p["latency_ms"]))
        selected = max(live_validated, key=lambda p: (live_score(p), -p["latency_ms"]))  # عند التساوي نختار الأسرع.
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
        selected = min(comparable, key=lambda p: p["latency_ms"])  # لا يوجد إعداد يكفي وقته، فنختار الأسرع.
        reason = "No profile meets the timing budget; selected the fastest compatible profile."
    stride = 1 if recorded else frame_stride(source_fps, selected["latency_ms"])  # الفيديو المحفوظ يُحلل كل إطاراته.
    return dict(selected), stride, reason


# ----------------------------------------------------------------------------------------------
# Runtime adaptation
# ----------------------------------------------------------------------------------------------
# اسم مختصر للإعداد مثل halmstad_visible_yolo11n.pt@512، يُكتب في سجل القرارات.
def _key(p):
    return f"{Path(p['weights']).name}@{p['imgsz']}"


@dataclass
# السياسة التكيفية: تعمل أثناء التحليل وتغيّر الإعداد عند الحاجة، مثلاً:
# إذا صار الجهاز أبطأ تنتقل إلى حجم صورة أصغر، وإذا كانت الأجسام صغيرة تفضّل حجماً أكبر،
# وإذا كان المشهد مظلماً تشغّل تحسين التباين. كل قرار يُسجل في decisions.csv مع سببه.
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
        self.candidates = sorted(self.candidates, key=lambda p: p["latency_ms"])  # ترتيب الإعدادات من الأسرع إلى الأبطأ.
        self.idx = next((i for i, p in enumerate(self.candidates) if _key(p) == _key(self.start)), 0)  # رقم الإعداد الحالي في القائمة.
        self.validated = all("validation_map50" in p for p in self.candidates) and len(self.candidates) > 1  # التبديل يتم فقط إذا كانت كل الإعدادات لها نتائج تحقق.
        self.rate = RateController(self.source_fps, self.stride)
        self.budget_ms = (1000 / min(self.source_fps, POLICY["max_analysis_fps"]) / POLICY["timing_margin"]
                          if self.live else math.inf)
        self.clahe = False
        self.dwell = 0
        self.lat_ema = None  # متوسط متحرك لزمن الكشف المقاس.
        self.window = []
        self.small = deque(maxlen=60)  # نسبة الأجسام الصغيرة في آخر 60 إطاراً.
        self.conf = deque(maxlen=60)  # متوسط الثقة في آخر 60 إطاراً.
        self.low_conf_run = 0
        self.brightness = 128.0
        self.slow_ref = 1.0  # مقدار البطء عند آخر قرار، للمقارنة.

    @property
    def current(self):  # الإعداد المستخدم الآن.
        return self.candidates[self.idx]

    # قيمة الإعداد: دقة التحقق mAP50-95، وعند كثرة الأجسام الصغيرة يُخصم جزء من ضعف الإعداد معها.
    def utility(self, p, small_mode):
        """Validated mAP50-95. With mostly small objects, sizes that are weaker on small objects lose half of
        their small-object gap, so the small-object score breaks ties without replacing the main score."""
        base = float(p.get("validation_map50_95") or p.get("validation_map50") or 0.0)
        smalls = [c.get("validation_map_small") for c in self.candidates if c.get("validation_map_small") is not None]
        if small_mode and smalls and p.get("validation_map_small") is not None:
            base -= 0.5 * (max(smalls) - float(p["validation_map_small"]))
        return base

    # تُستدعى بعد كل إطار محلل: تسجل زمن الكشف وحجم الأجسام والثقة والسطوع.
    def observe(self, frame, latency_ms, tracks, brightness):
        self.brightness = brightness
        if latency_ms is not None:
            self.lat_ema = latency_ms if self.lat_ema is None else 0.8 * self.lat_ema + 0.2 * latency_ms  # متوسط متحرك: 80% للقيمة القديمة و20% للجديدة.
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
            self.small.append(float(np.mean([s < POLICY["small_object_px"] for s in sizes])))  # نسبة الأجسام الأصغر من 32 بكسل.
            self.conf.append(float(np.mean([t["score"] for t in seen])))
            self.low_conf_run = self.low_conf_run + 1 if self.conf[-1] < POLICY["low_confidence"] else 0  # عدد الإطارات المتتالية بثقة ضعيفة.

    # كم إطار يحتاج الإعداد أن يتخطى حتى يلحق بالبث على هذا الجهاز الآن (في الفيديو المحفوظ = 1).
    def needed_stride(self, p, slowdown):
        """Frames per analysis a configuration needs to keep up with a live source (1 for recorded video)."""
        if not self.live:
            return 1
        return max(1, math.ceil(p["latency_ms"] * slowdown / self.budget_ms))

    # تقييم الإعداد = دقته × نسبة الدقة الباقية بعد تخطي الإطارات.
    def score(self, p, slowdown, small_mode):
        """Validated accuracy, reduced by the measured relative loss for every frame it would have to skip."""
        return self.utility(p, small_mode) * skip_factor(self.needed_stride(p, slowdown))

    # تُستدعى قبل كل إطار محلل وتقرر: هل نبقى على الإعداد الحالي أم نبدّل؟ وهل نشغّل تحسين التباين؟
    def decide(self, frame):
        """Called before each analysed frame. Returns (profile, use_clahe)."""
        self.dwell += 1
        dark = self.enable_clahe and self.brightness < POLICY["dark_brightness"]  # المشهد مظلم إذا كان السطوع أقل من 70.
        if dark != self.clahe:
            self.clahe = dark
            self._log(frame, "clahe", "low light → contrast enhancement on" if dark else "light normal → enhancement off")
        if not self.validated:
            return self.current, self.clahe
        cur = self.current
        slowdown = float(np.clip((self.lat_ema / cur["latency_ms"]) if self.lat_ema else 1.0, 0.25, 10))  # مقدار بطء الجهاز الآن مقارنة بوقت المعايرة.
        small_mode = bool(self.small) and float(np.mean(self.small)) > POLICY["small_ratio"]  # أكثر من نصف الأجسام صغيرة.
        low_conf = self.low_conf_run >= POLICY["low_confidence_frames"]  # 15 إطاراً متتالياً بثقة ضعيفة.
        load_changed = (self.live and self.lat_ema is not None and
                        max(slowdown / self.slow_ref, self.slow_ref / slowdown) >= POLICY["load_change"])
        if not (self.dwell >= POLICY["dwell_frames"] or load_changed or low_conf):  # يثبت 30 إطارًا قبل أي تبديل حتى لا يتذبذب.
            return cur, self.clahe
        # live: every configuration is scored with the frame skipping it would need on this computer right now
        scores = [self.score(p, slowdown, small_mode) - (0.05 if low_conf and i == self.idx else 0.0)
                  for i, p in enumerate(self.candidates)]
        best = int(np.argmax(scores))  # الإعداد صاحب أعلى تقييم.
        if best != self.idx and (scores[best] > scores[self.idx] + 0.005 or low_conf):  # نبدّل فقط إذا كان الفرق واضحاً.
            reason = ("latency over budget" if load_changed and slowdown > self.slow_ref else
                      "device faster again" if load_changed else "low confidence" if low_conf else
                      "small objects" if small_mode else "higher validated accuracy fits")
            self._log(frame, "model", reason, previous=_key(cur), selected=_key(self.candidates[best]),
                      slowdown=round(slowdown, 2), small_mode=small_mode,
                      needed_stride=self.needed_stride(self.candidates[best], slowdown))
            self.idx = best  # تنفيذ التبديل.
        self.slow_ref = slowdown
        self.dwell = 0
        self.low_conf_run = 0 if low_conf else self.low_conf_run
        return self.current, self.clahe

    # تسجل القرار: رقم الإطار، ونوع القرار، وسببه، والإعداد الجديد، وزمن الكشف.
    def _log(self, frame, kind, reason, **extra):
        self.decisions.append({"frame": frame, "kind": kind, "reason": reason, "config": _key(self.current),
                               "stride": self.stride, "clahe": self.clahe,
                               "latency_ema_ms": round(self.lat_ema or 0.0, 2), **extra})
