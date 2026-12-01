"""Shared settings: target classes, policy constants, paths and dataset references."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Unified label space. The order is the class id used inside the system and in the trained models.
CLASSES = ["airplane", "helicopter", "drone", "bird"]
CLASS_ID = {name: index for index, name in enumerate(CLASSES)}

# تربط هذه القائمة أسماء النماذج المختلفة باسم موحّد. مثال ذلك تخزين aeroplane باسم airplane في النتائج.
TARGET_ALIASES = {
    "airplane": {"airplane", "aeroplane", "aircraft", "plane"},
    "helicopter": {"helicopter", "chopper"},
    "drone": {"drone", "uav", "quadcopter", "quadrotor"},
    "bird": {"bird"},
}

POLICY = {
    "version": "adaptive-policy-v6",
    "max_analysis_fps": 30,
    "confidence": 0.25,
    "nms_iou": 0.5,
    "class_agnostic_nms": True,       # one object = one box, even if two classes score on it
    "sample_fractions": [0.1, 0.5, 0.9],
    "sizes": [640, 960, 1280],        # sizes tried for models that have no labelled validation
    "validation_sizes": [256, 320, 416, 512, 640, 960, 1280],
    "timing_margin": 1.25,
    "schedule_window": 20,
    "output_long_edge": 1280,
    "dwell_frames": 30,               # analysed frames to stay on a configuration (hysteresis)
    "stride_penalty": 0.03,           # relative accuracy lost per skipped frame: 0.029 measured on 11 validation
                                      # videos (docs/stride_penalty.json, tools/calibrate_stride_penalty.py)
    "load_change": 1.3,               # re-decide at once when the measured slowdown changes by this factor
    "small_object_px": 32,
    "small_ratio": 0.5,
    "low_confidence": 0.35,
    "low_confidence_frames": 15,
    "dark_brightness": 70,
    "infrared_saturation": 2.0,       # grey-scale thermal video has saturation 0; the greyest visible
                                      # Halmstad clip (overcast sky) still has 8.6 (60 + 60 clips measured)
}

COLORS = {  # BGR, one strong colour per class on the annotated video (readable on sky and on thermal images)
    "airplane": (255, 144, 30),    # blue
    "helicopter": (0, 170, 255),   # orange
    "drone": (80, 40, 235),        # red
    "bird": (90, 200, 40),         # green
}

DEMO = ROOT / "datasets" / "Halmstad" / "reference_samples" / "V_AIRPLANE_001.mp4"
DATASET_COMMIT = "442d0c6750708cc221636f7a1fd31cbd8cb0aeb8"
DATASET = "https://github.com/DroneDetectionThesis/Drone-detection-dataset"
CLIP_SOURCE = f"{DATASET}/blob/{DATASET_COMMIT}/Data/Video_V"
DEMO_URL = f"{CLIP_SOURCE}/{DEMO.name}"
PAPER = "https://doi.org/10.1016/j.dib.2021.107521"
REFERENCE_CLIPS = {
    "V_AIRPLANE_001.mp4": (213050, "6bb61e33c12f48a19dcfb77293ac000626c18a18326957ead37101d31c91a143"),
    "V_BIRD_001.mp4": (331120, "062059c958360e552fa475f73ad32431441abc3970939e6a12f464a76d1095bf"),
    "V_DRONE_001.mp4": (144518, "9db5a800377c01db8369dfba808d400ca52cd393e0a32850e1d20a4861eaecbe"),
    "V_HELICOPTER_001.mp4": (351761, "027e197f3c7872b495163bd30eb39c7b8fef4c4aef15cee01f170da46825046c"),
}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
WEIGHT_PATTERNS = ("yolov8*.pt", "yolo11*.pt", "yolo26*.pt", "rtdetr*.pt")
