# How the automation works

The input is the UAV video. Every step is decided by the system from measurements, and every decision is
written to `decisions.csv` with its reason. The Admin only views the results.

## 1. Before processing (once per session)

| Step | What is measured | Decision | Code |
| --- | --- | --- | --- |
| Sample frames | 3 frames at 10 %, 50 % and 90 % of the video (first 3 frames of a live stream) | — | `video.sample_video` |
| Image quality | brightness, contrast, sharpness | marks low-visibility video | `video.frame_quality` |
| Video type | mean colour saturation (thermal video is grey: saturation 0) | visible or infrared models only | `automation.detect_modality` |
| Model discovery | every `weights/yolov8*.pt`, `yolo11*.pt`, `yolo26*.pt`, `rtdetr*.pt` and `weights/academic/*.pt` | class list and SHA-256 of each file | `automation.calibrate_models` |
| Validation match | `docs/validation_profiles.json`, keyed by the weights' SHA-256 and input size | a result counts only for that exact file and size | `automation.validation_profiles` |
| Calibration | detector time on this device, 6 frames per (weights, size), after a warm-up | — | `automation.calibrate_models` |
| Starting configuration | class coverage first; recorded video: highest validated mAP50; live: validated accuracy × (1 − 0.03 × frames it would have to skip), using its measured speed | starting weights and size | `automation.select_profile` |

Models that cover fewer classes than an available validated model are not timed (they could never be
chosen). A model trained for infrared video is never used on visible video, and the reverse.

## 2. While processing (every analysed frame)

`automation.AdaptivePolicy` holds the calibrated configurations of the chosen model family and switches
between them. In live mode every configuration is scored as *validated mAP50-95 × (1 − 0.03 × (frames it would have to
skip − 1))*, using its calibrated time and the slowdown measured right now. The 0.03 is measured, not
guessed: on 11 validation videos the tracker kept accuracy so well between analysed frames that each skipped
frame cost 2.9 % of F1 on average (`tools/calibrate_stride_penalty.py`, `docs/stride_penalty.json`). So the
system keeps an accurate size and analyses fewer frames when that is the better trade, and moves to a faster
size when it is not. When most objects are small, sizes that are weaker on small objects lose half of their
small-object gap.
It waits 30 analysed frames between switches (no flickering), except when the measured speed changes by 30 %
or more, or confidence stays low.

| Trigger | Measured input | Action |
| --- | --- | --- |
| Device slower or faster than before | running average of detector time ÷ calibrated time | re-scores all configurations at once (live mode) |
| Every 30 analysed frames | the same ratio | best score; a switch needs a clear gain |
| Small objects | share of tracked objects under 32 px | configuration with the best validated accuracy on small objects |
| Low confidence | mean track confidence under 0.35 for 15 frames | tries another validated configuration |
| Low light | frame brightness under 70 | contrast enhancement (CLAHE) on; off again when light returns |
| Frame budget (live replay) | median detector time over 20 frames | frame stride: analyse 1 of every N frames; tracks are predicted in between |

Recorded videos are analysed frame by frame, so only accuracy decides there. A live stream always takes the
newest frame; frames that arrive while the detector is busy are counted as dropped.

## 3. Detection and tracking

* **Detector** (`detection.Detector`): Ultralytics YOLO / RT-DETR weights; model class names are mapped to
  airplane, helicopter, drone, bird; class-agnostic NMS, so one object gets one box; optional CLAHE and
  SAHI-style tiling for tiny targets.
* **Tracker** (`tracking.Tracker`): constant-velocity Kalman filter and two-stage association
  (confident detections first, then weak detections rescue existing tracks, as in ByteTrack). Duplicate
  tracks on one object are merged, and a predicted "ghost" box is hidden while a measured track covers it.

## 4. Output of every run

| File | Content |
| --- | --- |
| `annotated.mp4` | video with boxes, class, confidence and track ID, status bar on top |
| `detections.csv` | one row per shown box: frame, time, class, confidence, track ID, predicted flag, box |
| `frames.csv` | per frame: analysed or not, stride, configuration, CLAHE, detector time, frame time |
| `decisions.csv` | every automatic decision and its reason |
| `calibration.json` | every model and size tried on this device, with its time and validation facts |
| `decision.json` | starting configuration, reason, video type, supported classes |
| `summary.json` | counts, speed, configuration usage, decisions, and accuracy when labels exist |
| `accuracy.json` | precision, recall, F1, mAP50, mAP50-95, accuracy by object size (only with labels) |

## 5. Scoring a run

When a Halmstad label file (`<video>_LABELS.mat`) sits next to the video, or `--labels` names one, every
frame is scored against it with `evaluation.py` (the same evaluator the lab uses).

## 6. What is not automated

Training is offline (`lab/uav_lab.py`). The weights never change while the system runs.
