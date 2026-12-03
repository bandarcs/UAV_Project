# Code structure

The project was developed in three versions; this is the structure of the final version.

| Path | Purpose |
| --- | --- |
| `uav_project.py` | Menu and command line: `analyse`, `live`, `periodic`, `stream` |
| `run.bat` / `run.sh` | Launchers for Windows / macOS and Linux |
| `uav/config.py` | Classes, aliases, policy constants, paths |
| `uav/video.py` | Video files, live streams (`LiveStream`), clips, drawing, Admin monitor window |
| `uav/detection.py` | Detector: class mapping, class-agnostic NMS, CLAHE, tiling, CUDA → MPS → CPU |
| `uav/tracking.py` | Kalman filter + two-stage association, duplicate merge, ghost suppression |
| `uav/automation.py` | Calibration, validation matching, video-type detection, `select_profile`, `RateController`, `AdaptivePolicy` |
| `uav/pipeline.py` | The processing loop and automatic scoring |
| `uav/sessions.py` | Recorded analysis, simulated link loss, clips, live stream sessions |
| `uav/evaluation.py` | COCO-style metrics (101-point AP), counts at the operating point |
| `uav/datasets.py` | Halmstad MATLAB label reader |
| `lab/uav_lab.py` | Offline: convert, clean, leakage-safe split, train, evaluate, write validation profiles |
| `tools/` | Dataset checking (`prepare_dataset.py`), training and model comparison scripts, `automation_experiment.py` (fixed vs automatic), `calibrate_stride_penalty.py` (cost of skipped frames, measured on validation videos), `draw_diagrams.py` |
| `tests/` | 42 unit tests: policy, scheduler, data preparation, tracker, evaluator, video type, validation file |
| `weights/` | COCO baselines (`yolov8n/s/m/x`, `yolo26n`) and trained models in `weights/academic/` |
| `docs/` | This documentation, `validation_profiles.json`, diagrams in `docs/figures/` |

## Problems fixed during development

| Problem | Fix |
| --- | --- |
| Version 1 had no model for drones and helicopters | trained 4-class YOLO11n models in `weights/academic/` |
| `validation_profiles.json` fingerprints matched no weights file | regenerated from the shipped weights; checked by a unit test |
| Only `yolov8*.pt` files were discovered | YOLOv8, YOLO11 and YOLO26 file patterns |
| Calibration and runtime measured different things | both measure the detector call only; frame time is logged separately |
| Stride changes produced irregular gaps (`index % step`) | counter reset after every analysed frame |
| No Apple-Silicon GPU support | CUDA → MPS → CPU |
| Two tracks on one airplane (39 ID switches in one video) | class-agnostic NMS, duplicate merge, ghost suppression |
| 101-point AP gave 0.990 for a perfect detection | exact COCO interpolation; found by a new unit test |
| Grey-sky visible video was taken for infrared | threshold set from 120 measured clips (thermal = saturation 0) |
| The monitor window crashed headless servers | display check before opening the window |
| Windows-only launcher | `run.sh` for macOS and Linux |
| Live selection fell back to the fastest size whenever nothing fitted the budget (the airplane test video was then labelled helicopter at 416 px) | live choice scores accuracy against the frame skipping each size needs |
| The program could crash on exit after a stream ended (reader thread still inside OpenCV) | bounded open/read timeouts; the reader thread releases its own capture; `close()` waits for it |
| Stream FPS counted the final wait for frames | FPS measured up to the last processed frame |
| The fixed baseline in live replay fell behind real time | fixed baselines also skip frames to keep up; only the model, size and CLAHE stay fixed |
