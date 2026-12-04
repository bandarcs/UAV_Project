# Results

All numbers were measured by the code in this repository on a 2-core virtual CPU without a GPU (cloud container). Test images and test videos come from scenes that were never used for training or model selection.

## Training runs

| Run | Data | Start | Image size | Epochs | Training time | Val mAP50 | Val mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | Halmstad visible | COCO, 10 layers frozen | 512 | 6 | 39 min | 0.707 | 0.334 |
| H3 | Halmstad visible | H1, all layers | 512 | 6 | 57 min | 0.757 | 0.359 |
| H2 | Halmstad infrared | COCO | 320 | 10 | 50 min | 0.711 | 0.331 |

The shipped visible model is **H3**, chosen on the validation split with the runtime detector settings at 512 px (mAP50 H1 0.648 vs H3 0.675; mAP50-95 H1 0.268 vs H3 0.296).

## Validation profiles used by the Model Manager

| Model | Size | mAP50 | mAP50-95 | small-object mAP50 |
| --- | --- | --- | --- | --- |
| halmstad_visible_yolo11n.pt | 416 | 0.625 | 0.260 | 0.652 |
| halmstad_visible_yolo11n.pt | 512 | 0.675 | 0.296 | 0.622 |
| halmstad_visible_yolo11n.pt | 640 | 0.696 | 0.324 | 0.652 |
| halmstad_infrared_yolo11n.pt | 256 | 0.511 | 0.168 | 0.498 |
| halmstad_infrared_yolo11n.pt | 320 | 0.571 | 0.224 | 0.574 |
| halmstad_infrared_yolo11n.pt | 416 | 0.751 | 0.370 | 0.778 |

## Test images

P, R and F1 at the confidence that maximises F1; class-agnostic NMS at IoU 0.5, as in the running system.

| Model | Test data | P | R | F1 | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| visible model (shipped) | halmstad_v @ 512 | 0.880 | 0.799 | 0.837 | 0.793 | 0.364 |
| H1 visible | halmstad_v @ 512 | 0.813 | 0.785 | 0.799 | 0.752 | 0.348 |
| infrared model | halmstad_ir @ 320 | 0.715 | 0.715 | 0.715 | 0.593 | 0.237 |
| visible model | halmstad_ir @ 320 | 0.242 | 0.103 | 0.144 | 0.023 | 0.007 |
| infrared model | halmstad_v @ 512 | 0.332 | 0.116 | 0.172 | 0.064 | 0.022 |
| YOLO11n COCO | halmstad_v @ 640 | 0.127 | 0.098 | 0.111 | 0.083 | 0.033 |
| YOLO11n COCO | halmstad_ir @ 320 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| YOLOv8n COCO (version 1) | halmstad_v @ 640 | 0.179 | 0.088 | 0.118 | 0.095 | 0.034 |

## Test videos (every frame scored)

P, R and F1 at confidence 0.25. Visible videos at 640 px, infrared videos at 416 px (the sizes the Model Manager picks from the validation profiles).

| Video | Frames | Version 1 F1 | Version 2 F1 | Final P | Final R | Final F1 | Final mAP50 | FPS (CPU) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V_AIRPLANE_003 | 327 | 0.295 | 0.796 | 0.982 | 0.979 | 0.980 | 0.970 | 12.5 |
| V_HELICOPTER_022 | 303 | 0.000 | 0.799 | 0.822 | 0.901 | 0.860 | 0.881 | 13.0 |
| V_DRONE_026 | 311 | 0.000 | 0.877 | 1.000 | 0.826 | 0.905 | 0.832 | 13.7 |
| V_BIRD_001 | 305 | 0.000 | 0.000 | 0.205 | 0.102 | 0.136 | 0.106 | 14.2 |
| IR_AIRPLANE_026 | 315 | no model | not run | 0.997 | 0.994 | 0.995 | 0.989 | 28.0 |
| IR_HELICOPTER_033 | 301 | no model | not run | 0.754 | 0.744 | 0.749 | 0.574 | 28.3 |
| IR_DRONE_110 | 329 | no model | not run | 1.000 | 0.997 | 0.998 | 0.990 | 29.0 |
| IR_BIRD_016 | 323 | no model | not run | 0.931 | 0.920 | 0.925 | 0.858 | 26.9 |

Mean F1: visible 0.720, infrared 0.917. Scored with the tracker that gives a returning object its old ID (December 2026); before that change the helicopter video gave P 0.832 and F1 0.865.

## Automatic versus fixed configuration (real-speed replay at 30 FPS, mean of 3 visible videos)

Run with `python tools/automation_experiment.py --videos V_AIRPLANE_003.mp4 V_HELICOPTER_022.mp4 V_DRONE_026.mp4`. "Constrained" makes every detector call 3 times slower; "low light" darkens every frame.

| Condition | Mode | Frames analysed | F1 | mAP50 | Processing FPS |
| --- | --- | --- | --- | --- | --- |
| normal | automatic | 28% | 0.906 | 0.894 | 37.2 |
| normal | fixed_640 | 30% | 0.907 | 0.894 | 39.9 |
| normal | fixed_416 | 48% | 0.569 | 0.506 | 43.1 |
| constrained | automatic | 16% | 0.726 | 0.726 | 27.9 |
| constrained | fixed_640 | 15% | 0.860 | 0.843 | 26.8 |
| constrained | fixed_416 | 25% | 0.565 | 0.495 | 30.1 |
| low_light | automatic | 28% | 0.591 | 0.548 | 38.9 |
| low_light | fixed_640 | 29% | 0.597 | 0.541 | 39.1 |
| low_light | fixed_416 | 50% | 0.486 | 0.421 | 44.6 |

Under the constrained device the automatic mode moved the airplane video to 512 px, where the model labels the airplane as a helicopter (F1 0.464 on that video), so fixed 640 px was better. On the helicopter video 416 px was better than 640 px (0.964 vs 0.852) although 640 px is better on the validation split as a whole.

## Tests on datasets not used to build the model

| Dataset | Model (file) | Images | mAP50 | F1 at 0.25 |
| --- | --- | --- | --- | --- |
| dronenet | H4 | 266 | 0.963 | 0.928 |
| dronenet | halmstad_visible_yolo11n_H3 | 266 | 0.010 | 0.004 |
| voc | H4 | 486 | 0.014 | 0.014 |
| voc | halmstad_visible_yolo11n_H3 | 486 | 0.019 | 0.032 |
| voc | yolo11n | 486 | 0.886 | 0.832 |

Run with `python tools/cross_dataset_eval.py dronenet|voc --root <dataset folder> [--weights <model>]`.

H4 = H3 trained further on Halmstad visible + DroneNet train for 3 epochs (57 min on the same CPU).

## Known limits

- Birds in visible video are often only a few pixels wide and are confused with drones.
- Below 640 px the visible model can label an airplane as a helicopter; under heavy load the Model Manager can still move to such a size, because it chooses by overall validation accuracy, not per class.
- All training was done on a CPU, so the models are small (YOLO11n) and trained for few epochs.
- All tests use recorded Halmstad video filmed from the ground. Live video from the aircraft is planned for the second phase.
