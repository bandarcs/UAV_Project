"""UAV Project: real-time airborne object detection and tracking from UAV video.

Modules
  config      classes, policy constants, paths
  video       file / live-stream input, clips, drawing, Admin monitor window
  detection   YOLO / RT-DETR wrapper mapped to airplane, helicopter, drone, bird
  tracking    Kalman filter + two-stage (ByteTrack-style) association
  automation  calibration, validation matching, modality detection, runtime adaptive policy
  pipeline    the processing loop and automatic scoring against labels
  sessions    recorded / simulated link loss / clips / live stream modes
  evaluation  COCO-style metrics shared by runtime, lab and tests
  datasets    Halmstad MATLAB label reader
"""
