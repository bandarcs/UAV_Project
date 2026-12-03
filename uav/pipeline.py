# ملف خط المعالجة: قلب النظام. يمر كل إطار بالخطوات التالية بالترتيب:
# استقبال الفيديو ← فحصه ← اختيار النموذج ← الكشف ← التتبع ← الحفظ ← (حساب الدقة إذا وُجدت ملصقات).
"""The automated processing loop: receive → analyse → select → detect → track → record → (score)."""

from __future__ import annotations

import csv
import hashlib
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .automation import (AdaptivePolicy, calibrate_models, detect_modality, frame_stride, select_profile,
                         usable_profiles)
from .config import CLASSES, POLICY, TARGET_ALIASES
from .datasets import find_labels, load_ground_truth
from .detection import Detector, load_model, select_device, sync_device
from .evaluation import counts_at_threshold, evaluate_by_size, evaluate_detections
from .tracking import Tracker
from .video import (Monitor, VideoInfo, annotate_frame, brightness, frame_quality, read_frames, sample_video,
                    summarise_quality, video_capture, write_json)

PACKAGE = Path(__file__).resolve().parent


# بصمة لكود النظام كله، تُكتب في summary.json حتى نعرف أي نسخة من الكود أنتجت النتيجة.
def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


# الدالة الرئيسية التي تحلل فيديو محفوظاً أو بثاً مباشراً من البداية إلى النهاية.
# الخيارات fixed وslowdown وframe_transform وprofiles تُستخدم فقط في تجارب المقارنة، لا في التشغيل العادي.
def run(video, output: Path, project_root: Path, *, frame_source=read_frames, calibration_end=None,
        rate_limited=False, stream=None, show=False, labels=None, device="auto",
        fixed=None, slowdown=1.0, frame_transform=None, profiles=None):
    """video: a recorded file (or the stream description when `stream` is a LiveStream).

    Experiment hooks (tools/automation_experiment.py), never used in normal operation:
      fixed           (weights file name, imgsz): no model or size switching and no CLAHE; in live replay
                      it still skips frames to keep up, like any real-time system
      slowdown        >1 simulates a slower device: the detector call is followed by a real sleep
      frame_transform function(frame) -> frame, e.g. darkening for a low-light test
      profiles        reuse a calibration from an earlier run on the same device
    """
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)  # مجلد جديد لكل تشغيل حتى لا تُكتب نتيجة فوق أخرى.
    live = bool(rate_limited or stream is not None)  # هل نعمل في الزمن الحقيقي (بث أو محاكاة بث)؟
    status = {"status": "initialising", "source": str(video), "policy": POLICY, "code_sha256": code_fingerprint(),
              "purpose": "Airborne object detection and tracking", "accuracy_evaluated": False,
              "frame_policy": "live_stream_latest_frame" if stream is not None else
              "adaptive_replay" if rate_limited else "all_recorded_frames"}
    status_path = output / "summary.json"  # ملف الملخص الذي يُحدّث في كل مرحلة.
    write_json(status_path, status)
    capture = writer = frame_iterator = None
    monitor = Monitor(show)  # نافذة العرض للأدمن (إذا طُلبت).
    counts = {"decoded_frames": 0, "analysed_frames": 0, "skipped_frames": 0, "written_frames": 0,
              "detection_rows": 0}
    try:
        # 1. receive + 2. analyse the input
        if stream is None:  # فيديو محفوظ: نقرأ معلوماته ونأخذ منه ثلاث عيّنات.
            with video_capture(video) as sample_capture:
                info = VideoInfo.from_capture(sample_capture)
                if min(info.width, info.height) < 2:
                    raise ValueError("Video width and height must each be at least two pixels.")
                samples, positions, quality = sample_video(sample_capture, info.frames, calibration_end)
            fps, total, width, height = info.fps, info.frames, info.width, info.height
        else:
            samples = [f for f in (stream.read() for _ in range(3)) if f is not None]  # بث مباشر: أول ثلاثة إطارات هي العيّنات.
            if not samples:
                raise ValueError("The live source sent no frames.")
            positions, quality = [0, 1, 2], summarise_quality([frame_quality(f) for f in samples])
            fps, total = stream.fps, None
            height, width = samples[0].shape[:2]
        modality = detect_modality(samples)  # يعرف البرنامج بنفسه هل الفيديو كاميرا عادية أو أشعة تحت الحمراء.
        status.update(calibration_sample_frames=positions, image_quality=quality, modality=modality,
                      source_properties={"width": width, "height": height, "fps": fps, "reported_frames": total})
        device = select_device(device)  # اختيار كرت الشاشة أو المعالج.
        status["device"] = str(device)

        # 3. measure every model on this device, 4. choose the starting configuration
        # يقيس سرعة كل نموذج على هذا الجهاز ويربطه بنتيجة التحقق المسجّلة لملفه نفسه (بصمة SHA-256).
        if profiles is None:
            profiles = calibrate_models(project_root, output, samples, max(width, height), device, modality["modality"])
        else:
            write_json(output / "calibration.json", profiles)
        start, stride, reason = select_profile(profiles, fps, quality["low_visibility_heuristic"], recorded=not live)  # اختيار إعداد البداية مع سبب الاختيار.
        if fixed is not None:  # تجربة المقارنة: إعداد ثابت بدون تبديل.
            match = [p for p in profiles if p.get("ok") and Path(p["weights"]).name == fixed[0] and p["imgsz"] == fixed[1]]
            if not match:
                raise ValueError(f"Fixed configuration {fixed} was not calibrated.")
            start, reason = match[0], "Fixed configuration (experiment baseline)."
        group = tuple(sorted(start["supported_classes"]))
        candidates = ([start] if fixed is not None else  # الإعدادات التي يمكن التبديل بينها أثناء التشغيل.
                      [p for p in usable_profiles(profiles, recorded=not live)
                       if tuple(sorted(p["supported_classes"])) == group])
        # مدير النماذج أثناء التشغيل: يبدّل النموذج وحجم الصورة والتخطي وتحسين التباين حسب القياسات.
        if fixed is not None and live:
            stride = frame_stride(fps, start["latency_ms"])  # a fixed baseline must also keep up with a live source
        policy = AdaptivePolicy(candidates, start, fps, live=live,
                                stride=1 if stream is not None else stride,
                                manage_stride=stream is None, enable_clahe=fixed is None)
        missing = sorted(set(TARGET_ALIASES) - set(group))  # الفئات التي لا يعرفها النموذج المختار (إن وجدت).
        status.update(selection=start, selection_reason=reason, experiment=dict(fixed=fixed, slowdown=slowdown,
                      frame_transform=getattr(frame_transform, "__name__", None)), supported_classes=list(group),
                      unsupported_classes=missing, class_coverage_complete=not missing, initial_stride=stride,
                      runtime_candidates=[f"{Path(p['weights']).name}@{p['imgsz']}" for p in policy.candidates],
                      adaptive_switching=policy.validated, calibration_seconds=time.perf_counter() - started)
        write_json(output / "decision.json", status)  # حفظ قرار البداية وكل أسبابه.
        print(f"Video type: {modality['modality']}. Starting with {Path(start['weights']).name} at {start['imgsz']} px"
              f"{'' if not missing else ' (missing: ' + ', '.join(missing) + ')'}", flush=True)

        models, detectors = {}, {}

        # تعطي الكاشف الخاص بإعداد معيّن. كل نموذج يُحمّل مرة واحدة ويُحفظ،
        # فيكون التبديل بين الإعدادات أثناء التشغيل سريعاً.
        def detector_for(profile):
            key = (profile["weights"], profile["imgsz"])
            if key not in detectors:
                if profile["weights"] not in models:
                    models[profile["weights"]] = load_model(profile["weights"])
                detectors[key] = Detector(profile["weights"], profile["imgsz"], device, model=models[profile["weights"]])
                detectors[key].predict(samples[0])  # warm-up: a later switch costs one inference, not a load
            return detectors[key]

        for p in policy.candidates:  # تجهيز كل الكواشف قبل البدء.
            detector_for(p)

        # output files
        scale = min(1.0, POLICY["output_long_edge"] / max(width, height))  # تصغير الفيديو الناتج إذا كان أكبر من 1280 بكسل.
        out_size = tuple(max(2, int(d * scale) // 2 * 2) for d in (width, height))
        writer = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)  # الفيديو الناتج مع المربعات.
        if not writer.isOpened():
            raise ValueError("Could not create output video.")
        class_warning = "" if not missing else "Limited classes: " + ", ".join(group)
        tracker = Tracker()  # متتبّع جديد لهذا الفيديو.
        preds, usage, frame_ms_all = {}, Counter(), []
        processing_started = last_frame_done = time.perf_counter()
        if stream is None:
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                raise ValueError("Could not reopen source after calibration.")
            frame_iterator = iter(frame_source(capture))  # مصدر الإطارات للفيديو المحفوظ.
        else:
            frame_iterator = iter(stream.frames())  # مصدر الإطارات للبث المباشر.
        stopped_by_admin = False
        with ((output / "detections.csv").open("w", newline="", encoding="utf-8") as det_file,
              (output / "frames.csv").open("w", newline="", encoding="utf-8") as frame_file):
            det_table, frame_table = csv.writer(det_file), csv.writer(frame_file)  # detections.csv لكل جسم، وframes.csv لكل إطار.
            det_table.writerow(["frame", "time_seconds", "class", "confidence", "track_id", "predicted",
                                "x1", "y1", "x2", "y2"])
            frame_table.writerow(["frame", "analysed", "stride", "config", "clahe", "detections", "tracks",
                                  "detector_ms", "frame_ms"])
            since_analysis = None
            for index, frame in enumerate(frame_iterator):  # الحلقة الرئيسية: إطار بعد إطار.
                if frame is None or not frame.size:
                    raise ValueError("An empty decoded frame was encountered.")
                if frame_transform is not None:
                    frame = frame_transform(frame)
                tick_frame = time.perf_counter()
                counts["decoded_frames"] += 1
                analysed = since_analysis is None or since_analysis + 1 >= policy.stride or not live  # هل نحلل هذا الإطار أم نتخطاه؟
                detector_ms, n_det = None, 0
                if analysed:                                                    # 5. detect
                    profile, clahe = policy.decide(index)  # قرار هذا الإطار: أي نموذج وأي حجم، وهل نحسّن الإضاءة.
                    det = detector_for(profile)
                    sync_device(device)
                    tick = time.perf_counter()
                    boxes, scores, classes = det.predict(frame, clahe=clahe)  # تشغيل الكاشف على الإطار.
                    sync_device(device)
                    if slowdown > 1:
                        time.sleep((time.perf_counter() - tick) * (slowdown - 1))  # محاكاة جهاز أبطأ (للتجارب فقط).
                    detector_ms = (time.perf_counter() - tick) * 1000  # زمن الكشف بالملي ثانية.
                    n_det = len(boxes)
                    tracks = tracker.update(boxes, scores, classes)            # 6. track  يعطي كل جسم رقم تتبّع ثابت.
                    counts["analysed_frames"] += 1
                    since_analysis = 0
                    config = f"{Path(profile['weights']).name}@{profile['imgsz']}"
                else:
                    tracks = tracker.predict_only()  # إطار متخطّى: يتوقع مكان الأجسام بمرشح كالمان بدون كشف.
                    counts["skipped_frames"] += 1
                    since_analysis += 1
                    config = f"{Path(policy.current['weights']).name}@{policy.current['imgsz']}"
                    clahe = policy.clahe
                policy.observe(index, detector_ms, tracks, brightness(frame))  # 7. self-monitor  الزمن والحجم والثقة والإضاءة.
                usage[config + ("+clahe" if clahe else "")] += 1  # عدد الإطارات لكل إعداد، لملخص التشغيل.
                t_sec = index / fps
                for t in tracks:                                                # 8. record
                    det_table.writerow([index, round(t_sec, 4), CLASSES[t["cls"]], round(float(t["score"]), 4),
                                        t["id"], int(t["predicted"]), *[round(float(v), 1) for v in t["box"]]])
                counts["detection_rows"] += len(tracks)
                preds[index] = (np.array([t["box"] for t in tracks], np.float32).reshape(-1, 4),  # حفظ النتائج لحساب الدقة لاحقاً.
                                np.array([t["cls"] for t in tracks], int),
                                np.array([t["score"] for t in tracks], np.float32))
                fps_now = 1000 / np.mean(frame_ms_all[-20:]) if frame_ms_all else 0.0
                hud = (f"{config}{' +CLAHE' if clahe else ''} | {modality['modality']} | "
                       f"stride {policy.stride} | {fps_now:.1f} FPS | tracks {len(tracks)}")
                image = annotate_frame(frame, out_size, tracks, hud, analysed, class_warning)  # رسم المربعات وشريط الحالة.
                writer.write(image)  # كتابة الإطار في الفيديو الناتج.
                counts["written_frames"] += 1
                frame_ms = (time.perf_counter() - tick_frame) * 1000
                frame_ms_all.append(frame_ms)
                last_frame_done = time.perf_counter()
                frame_table.writerow([index, int(analysed), policy.stride, config, int(clahe), n_det, len(tracks),
                                      round(detector_ms, 2) if detector_ms else "", round(frame_ms, 2)])
                if not monitor.show(image):  # نافذة المراقبة للـ Admin: Q يوقف، والمسافة توقف مؤقتًا.
                    stopped_by_admin = True
                    break
                if counts["decoded_frames"] % 100 == 0:
                    print(f"Processed {counts['decoded_frames']}" + (f"/{total}" if total else "") + " frames",
                          flush=True)
        if counts["written_frames"] == 0:
            raise ValueError("No video frames were written. Check that the input video can be decoded.")
        # up to the last processed frame: a stream's final wait for more frames is not processing time
        elapsed = last_frame_done - processing_started  # زمن المعالجة الفعلي.
        with (output / "decisions.csv").open("w", newline="", encoding="utf-8") as f:  # سجل كل قرارات مدير النماذج وأسبابها.
            table = csv.writer(f)
            table.writerow(["frame", "kind", "reason", "config", "stride", "clahe", "latency_ema_ms"])
            table.writerow([0, "start", reason, f"{Path(start['weights']).name}@{start['imgsz']}", policy.stride, 0, ""])
            for d in policy.decisions:
                table.writerow([d["frame"], d["kind"], d["reason"], d.get("selected", d["config"]), d["stride"],
                                int(d["clahe"]), d["latency_ema_ms"]])
        done = stopped_by_admin or total is None or counts["decoded_frames"] >= total  # هل قُرئت كل إطارات الفيديو؟
        status.update(status="stopped_by_admin" if stopped_by_admin else
                      "completed" if done else "completed_with_decode_warning",
                      **counts, processing_seconds=elapsed,
                      end_to_end_processing_fps=counts["decoded_frames"] / elapsed,
                      analysed_frames_per_second=counts["analysed_frames"] / elapsed,
                      tracks_created=tracker.total_created, duplicate_tracks_merged=tracker.merged_duplicates,
                      config_usage=dict(usage), runtime_decisions=len(policy.decisions),
                      final_stride=policy.stride, output_video_size=list(out_size),
                      monitor_error=monitor.error, total_seconds=time.perf_counter() - started)
        if stream is not None:
            status.update(dropped_frames=stream.dropped, reconnects=stream.reconnects, link_events=stream.events)  # إحصائيات البث: الإطارات المهملة وإعادة الاتصال.
        # 9. score against labels when they exist (Halmstad *_LABELS.mat next to the video, or --labels)
        label_path = Path(labels) if labels else (find_labels(Path(video)) if stream is None else None)
        if label_path is not None:  # إذا وُجد ملف ملصقات بجانب الفيديو تُحسب الدقة تلقائيًا.
            status.update(evaluate_run(preds, load_ground_truth(label_path), label_path, output))
        write_json(status_path, status)
        return status
    except BaseException as exc:  # عند أي خطأ أو إيقاف يُحفظ السبب في summary.json.
        status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}", **counts)
        write_json(status_path, status)
        raise
    finally:  # إغلاق الملفات والفيديو والنافذة في كل الأحوال.
        close = getattr(frame_iterator, "close", None)
        if close is not None:
            close()
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        monitor.close()


# تحسب دقة التشغيل بمقارنة نتائج النظام بالملصقات الصحيحة إطاراً إطاراً:
# mAP50 والدقة (Precision) والاسترجاع (Recall) وF1 عند حد الثقة 25%، والنتيجة حسب حجم الجسم. تُحفظ في accuracy.json.
def evaluate_run(preds, gts, label_path, output) -> dict:
    ids = sorted(set(preds) & set(gts))  # الإطارات الموجودة في النتائج وفي الملصقات معاً.
    if not ids:
        return {"accuracy_evaluated": False, "accuracy_note": "Label file has no frames in common with the run."}
    g = {i: gts[i] for i in ids}
    p = {i: preds[i] for i in ids}
    acc = evaluate_detections(g, p, image_ids=ids)
    acc["at_confidence_0.25"] = counts_at_threshold(g, p, conf=POLICY["confidence"])
    acc["by_size"] = {k: {"map50": v["map50"], "instances": v["instances"]} for k, v in evaluate_by_size(g, p, ids).items()}
    acc["labels"] = str(label_path)
    acc["frames_scored"] = len(ids)
    write_json(output / "accuracy.json", acc)
    c = acc["at_confidence_0.25"]
    print(f"Accuracy vs labels: P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  "
          f"mAP50 {acc['map50']:.3f}", flush=True)
    return {"accuracy_evaluated": True, "accuracy": acc}
