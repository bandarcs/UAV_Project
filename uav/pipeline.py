# ملف خط المعالجة: قلب النظام. كل إطار يمر بالخطوات بالترتيب:
# قراءة الفيديو ← معرفة نوعه ← اختيار النموذج وحجم الصورة ← الكشف ← التتبع ← الحفظ ← حساب الدقة (إذا وُجدت ملصقات).
import csv  # لكتابة جداول CSV.
import hashlib  # لحساب بصمة الكود.
import time  # لقياس الزمن.
from collections import Counter  # عداد لعدد الإطارات لكل إعداد.
from pathlib import Path  # للتعامل مع المسارات.

import cv2  # مكتبة OpenCV للفيديو.
import numpy as np  # مكتبة المصفوفات.

from .affiliation import AffiliationClassifier  # المرحلة الثانية: مدني أو عسكري.
from .automation import AdaptivePolicy, calibrate_models, detect_modality, frame_stride, select_profile  # مدير النماذج.
from .config import CLASSES, POLICY  # الفئات والإعدادات.
from .datasets import find_labels, load_ground_truth  # قراءة ملصقات Halmstad.
from .detection import Detector, load_model, select_device, sync_device  # الكاشف.
from .evaluation import counts_at_threshold, evaluate_by_size, evaluate_detections  # حساب الدقة.
from .live import LiveCamera  # كاميرا البث المباشر.
from .tracking import Tracker  # المتتبّع.
from .video import Monitor, VideoInfo, annotate_frame, brightness, read_frames, sample_video, video_capture, write_json  # أدوات الفيديو.

PACKAGE = Path(__file__).resolve().parent  # مجلد uav.


def code_fingerprint():  # بصمة لكود النظام تُكتب في النتائج، حتى نعرف أي نسخة من الكود أنتجتها.
    digest = hashlib.sha256()  # أداة البصمة.
    for path in sorted(PACKAGE.glob("*.py")):  # كل ملفات الكود.
        digest.update(path.read_bytes())  # نضيف محتوى الملف.
    return digest.hexdigest()  # البصمة.


def run(video, output, project_root, *, rate_limited=False, show=False, labels=None, device="auto",  # تحليل فيديو كامل.
        fixed=None, slowdown=1.0, frame_transform=None, profiles=None,  # هذه الأربعة لتجربة الأتمتة فقط (tools/automation_experiment.py).
        camera=False, seconds=None):  # camera: المصدر بث مباشر وليس ملفاً، وseconds: مدة التشغيل (بدونها يستمر حتى يوقفه الأدمن).
    started = time.perf_counter()  # وقت البداية.
    output.mkdir(parents=True, exist_ok=False)  # مجلد جديد لكل تشغيل حتى لا تُكتب نتيجة فوق أخرى.
    live = bool(rate_limited or camera)  # True = تشغيل بسرعة الفيديو الحقيقية والأتمتة تتحكم في عدد الإطارات.
    status = {"status": "initialising", "source": str(video), "policy": POLICY, "code_sha256": code_fingerprint(),  # ملخص التشغيل.
              "accuracy_evaluated": False, "frame_policy": "live_newest_frame" if camera else "adaptive_replay" if live else "all_recorded_frames"}  # طريقة التعامل مع الإطارات.
    status_path = output / "summary.json"  # ملف الملخص.
    write_json(status_path, status)  # نكتبه من البداية ونحدّثه في كل مرحلة.
    capture = writer = stream = None  # الفيديو المقروء والفيديو الناتج (يُفتحان لاحقاً).
    monitor = Monitor(show)  # نافذة العرض للأدمن (إذا طُلبت).
    counts = {"decoded_frames": 0, "analysed_frames": 0, "skipped_frames": 0, "detection_rows": 0}  # عدادات.
    try:  # أي خطأ يُكتب في الملخص.
        if camera:  # 1) البث المباشر من الكاميرا.
            stream = LiveCamera(video)  # فتح الكاميرا.
            (info, samples), positions = stream.sample(), []  # معلوماتها وثلاث عيّنات.
        else:  # ملف فيديو.
            with video_capture(video) as sample_capture:  # قراءة الفيديو.
                info = VideoInfo.from_capture(sample_capture)  # معلوماته.
                samples, positions = sample_video(sample_capture, info.frames)  # ثلاث عيّنات.
        modality = detect_modality(samples)  # 2) عادي أو حراري.
        device = select_device(device)  # كرت الشاشة أو المعالج.
        status.update(sample_frames=positions, modality=modality, device=str(device),  # نحفظ ما عرفناه.
                      source_properties={"width": info.width, "height": info.height, "fps": info.fps, "frames": info.frames})  # خصائص الفيديو.

        if profiles is None:  # 3) قياس سرعة كل نموذج وحجم صورة على هذا الجهاز.
            profiles = calibrate_models(project_root, output, samples, device, modality["modality"])  # المعايرة.
        else:  # في التجارب نعيد استخدام معايرة سابقة.
            write_json(output / "calibration.json", profiles)  # نحفظها.
        start, stride, reason = select_profile(profiles, info.fps, recorded=not live)  # 4) إعداد البداية مع السبب.
        candidates = profiles  # الإعدادات التي يمكن التبديل بينها.
        if fixed is not None:  # تجربة المقارنة: إعداد ثابت بدون تبديل.
            match = [p for p in profiles if Path(p["weights"]).name == fixed[0] and p["imgsz"] == fixed[1]]  # نبحث عنه.
            if not match:  # غير موجود.
                raise ValueError(f"Fixed configuration {fixed} was not calibrated.")  # خطأ.
            start, reason, candidates = match[0], "Fixed configuration (experiment baseline).", match  # إعداد واحد فقط.
            if live:  # حتى الإعداد الثابت يتخطى إطارات ليلحق بالفيديو.
                stride = frame_stride(info.fps, start["latency_ms"])  # عدد الإطارات المتخطاة.
        policy = AdaptivePolicy(candidates, start, info.fps, live=live, stride=stride, enable_clahe=fixed is None)  # مدير النماذج أثناء التشغيل.
        status.update(selection=start, selection_reason=reason, initial_stride=stride,  # قرار البداية.
                      experiment=dict(fixed=fixed, slowdown=slowdown, frame_transform=getattr(frame_transform, "__name__", None)),  # إعدادات التجربة.
                      supported_classes=start["supported_classes"], runtime_candidates=[f"{Path(p['weights']).name}@{p['imgsz']}" for p in policy.candidates],  # الفئات والإعدادات.
                      calibration_seconds=time.perf_counter() - started)  # زمن المعايرة.
        write_json(output / "decision.json", status)  # حفظ قرار البداية وأسبابه.
        print(f"Video type: {modality['modality']}. Starting with {Path(start['weights']).name} at {start['imgsz']} px", flush=True)  # طباعة.

        models, detectors = {}, {}  # النماذج والكواشف المحمّلة.

        def detector_for(profile):  # تعطي الكاشف لإعداد معيّن، وكل نموذج يُحمّل مرة واحدة فقط.
            key = (profile["weights"], profile["imgsz"])  # النموذج + حجم الصورة.
            if key not in detectors:  # أول مرة.
                if profile["weights"] not in models:  # النموذج غير محمّل.
                    models[profile["weights"]] = load_model(profile["weights"])  # نحمّله.
                detectors[key] = Detector(profile["weights"], profile["imgsz"], device, model=models[profile["weights"]])  # كاشف بهذا الحجم.
                detectors[key].predict(samples[0])  # تسخين حتى يكون التبديل لاحقاً سريعاً.
            return detectors[key]  # الكاشف.

        for p in policy.candidates:  # تجهيز كل الكواشف قبل البدء.
            detector_for(p)  # تحميل وتسخين.

        scale = min(1.0, POLICY["output_long_edge"] / max(info.width, info.height))  # تصغير الفيديو الناتج إذا كان أكبر من 1280.
        out_size = tuple(max(2, int(d * scale) // 2 * 2) for d in (info.width, info.height))  # أبعاد زوجية للفيديو الناتج.
        writer = cv2.VideoWriter(str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, out_size)  # الفيديو الناتج.
        tracker = Tracker()  # متتبّع جديد لهذا الفيديو.
        classifier = None if camera else AffiliationClassifier.if_available(device)  # مصنّف مدني/عسكري (إذا كان مدرّباً).
        status["affiliation_classifier"] = str(classifier.weights) if classifier else None  # نسجّل هل استُخدم.
        preds, usage, frame_ms_all = {}, Counter(), []  # النتائج لكل إطار، وعداد الإعدادات، وأزمنة الإطارات.
        processing_started = time.perf_counter()  # بداية المعالجة.
        if camera:  # البث المباشر.
            source = stream.frames(seconds)  # أحدث إطار دائماً، مع عدد الإطارات الساقطة قبله.
        else:  # ملف فيديو.
            capture = cv2.VideoCapture(str(video))  # نفتح الفيديو من جديد من أوله.
            source = ((i, f, 0) for i, f in enumerate(read_frames(capture)))  # كل الإطارات بدون إسقاط.
        stopped_by_admin = False  # هل ضغط الأدمن Q.
        with ((output / "detections.csv").open("w", newline="", encoding="utf-8") as det_file,  # جدول الأجسام.
              (output / "frames.csv").open("w", newline="", encoding="utf-8") as frame_file):  # جدول الإطارات.
            det_table, frame_table = csv.writer(det_file), csv.writer(frame_file)  # أدوات الكتابة.
            det_table.writerow(["frame", "time_seconds", "class", "affiliation", "confidence", "track_id", "predicted", "x1", "y1", "x2", "y2"])  # العناوين.
            frame_table.writerow(["frame", "analysed", "stride", "config", "clahe", "detections", "tracks", "detector_ms", "frame_ms"])  # العناوين.
            since_analysis = None  # عدد الإطارات منذ آخر إطار محلل.
            for index, frame, missed in source:  # الحلقة الرئيسية: إطار بعد إطار.
                if frame_transform is not None:  # في تجربة الإضاءة المنخفضة.
                    frame = frame_transform(frame)  # نعتّم الإطار.
                tick_frame = time.perf_counter()  # بداية هذا الإطار.
                counts["decoded_frames"] += 1 + missed  # عدّ الإطار والإطارات الساقطة قبله.
                counts["skipped_frames"] += missed  # الساقطة تُحسب متخطاة.
                for _ in range(min(missed, round(info.fps))):  # عن كل إطار سقط (بحد أقصى ثانية واحدة):
                    tracker.predict_only()  # المتتبّع يحرّك الأجسام حتى يبقى رقم الجسم صحيحاً.
                analysed = since_analysis is None or since_analysis + 1 >= policy.stride or not live or camera  # هل نحلل هذا الإطار أم نتخطاه؟
                detector_ms, n_det = None, 0  # زمن الكشف وعدد الكشوف.
                if analysed:  # 5) الكشف.
                    profile, clahe = policy.decide(index)  # قرار مدير النماذج: أي نموذج وأي حجم، وهل نحسّن الإضاءة.
                    det = detector_for(profile)  # الكاشف المناسب.
                    sync_device(device)  # ننتظر كرت الشاشة قبل القياس.
                    tick = time.perf_counter()  # بداية الكشف.
                    boxes, scores, classes = det.predict(frame, clahe=clahe)  # الكشف على الإطار.
                    sync_device(device)  # ننتظر نهاية الكشف.
                    if slowdown > 1:  # تجربة الجهاز الأبطأ.
                        time.sleep((time.perf_counter() - tick) * (slowdown - 1))  # انتظار إضافي يحاكي جهازاً أبطأ.
                    detector_ms = (time.perf_counter() - tick) * 1000  # زمن الكشف بالملي ثانية.
                    n_det = len(boxes)  # عدد الكشوف.
                    tracks = tracker.update(boxes, scores, classes)  # 6) التتبع: كل جسم يأخذ رقماً ثابتاً.
                    counts["analysed_frames"] += 1  # عدّ الإطار المحلل.
                    since_analysis = 0  # نصفّر العداد.
                    config = f"{Path(profile['weights']).name}@{profile['imgsz']}"  # اسم الإعداد.
                else:  # إطار متخطى.
                    tracks = tracker.predict_only()  # المتتبّع يتوقع مكان الأجسام بمرشح كالمان بدون كشف.
                    counts["skipped_frames"] += 1  # عدّ الإطار المتخطى.
                    since_analysis += 1  # نزيد العداد.
                    config = f"{Path(policy.current['weights']).name}@{policy.current['imgsz']}"  # الإعداد الحالي.
                    clahe = policy.clahe  # حالة التباين الحالية.
                if classifier is not None:  # المرحلة الثانية: مدني أو عسكري للطيارات والهليكوبترات.
                    classifier.update(frame, tracks, index)  # يضيف حقل affiliation لكل جسم.
                policy.observe(index, detector_ms, tracks, brightness(frame))  # 7) مدير النماذج يراقب الزمن والحجم والثقة والإضاءة.
                usage[config + ("+clahe" if clahe else "")] += 1  # عدد الإطارات لكل إعداد.
                for t in tracks:  # 8) الحفظ.
                    det_table.writerow([index, round(index / info.fps, 4), CLASSES[t["cls"]], t.get("affiliation", ""), round(float(t["score"]), 4),  # صف لكل جسم.
                                        t["id"], int(t["predicted"]), *[round(float(v), 1) for v in t["box"]]])  # رقمه ومربعه.
                counts["detection_rows"] += len(tracks)  # عدد الصفوف.
                if not camera:  # البث المباشر ليس له ملصقات، وقد يستمر طويلاً فلا نملأ الذاكرة.
                    preds[index] = (np.array([t["box"] for t in tracks], np.float32).reshape(-1, 4),  # حفظ النتائج لحساب الدقة.
                                    np.array([t["cls"] for t in tracks], int), np.array([t["score"] for t in tracks], np.float32))  # الفئات والثقة.
                fps_now = 1000 / np.mean(frame_ms_all[-20:]) if frame_ms_all else 0.0  # السرعة الحالية.
                hud = (f"{config}{' +CLAHE' if clahe else ''} | {modality['modality']} | "  # نص شريط الحالة:
                       f"stride {policy.stride} | {fps_now:.1f} FPS | tracks {len(tracks)}")  # الإعداد والنوع والتخطي والسرعة.
                image = annotate_frame(frame, out_size, tracks, hud, analysed)  # رسم المربعات وشريط الحالة.
                for _ in range(1 + min(missed, round(info.fps))):  # نكرر الإطار مكان الساقطة حتى تبقى مدة الفيديو صحيحة.
                    writer.write(image)  # كتابة الإطار في الفيديو الناتج.
                frame_ms = (time.perf_counter() - tick_frame) * 1000  # زمن الإطار كاملاً.
                frame_ms_all.append(frame_ms)  # نحفظه.
                frame_table.writerow([index, int(analysed), policy.stride, config, int(clahe), n_det, len(tracks),  # صف لكل إطار.
                                      round(detector_ms, 2) if detector_ms else "", round(frame_ms, 2)])  # الأزمنة.
                if not monitor.show(image):  # نافذة الأدمن: Q يوقف.
                    stopped_by_admin = True  # الأدمن أوقف التشغيل.
                    break  # نخرج من الحلقة.
                if (counts["analysed_frames"] if camera else counts["decoded_frames"]) % 100 == 0:  # كل 100 إطار.
                    print(f"Processed {counts['decoded_frames']}/{info.frames or 'live'} frames", flush=True)  # طباعة التقدم.
        elapsed = time.perf_counter() - processing_started  # زمن المعالجة.
        with (output / "decisions.csv").open("w", newline="", encoding="utf-8") as f:  # سجل قرارات مدير النماذج.
            table = csv.writer(f)  # أداة الكتابة.
            table.writerow(["frame", "kind", "reason", "config", "stride", "clahe", "latency_ema_ms"])  # العناوين.
            table.writerow([0, "start", reason, f"{Path(start['weights']).name}@{start['imgsz']}", policy.stride, 0, ""])  # قرار البداية.
            for d in policy.decisions:  # كل قرار أثناء التشغيل.
                table.writerow([d["frame"], d["kind"], d["reason"], d.get("selected", d["config"]), d["stride"],  # بيانات القرار.
                                int(d["clahe"]), d["latency_ema_ms"]])  # حالة التباين والزمن.
        status.update(status="stopped_by_admin" if stopped_by_admin else "completed", **counts,  # تحديث الملخص.
                      processing_seconds=elapsed, end_to_end_processing_fps=counts["decoded_frames"] / elapsed,  # الزمن والسرعة.
                      tracks_created=tracker.total_created, duplicate_tracks_merged=tracker.merged_duplicates,  # إحصائيات التتبع.
                      config_usage=dict(usage), runtime_decisions=len(policy.decisions), final_stride=policy.stride,  # إحصائيات الأتمتة.
                      affiliation_calls=classifier.calls if classifier else 0,  # كم مرة صنّفنا مدني/عسكري.
                      stream_reconnects=stream.reconnects if stream else 0,  # كم مرة حاولنا إعادة الاتصال بالبث.
                      monitor_error=monitor.error, total_seconds=time.perf_counter() - started)  # أي خطأ في النافذة والزمن الكلي.
        label_path = None if camera else Path(labels) if labels else find_labels(Path(video))  # 9) ملف الملصقات (Halmstad: بجانب الفيديو).
        if label_path is not None:  # إذا وُجد تُحسب الدقة تلقائياً.
            status.update(evaluate_run(preds, load_ground_truth(label_path), label_path, output))  # حساب الدقة.
        write_json(status_path, status)  # حفظ الملخص النهائي.
        return status  # نرجع الملخص.
    except BaseException as exc:  # عند أي خطأ أو إيقاف.
        status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",  # الحالة.
                      error=f"{type(exc).__name__}: {exc}", **counts)  # سبب الخطأ.
        write_json(status_path, status)  # نحفظ السبب.
        raise  # نرفع الخطأ للمستخدم.
    finally:  # في كل الأحوال.
        if stream is not None:  # إذا كانت الكاميرا مفتوحة.
            stream.close()  # نغلقها.
        if capture is not None:  # إذا كان الفيديو مفتوحاً.
            capture.release()  # نغلقه.
        if writer is not None:  # إذا كان الفيديو الناتج مفتوحاً.
            writer.release()  # نغلقه.
        monitor.close()  # نغلق النافذة.


def evaluate_run(preds, gts, label_path, output):  # تقارن نتائج النظام بالملصقات الصحيحة إطاراً إطاراً.
    ids = sorted(set(preds) & set(gts))  # الإطارات الموجودة في النتائج وفي الملصقات معاً.
    if not ids:  # لا توجد إطارات مشتركة.
        return {"accuracy_evaluated": False, "accuracy_note": "Label file has no frames in common with the run."}  # ملاحظة.
    g = {i: gts[i] for i in ids}  # الملصقات.
    p = {i: preds[i] for i in ids}  # النتائج.
    acc = evaluate_detections(g, p, image_ids=ids)  # mAP بطريقة COCO.
    acc["at_confidence_0.25"] = counts_at_threshold(g, p, conf=POLICY["confidence"])  # الدقة والاسترجاع وF1 عند ثقة 25%.
    acc["by_size"] = {k: {"map50": v["map50"], "instances": v["instances"]} for k, v in evaluate_by_size(g, p, ids).items()}  # حسب حجم الجسم.
    acc["labels"] = str(label_path)  # مسار الملصقات.
    acc["frames_scored"] = len(ids)  # عدد الإطارات المقيّمة.
    write_json(output / "accuracy.json", acc)  # حفظ النتيجة.
    c = acc["at_confidence_0.25"]  # للطباعة.
    print(f"Accuracy vs labels: P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  mAP50 {acc['map50']:.3f}", flush=True)  # طباعة.
    return {"accuracy_evaluated": True, "accuracy": acc}  # النتيجة.
