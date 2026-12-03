# ملف أوضاع التشغيل: تحليل فيديو محفوظ، ومحاكاة انقطاع الاتصال، وتقطيع الفيديو إلى مقاطع، والبث المباشر.
# كل وضع ينشئ مجلداً خاصاً بنتائجه وسجلاً بالأحداث (session.json).
"""Session modes: recorded analysis, simulated link loss, splitting into clips, and live streams."""

from __future__ import annotations

import hashlib
import math
import shutil
from datetime import datetime
from itertools import chain, islice
from pathlib import Path

from .config import CLIP_SOURCE, DATASET, DEMO, PAPER, REFERENCE_CLIPS, ROOT, VIDEO_EXTENSIONS
from .pipeline import run
from .video import LiveStream, VideoInfo, read_frames, save_clip, video_capture, write_json


# تتأكد أن المسار ملف فيديو محلي موجود وبامتداد مقبول، وترفض رقم الكاميرا أو رابط البث في هذه الأوضاع.
def checked_video(value):
    """Recorded-video modes use a local file, so every run can be repeated on the same clip."""
    if "://" in str(value) or str(value).isdigit():
        raise ValueError("Use a local recorded video file, not a camera number or stream URL. "
                         "For a camera or stream use the 'stream' mode.")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Video file does not exist: {path}")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("Unsupported recorded-video extension.")
    return path


# تتأكد أن مصدر البث رقم كاميرا (0، 1، ...) أو رابط بث مثل rtsp:// أو udp:// أو http://.
def checked_stream(value):
    """Live mode: a camera index (0, 1, ...) or a network stream (rtsp://, rtmp://, udp://, http(s)://)."""
    text = str(value).strip()
    if text.isdigit() or text.split("://", 1)[0].lower() in {"rtsp", "rtmp", "udp", "srt", "http", "https"}:
        return text
    raise ValueError("A live source is a camera number or a stream URL (rtsp://, rtmp://, udp://, http://).")


# إذا كان الفيديو أحد مقاطع Halmstad المرجعية (نفس الحجم ونفس البصمة) نكتب مصدره ورابط الورقة في النتائج.
def source_reference(source: Path):
    expected = REFERENCE_CLIPS.get(source.name)
    if expected is None or source.stat().st_size != expected[0]:
        return None
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha256 != expected[1]:
        return None
    return {"dataset": DATASET, "clip": f"{CLIP_SOURCE}/{source.name}", "paper": PAPER, "sha256": sha256}


# تحدد إطار بداية الانقطاع وإطار عودته. إذا لم يحدد المستخدم وقتاً يكون الانقطاع في الثلث الأوسط من الفيديو.
def outage_frames(info: VideoInfo, interval):
    if interval is None:
        first, end = info.frames // 3, info.frames * 2 // 3
    else:
        if any(not math.isfinite(s) or s <= 0 for s in interval):
            raise ValueError("Outage times must be positive, finite seconds.")
        first, end = (math.ceil(s * info.fps) for s in interval)
    if not 0 < first < end < info.frames:
        raise ValueError("Choose an outage that begins and ends within the video, with live frames on each side.")
    return first, end


# محاكاة انقطاع الاتصال مع الطائرة: قبل الانقطاع تُحلل الإطارات مباشرة، وأثناء الانقطاع تحفظ الطائرة
# المقطع عندها (onboard)، وعند عودة الاتصال يُنقل المقطع إلى المحطة (recovered) ويُحلل، ثم يستمر التحليل المباشر.
def replay_live(capture, info: VideoInfo, outage, output: Path, event):
    """Simulated link loss: the onboard camera records during the outage and sends the clip when the link returns."""
    first, end = outage
    frames = read_frames(capture)
    event("connected", 0)
    yield from islice(frames, first)  # الإطارات قبل الانقطاع تذهب للتحليل مباشرة.
    event("link_lost", first)
    onboard = output / "onboard" / "outage.mp4"
    onboard.parent.mkdir()
    count = save_clip(onboard, islice(frames, end - first), info)  # أثناء الانقطاع: حفظ المقطع في ذاكرة الطائرة.
    if count != end - first:
        raise ValueError("Source ended before the simulated link could be restored. The partial onboard recording was saved.")
    event("link_restored", end)
    recovered = output / "recovered" / onboard.name
    recovered.parent.mkdir()
    staged = recovered.with_name("outage.partial.mp4")
    shutil.copyfile(onboard, staged)  # نقل المقطع إلى المحطة الأرضية بعد عودة الاتصال.
    staged.replace(recovered)
    event("recording_transferred", end, file=recovered.relative_to(output).as_posix(), frames=count,
          recording_from=info.seconds(first), recording_until=info.seconds(end))
    decoded = 0
    with video_capture(recovered) as transferred:
        for frame in read_frames(transferred):
            if decoded == count:
                raise ValueError("The recovered clip contains more frames than the onboard recording.")
            yield frame[:info.height, :info.width]  # تحليل إطارات المقطع المنقول.
            decoded += 1
    if decoded != count:
        raise ValueError("The recovered clip is incomplete.")
    event("live_analysis_resumed", end)
    yield from frames  # عودة التحليل المباشر لبقية الفيديو.


# تقطيع الفيديو إلى مقاطع متساوية (3 ثوانٍ افتراضياً) وحفظها في مجلد clips.
def record_periodic(source: Path, output: Path, info: VideoInfo, seconds: float, event):
    per_clip = max(1, round(seconds * info.fps))  # عدد الإطارات في كل مقطع.
    folder = output / "clips"
    folder.mkdir()
    start = 0
    with video_capture(source) as capture:
        frames = read_frames(capture)
        for number, first_frame in enumerate(frames, start=1):
            clip = folder / f"clip_{number:03}.mp4"
            count = save_clip(clip, chain((first_frame,), islice(frames, per_clip - 1)), info)
            event("clip_saved", start, file=clip.relative_to(output).as_posix(), frames=count,
                  end_seconds=info.seconds(start + count))
            start += count
    if start != info.frames:
        raise ValueError(f"The source reported {info.frames} frames and yielded {start}. The saved clips were retained.")


# تشغيل جلسة كاملة حسب الوضع المختار: من التحقق من الفيديو إلى حفظ السجل والنتائج.
def execute(args):
    """One session from choosing the input to saving the log and the results."""
    if args.mode == "stream":
        return execute_stream(args)
    source = checked_video(args.video or DEMO)
    info = VideoInfo.inspect(source)
    outage = outage_frames(info, args.outage) if args.mode == "live" else None
    if args.mode == "periodic" and (not math.isfinite(args.clip_seconds) or args.clip_seconds <= 0):
        raise ValueError("Clip length must be a positive, finite number of seconds.")
    output = (args.output_dir or ROOT / "runs" / "uav_sessions" / f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    output.mkdir(parents=True, exist_ok=False)  # مجلد النتائج باسم الوضع والتاريخ والوقت.
    manifest = {"mode": args.mode, "status": "running", "input_video": str(source),  # سجل الجلسة الذي يُحفظ في session.json.
                "source_duration_seconds": info.seconds(info.frames),
                "source_reference": source_reference(source), "events": []}

    # حفظ سجل الجلسة (في ملف مؤقت ثم تغيير الاسم حتى لا يتلف الملف).
    def save_manifest():
        temporary = output / "session.partial.json"
        write_json(temporary, manifest)
        temporary.replace(output / "session.json")

    # تسجيل حدث (مثل انقطاع الاتصال أو عودته) مع رقم الإطار ووقته.
    def event(name, frame, **details):
        manifest["events"].append({"event": name, "source_frame": frame, "source_seconds": info.seconds(frame), **details})
        save_manifest()
        print(f"[{info.seconds(frame):.2f}s source time] {name.replace('_', ' ')}", flush=True)

    save_manifest()
    summary = None
    try:
        if args.mode == "periodic":
            record_periodic(source, output, info, args.clip_seconds, event)  # وضع تقطيع الفيديو.
        elif outage is not None:
            summary = run(source, output / "analysis", ROOT,
                          frame_source=lambda capture: replay_live(capture, info, outage, output, event),  # وضع محاكاة الانقطاع.
                          calibration_end=outage[0], rate_limited=True, show=args.show, labels=args.labels)
        else:
            summary = run(source, output / "analysis", ROOT, rate_limited=args.mode == "live", show=args.show,
                          labels=args.labels)
        manifest["status"] = summary["status"] if summary else "completed"
    except (Exception, KeyboardInterrupt) as error:
        manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        manifest["error"] = str(error) or type(error).__name__
        save_manifest()
        raise
    event("session_finished", summary["decoded_frames"] if summary else info.frames)
    write_summary_text(output, args.mode, source.name, manifest, summary)
    return output, summary


# وضع البث المباشر: يفتح الكاميرا أو رابط البث ويحلله حتى ينتهي أو يوقفه الأدمن.
def execute_stream(args):
    source = checked_stream(args.video or "0")
    output = (args.output_dir or ROOT / "runs" / "live" / f"stream_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    stream = LiveStream(source)
    try:
        summary = run(source, output, ROOT, stream=stream, show=args.show)
    finally:
        stream.close()
    write_summary_text(output, "stream", source, {"status": summary["status"], "source_reference": None}, summary)
    return output, summary


# تكتب ملخصاً نصياً مختصراً (print_summary.txt): نوع الفيديو، والنموذج، وعدد القرارات، والسرعة، والدقة.
def write_summary_text(output, mode, name, manifest, summary):
    lines = ["UAV video session", f"Mode: {mode}", f"Source: {name}", f"Status: {manifest['status']}"]
    if summary:
        lines += [f"Video type: {summary['modality']['modality']}",
                  f"Starting model: {Path(summary['selection']['weights']).name} @ {summary['selection']['imgsz']}",
                  f"Runtime decisions: {summary['runtime_decisions']}",
                  f"Analysed frames: {summary['analysed_frames']} of {summary['decoded_frames']}",
                  f"Processing speed: {summary['end_to_end_processing_fps']:.1f} frames per second",
                  "Supported classes: " + ", ".join(summary["supported_classes"])]
        if summary.get("accuracy_evaluated"):
            c = summary["accuracy"]["at_confidence_0.25"]
            lines.append(f"Accuracy vs labels: precision {c['precision']:.3f}, recall {c['recall']:.3f}, "
                         f"F1 {c['f1']:.3f}, mAP50 {summary['accuracy']['map50']:.3f}")
    if manifest.get("source_reference"):
        lines += ["", f"Source clip: {manifest['source_reference']['clip']}",
                  f"Dataset paper: {manifest['source_reference']['paper']}"]
    (output / "print_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nFiles saved to: {output}", flush=True)
