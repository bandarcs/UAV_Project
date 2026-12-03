# الملف الرئيسي للبرنامج: منه يبدأ التشغيل. يعرض قائمة بأربعة خيارات أو يقرأ الأوامر من سطر الأوامر،
# ثم يرسل الفيديو إلى خط المعالجة في مجلد uav ويفتح الفيديو الناتج في النهاية.
"""UAV Project: detect and track airplanes, helicopters, drones and birds in UAV video.

Modes
  analyse   analyse a recorded video (every frame), with automatic model management
  live      replay a recorded video at its real frame rate, with a simulated link loss
  periodic  split a video into short clips
  stream    analyse a live camera (0, 1, ...) or network stream (rtsp://, rtmp://, udp://, http://)

Run without arguments for the menu, or e.g.
  python uav_project.py analyse datasets/Halmstad/reference_samples/V_DRONE_001.mp4
  python uav_project.py stream 0 --show
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2

from uav.config import DEMO, DEMO_URL, ROOT
from uav.pipeline import run
from uav.sessions import checked_video, execute

MODES = ("analyse", "live", "periodic", "stream")  # أوضاع التشغيل الأربعة: تحليل فيديو، محاكاة انقطاع، تقطيع، بث مباشر.


# تعرض القائمة للمستخدم وتحوّل اختياره إلى أوامر تشغيل.
def menu_arguments():
    print("\nUAV Project\n"
          "1. Simulate signal loss (live replay)\n"
          "2. Split a video into clips\n"
          "3. Analyse a recorded video automatically\n"
          "4. Live stream (camera or URL)")
    choice = input("Choose 1, 2, 3 or 4: ").strip()  # الرقم يحدد المهمة. الخيار 3 هو كشف الأجسام وتتبعها في فيديو محفوظ.
    options = {"1": "live", "2": "periodic", "3": "analyse", "4": "stream"}
    if choice not in options:
        raise ValueError("Choose 1, 2, 3 or 4.")
    prompt = ("Enter a camera number or stream URL (Enter for camera 0): " if choice == "4" else
              "Enter a video path or press Enter for the Halmstad sample: ")
    source = input(prompt).strip().strip('"')  # مسار الفيديو أو رقم الكاميرا أو رابط البث.
    arguments = [options[choice]] + ([source] if source else [])
    if choice in ("1", "3", "4"):
        arguments.append("--show")  # the Admin watches the monitor window when a screen is available
    return arguments


# نقطة البداية التي تقرر استخدام القائمة أو قراءة خيارات التشغيل من سطر الأوامر.
def main(argv=None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # قارئ الأوامر وخياراته.
    parser.add_argument("mode_or_video", metavar="MODE_OR_VIDEO", nargs="?",
                        help="analyse, live, periodic, stream, or a path to a local video")
    parser.add_argument("video", nargs="?", help="Video file, or camera number / stream URL for stream mode.")
    parser.add_argument("--menu", action="store_true", help="Show the interactive menu.")
    parser.add_argument("--outage", nargs=2, type=float, metavar=("LOSS_SECONDS", "RETURN_SECONDS"))  # وقت بداية الانقطاع ووقت عودته بالثواني.
    parser.add_argument("--clip-seconds", type=float, default=3.0, help="Clip length in periodic mode.")
    parser.add_argument("--output-dir", type=Path, help="A new results folder.")
    parser.add_argument("--labels", type=Path, help="Ground-truth file to score the run (Halmstad *_LABELS.mat). "
                                                    "Found automatically when it sits next to the video.")
    parser.add_argument("--show", action="store_true", help="Open the Admin monitor window (Q stops, Space pauses).")
    parser.add_argument("--no-open", action="store_true", help="Save results without opening the video player.")
    try:
        args = parser.parse_args(menu_arguments() if not args_list or args_list == ["--menu"] else args_list)  # بدون أوامر تظهر القائمة.
        if args.menu or args.mode_or_video is None:
            parser.error("Use --menu on its own, or specify a mode or a video path.")
        if args.mode_or_video not in MODES:
            if args.video is not None or args.outage is not None or args.clip_seconds != 3.0:
                parser.error("Use a named mode when passing session options.")
            analyse_direct(args.mode_or_video, args.output_dir, args.no_open, args.labels, args.show)
            return
        args.mode = args.mode_or_video
        if args.mode == "analyse":
            analyse_direct(args.video or DEMO, args.output_dir, args.no_open, args.labels, args.show)
            return
        if args.mode != "stream" and args.video is None and not DEMO.is_file():
            raise ValueError(f"Download the sample to {DEMO}, or provide another video.\n{DEMO_URL}")
        output, summary = execute(args)  # تشغيل الوضع المختار.
        if summary and summary["written_frames"] and not args.no_open:
            open_result((output if args.mode == "stream" else output / "analysis") / "annotated.mp4")
    except (cv2.error, EOFError, OSError, RuntimeError, ValueError) as error:  # أي خطأ يظهر للمستخدم كرسالة واضحة بدل توقف البرنامج.
        parser.exit(2, f"\n{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nSession stopped.\n")


# تحليل فيديو محفوظ مباشرة ثم طباعة ملخص النتيجة (نوع الفيديو، النموذج، السرعة، والدقة إذا وُجدت ملصقات).
def analyse_direct(video_path, output_dir, no_open, labels=None, show=False):
    video = checked_video(video_path)
    output = output_dir or ROOT / "runs" / "automation" / f"{video.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    result = run(video, output, ROOT, labels=labels, show=show)  # تشغيل خط المعالجة الكامل.
    report = {"status": result["status"], "video_type": result["modality"]["modality"],
              "start_weights": Path(result["selection"]["weights"]).name, "start_imgsz": result["selection"]["imgsz"],
              "runtime_decisions": result["runtime_decisions"], "config_usage": result["config_usage"],
              "analysed_frames": result["analysed_frames"], "fps": round(result["end_to_end_processing_fps"], 2),
              "unsupported_classes": result["unsupported_classes"], "output": str(output)}
    if result.get("accuracy_evaluated"):
        c = result["accuracy"]["at_confidence_0.25"]
        report["accuracy"] = {"precision": round(c["precision"], 3), "recall": round(c["recall"], 3),
                              "f1": round(c["f1"], 3), "map50": round(result["accuracy"]["map50"], 3)}
    print(json.dumps(report, indent=2))
    print(f"Annotated video: {output / 'annotated.mp4'}")
    print(f"Detection table: {output / 'detections.csv'}")
    if not no_open:
        open_result(output / "annotated.mp4")
    return result


# تفتح الفيديو الناتج ببرنامج تشغيل الفيديو في ويندوز أو ماك أو لينكس.
def open_result(video: Path) -> bool:
    try:
        if sys.platform == "win32":
            os.startfile(str(video.resolve()))
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(video.resolve())])
        return True
    except OSError as exc:
        print(f"Could not open the video player: {exc}. Open this file manually: {video}")
        return False


if __name__ == "__main__":
    main()
