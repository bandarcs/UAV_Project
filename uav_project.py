# الملف الرئيسي للبرنامج: منه يبدأ التشغيل. يأخذ فيديو، ويرسله إلى خط المعالجة (uav/pipeline.py)،
# ثم يطبع ملخص النتيجة ويفتح الفيديو الناتج.
#   python uav_project.py analyse <video.mp4>   تحليل كل إطارات فيديو محفوظ
#   python uav_project.py replay <video.mp4>    تشغيل الفيديو بسرعته الحقيقية والأتمتة تقرر عدد الإطارات المحللة
#   python uav_project.py live <source>         بث مباشر: رقم الكاميرا (0) أو رابط rtsp:// أو ملف يُشغّل كأنه كاميرا
#   python uav_project.py                        قائمة تسأل عن الوضع ومسار الفيديو
import argparse  # لقراءة الأوامر من سطر الأوامر.
import json  # لطباعة الملخص.
import os  # لفتح الفيديو في ويندوز.
import subprocess  # لفتح الفيديو في ماك ولينكس.
import sys  # لمعرفة نظام التشغيل.
from datetime import datetime  # لتسمية مجلد النتائج بالتاريخ والوقت.
from pathlib import Path  # للتعامل مع المسارات.

from uav.config import ROOT, VIDEO_EXTENSIONS  # مجلد المشروع وامتدادات الفيديو المقبولة.
from uav.live import checked_source  # التحقق من مصدر البث.
from uav.pipeline import run  # خط المعالجة.


def checked_video(value):  # تتأكد أن المسار ملف فيديو موجود وبامتداد مقبول.
    path = Path(value).expanduser().resolve()  # المسار الكامل.
    if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:  # غير موجود أو ليس فيديو.
        raise ValueError(f"Not a video file: {path}")  # رسالة خطأ.
    return path  # المسار الصحيح.


def menu_arguments():  # القائمة: تسأل المستخدم عن الوضع ومسار الفيديو.
    print("\nUAV Project\n1. Analyse every frame of a recorded video\n2. Replay a video at its real speed (automatic frame skipping)\n3. Live camera")  # الخيارات.
    choice = input("Choose 1, 2 or 3: ").strip()  # اختيار المستخدم.
    if choice == "3":  # البث المباشر.
        camera = input("Camera number or stream link (Enter = 0): ").strip()  # مصدر البث.
        return ["live", camera or "0", "--show"]  # بدون إجابة نستخدم الكاميرا رقم 0.
    if choice not in ("1", "2"):  # اختيار غير صحيح.
        raise ValueError("Choose 1, 2 or 3.")  # رسالة خطأ.
    video = input("Enter a video path: ").strip().strip('"')  # مسار الفيديو.
    return ["analyse" if choice == "1" else "replay", video, "--show"]  # الأوامر، مع نافذة العرض.


def open_result(video):  # تفتح الفيديو الناتج ببرنامج تشغيل الفيديو.
    try:  # نحاول.
        if sys.platform == "win32":  # ويندوز.
            os.startfile(str(video.resolve()))  # فتح الملف.
        else:  # ماك أو لينكس.
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(video.resolve())])  # فتح الملف.
        return True  # فُتح.
    except OSError as exc:  # لا يوجد برنامج تشغيل.
        print(f"Could not open the video player: {exc}. Open this file manually: {video}")  # نطبع المسار.
        return False  # لم يُفتح.


def main(argv=None):  # نقطة البداية.
    parser = argparse.ArgumentParser(description="Detect and track airplanes, helicopters, drones and birds in a video.")  # قارئ الأوامر.
    parser.add_argument("mode", choices=["analyse", "replay", "live"], help="analyse every frame, replay at real speed, or a live camera")  # الوضع.
    parser.add_argument("video", help="Video file, or for live: camera number, stream link or video file")  # مسار الفيديو.
    parser.add_argument("--labels", type=Path, help="Halmstad *_LABELS.mat file (found automatically next to the video)")  # ملف الملصقات.
    parser.add_argument("--output-dir", type=Path, help="A new results folder")  # مجلد النتائج.
    parser.add_argument("--seconds", type=float, help="Live only: stop after this many seconds")  # مدة البث.
    parser.add_argument("--show", action="store_true", help="Show the Admin window (Q stops, Space pauses)")  # نافذة العرض.
    parser.add_argument("--no-open", action="store_true", help="Do not open the annotated video at the end")  # عدم فتح الفيديو.
    args_list = list(sys.argv[1:] if argv is None else argv)  # الأوامر المكتوبة.
    try:  # أي خطأ يظهر كرسالة واضحة.
        args = parser.parse_args(args_list or menu_arguments())  # بدون أوامر تظهر القائمة.
        camera = args.mode == "live"  # هل المصدر بث مباشر.
        video = checked_source(args.video) if camera else checked_video(args.video)  # التحقق من الفيديو.
        output = args.output_dir or ROOT / "runs" / f"{'camera' if camera else video.stem}_{args.mode}_{datetime.now():%Y%m%d_%H%M%S}"  # مجلد النتائج.
        result = run(video, output, ROOT, rate_limited=args.mode == "replay", show=args.show, labels=args.labels, camera=camera, seconds=args.seconds)  # تشغيل خط المعالجة.
    except (OSError, RuntimeError, ValueError) as error:  # خطأ متوقع.
        parser.exit(2, f"\n{error}\n")  # رسالة وخروج.
    except KeyboardInterrupt:  # المستخدم ضغط Ctrl+C.
        parser.exit(130, "\nStopped.\n")  # خروج.
    report = {"status": result["status"], "video_type": result["modality"]["modality"],  # ملخص للطباعة: الحالة ونوع الفيديو،
              "start": f"{Path(result['selection']['weights']).name} @ {result['selection']['imgsz']}",  # إعداد البداية،
              "decisions": result["runtime_decisions"], "config_usage": result["config_usage"],  # القرارات والإعدادات المستخدمة،
              "analysed_frames": f"{result['analysed_frames']} of {result['decoded_frames']}",  # الإطارات المحللة،
              "fps": round(result["end_to_end_processing_fps"], 2)}  # والسرعة.
    if result.get("accuracy_evaluated"):  # إذا حُسبت الدقة.
        c = result["accuracy"]["at_confidence_0.25"]  # النتيجة عند ثقة 25%.
        report["accuracy"] = {"precision": round(c["precision"], 3), "recall": round(c["recall"], 3),  # الدقة والاسترجاع،
                              "f1": round(c["f1"], 3), "map50": round(result["accuracy"]["map50"], 3)}  # وF1 وmAP50.
    print(json.dumps(report, indent=2))  # طباعة الملخص.
    print(f"Results saved to: {output}")  # مكان النتائج.
    if not args.no_open:  # إذا لم يطلب المستخدم عدم الفتح.
        open_result(output / "annotated.mp4")  # فتح الفيديو الناتج.
    return result  # النتيجة.


if __name__ == "__main__":  # عند تشغيل الملف مباشرة.
    main()  # نبدأ.
