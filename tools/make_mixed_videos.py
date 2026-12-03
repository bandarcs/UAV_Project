# يصنع فيديوهات تجريبية فيها أكثر من جسم: ياخذ فيديو Halmstad أساسي ويلصق فيه الجسم من فيديوهات ثانية بنفس الحجم.
# الهدف تجربة الكشف والتتبّع على عدة أجسام وفئات مختلفة في نفس المشهد. هذي فيديوهات مركّبة وليست تصوير حقيقي.
# التشغيل: python tools/make_mixed_videos.py --samples samples --out samples/mixed
import argparse  # قراءة الأوامر.
import json  # حفظ الملصقات.
import sys  # مسار المشروع.
from pathlib import Path  # المسارات.

import cv2  # قراءة وكتابة الفيديو.
import numpy as np  # المصفوفات.

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # حتى نستورد مجلد uav.
from uav.datasets import parse_halmstad_mat  # قراءة ملصقات Halmstad.

MIXES = {  # اسم الفيديو الناتج ← الفيديو الأساسي ثم الفيديوهات اللي ناخذ منها الأجسام.
    "MIX_airplane_helicopter": ["V_AIRPLANE_001", "V_HELICOPTER_001"],
    "MIX_airplane_drone": ["V_AIRPLANE_001", "V_DRONE_001"],
    "MIX_airplane_bird": ["V_AIRPLANE_001", "V_BIRD_001"],
    "MIX_all_four": ["V_AIRPLANE_001", "V_HELICOPTER_001", "V_DRONE_001", "V_BIRD_001"],
}
MARGIN = 14  # بكسلات حول الجسم ننسخها معه.


def read_frames(path):  # كل إطارات الفيديو.
    cap, frames = cv2.VideoCapture(str(path)), []  # فتح الفيديو.
    while True:  # نقرأ لين النهاية.
        ok, f = cap.read()  # إطار.
        if not ok:  # انتهى.
            break  # نوقف.
        frames.append(f)  # نحفظه.
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # سرعة الفيديو.
    cap.release()  # إغلاق.
    return frames, fps  # الإطارات والسرعة.


def first_box(rows):  # أول مربع في الإطار (فيديوهات Halmstad فيها جسم واحد).
    return (rows[0][0], rows[0][1].astype(float)) if rows else None  # (الفئة، [x, y, w, h]) أو لا شيء.


def best_shift(track, base_tracks, width):  # إزاحة أفقية ثابتة تبعد الجسم الملصوق عن الأجسام الموجودة.
    xs = [b[0] for b in track if b is not None]  # مواقع الجسم.
    rs = [b[0] + b[2] for b in track if b is not None]  # الحافة اليمنى.
    lo, hi = -min(xs) + MARGIN, width - max(rs) - MARGIN  # الإزاحات اللي تخلي الجسم داخل الصورة.
    best, score = 0.0, -1.0  # أفضل إزاحة.
    for dx in np.linspace(lo, hi, 41):  # نجرب 41 إزاحة.
        gaps = []  # أقل مسافة في كل إطار.
        for t, b in enumerate(track):  # لكل إطار.
            if b is None:  # ما فيه جسم.
                continue  # نتخطى.
            cx = b[0] + b[2] / 2 + dx  # مركز الجسم بعد الإزاحة.
            others = [o[t][0] + o[t][2] / 2 for o in base_tracks if t < len(o) and o[t] is not None]  # مراكز الأجسام الثانية.
            gaps.append(min([abs(cx - c) for c in others], default=width))  # أقرب جسم.
        s = min(gaps) if gaps else 0.0  # أسوأ إطار.
        if s > score:  # أحسن من السابق.
            best, score = float(dx), s  # نحفظ.
    return best  # الإزاحة.


def paste(dst, src, box, dx):  # نلصق الجسم مع حواف ناعمة حتى ما يبين القص.
    h, w = dst.shape[:2]  # حجم الصورة.
    x0, y0 = int(max(box[0] - MARGIN, 0)), int(max(box[1] - MARGIN, 0))  # بداية القص.
    x1, y1 = int(min(box[0] + box[2] + MARGIN, w)), int(min(box[1] + box[3] + MARGIN, h))  # نهاية القص.
    patch = src[y0:y1, x0:x1].astype(np.float32)  # القطعة.
    tx0 = int(round(x0 + dx))  # مكان اللصق.
    tx1 = tx0 + patch.shape[1]  # نهاية اللصق.
    if tx0 < 0 or tx1 > w or patch.size == 0:  # خارج الصورة.
        return  # ما نلصق.
    region = dst[y0:y1, tx0:tx1]  # المكان في الصورة الأساسية.
    src_lab = cv2.cvtColor(patch.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)  # ألوان القطعة.
    dst_lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)  # ألوان المكان.
    ring = np.ones(patch.shape[:2], bool)  # حافة القطعة = سماء غالباً.
    ring[MARGIN:-MARGIN, MARGIN:-MARGIN] = False  # نستبعد الجسم نفسه.
    for c in range(3):  # نطابق لون السماء في القطعة مع لون السماء حولها.
        s_mu, s_sd = src_lab[..., c][ring].mean(), src_lab[..., c][ring].std() + 1e-3  # إحصاء القطعة.
        d_mu, d_sd = dst_lab[..., c][ring].mean(), dst_lab[..., c][ring].std() + 1e-3  # إحصاء المكان.
        src_lab[..., c] = (src_lab[..., c] - s_mu) * min(d_sd / s_sd, 1.5) + d_mu  # نقل اللون.
    patch = cv2.cvtColor(np.clip(src_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)  # القطعة بعد المطابقة.
    mask = np.zeros(patch.shape[:2], np.float32)  # قناع الدمج.
    k = max(3, MARGIN // 2)  # عرض التنعيم.
    mask[k:-k, k:-k] = 1.0  # الوسط كامل.
    mask = cv2.GaussianBlur(mask, (0, 0), k / 2)[..., None]  # حواف ناعمة.
    dst[y0:y1, tx0:tx1] = (mask * patch + (1 - mask) * region.astype(np.float32)).astype(np.uint8)  # الدمج.


def make(name, parts, samples, out):  # يصنع فيديو واحد مع ملصقاته.
    vids = [read_frames(samples / f"{p}.mp4") for p in parts]  # كل الفيديوهات.
    labels = [[first_box(r) for r in parse_halmstad_mat(samples / f"{p}_LABELS.mat")] for p in parts]  # ملصقات كل فيديو.
    n = min(len(v[0]) for v in vids)  # أقصر فيديو.
    base, fps = vids[0][0], vids[0][1]  # الفيديو الأساسي.
    h, w = base[0].shape[:2]  # الحجم.
    tracks = [[(lab[t][1] if t < len(lab) and lab[t] else None) for t in range(n)] for lab in labels]  # المربعات لكل إطار.
    shifts = [0.0]  # الفيديو الأساسي بدون إزاحة.
    for k in range(1, len(parts)):  # كل جسم ملصوق.
        shifted = [[None if b is None else np.array([b[0] + s, b[1], b[2], b[3]]) for b in tr] for tr, s in zip(tracks[:k], shifts)]  # الأجسام اللي قبله بعد إزاحتها.
        shifts.append(best_shift(tracks[k], shifted, w))  # إزاحته.
    out.mkdir(parents=True, exist_ok=True)  # مجلد الناتج.
    tmp = out / f"{name}.mp4"  # الفيديو الناتج.
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))  # الكاتب.
    gt = []  # الملصقات: لكل إطار قائمة (الفئة، x1, y1, x2, y2).
    for t in range(n):  # لكل إطار.
        frame = base[t].copy()  # الإطار الأساسي.
        rows = []  # أجسام الإطار.
        for k in range(len(parts)):  # كل فيديو.
            item = labels[k][t] if t < len(labels[k]) else None  # ملصق الجسم.
            if item is None:  # ما فيه جسم.
                continue  # نتخطى.
            cls, b = item  # الفئة والمربع.
            if k:  # جسم ملصوق.
                paste(frame, vids[k][0][t], b, shifts[k])  # اللصق.
            x = b[0] + shifts[k]  # الموقع الجديد.
            rows.append([cls, round(float(x), 1), round(float(b[1]), 1), round(float(x + b[2]), 1), round(float(b[1] + b[3]), 1)])  # الملصق.
        writer.write(frame)  # نكتب الإطار.
        gt.append(rows)  # نحفظ الملصقات.
    writer.release()  # إغلاق.
    (out / f"{name}_GT.json").write_text(json.dumps({"sources": parts, "shifts_px": shifts, "frames": gt}))  # الملصقات.
    print(f"{name}: {n} frames, objects per frame up to {max(len(r) for r in gt)}")  # ملخص.


def main():  # نقطة البداية.
    ap = argparse.ArgumentParser(description="Build composite multi-object test videos from Halmstad samples.")  # الأوامر.
    ap.add_argument("--samples", type=Path, default=Path("samples"))  # مجلد الفيديوهات.
    ap.add_argument("--out", type=Path, default=Path("samples/mixed"))  # مجلد الناتج.
    a = ap.parse_args()  # قراءة الأوامر.
    for name, parts in MIXES.items():  # كل فيديو.
        make(name, parts, a.samples, a.out)  # نصنعه.


if __name__ == "__main__":  # عند التشغيل المباشر.
    main()  # نبدأ.
