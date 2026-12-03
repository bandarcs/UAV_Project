# ملف التقييم: يحسب دقة النموذج بطريقة COCO المعروفة، ويستخدمه النظام والمختبر والاختبارات بالطريقة نفسها
# حتى تكون كل الأرقام قابلة للمقارنة. المقاييس: mAP@50 وmAP@50:95 والدقة والاسترجاع وF1.
"""COCO-style evaluation shared by the runtime, the lab and the tests.

Every model is scored with the same protocol: IoU 0.5 and 0.5:0.95, 101-point AP, and
precision / recall / F1 at the confidence that maximises mean F1.
"""

from __future__ import annotations

import numpy as np

from .config import CLASSES

SIZE_BUCKETS = {"tiny": (0, 16), "small": (16, 32), "medium": (32, 96), "large": (96, 1e9)}  # تقسيم الأجسام حسب الحجم بالبكسل: صغير جداً، صغير، متوسط، كبير.


# نسبة التداخل IoU بين كل مربعين = مساحة التقاطع ÷ مساحة الاتحاد.
# تساوي 1 إذا تطابق المربعان، و0 إذا لم يتقاطعا.
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (N, 4) and b (M, 4) in xyxy pixels."""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


# متوسط الدقة AP بطريقة COCO: نأخذ 101 مستوى للاسترجاع (0، 0.01، ...، 1)
# وعند كل مستوى أفضل دقة وصلنا لها، ثم نحسب المتوسط.
def _ap101(rec: np.ndarray, prec: np.ndarray) -> float:
    """COCO 101-point AP: at each recall level r, the best precision reached at recall >= r."""
    if len(rec) == 0:
        return 0.0
    envelope = np.maximum.accumulate(prec[::-1])[::-1]
    levels = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, levels, side="left")
    q = np.zeros(101)
    ok = idx < len(rec)
    q[ok] = envelope[idx[ok]]
    return float(q.mean())


# الدالة الأساسية للتقييم. تقارن كشوف النموذج بالملصقات الصحيحة صورة صورة:
# الكشف صحيح (TP) إذا كانت فئته صحيحة وتداخله مع ملصق غير مستخدم ≥ الحد، وإلا فهو خاطئ (FP).
# تُحسب AP لكل فئة عند عشرة حدود تداخل (0.5 إلى 0.95)، ثم mAP هو متوسطها.
def evaluate_detections(gts: dict, preds: dict, area_range=(0, 1e9), image_ids=None,
                        iou_thrs=np.linspace(0.5, 0.95, 10)) -> dict:
    """gts / preds: {image_id: (boxes Nx4 xyxy, classes N[, scores N])}.

    Objects whose sqrt(area) falls outside area_range are ignored (COCO convention).
    """
    ids = list(gts) if image_ids is None else list(image_ids)
    nc = len(CLASSES)
    lo, hi = area_range
    T = len(iou_thrs)
    recs = {c: [[] for _ in range(T)] for c in range(nc)}  # (score, tp, ignore)
    npos = np.zeros(nc, int)  # عدد الأجسام الحقيقية لكل فئة.
    empty = (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))
    for iid in ids:
        gb, gc = (np.asarray(x) for x in gts.get(iid, empty)[:2])
        gb = gb.reshape(-1, 4)
        pb, pc, ps = (np.asarray(x) for x in preds.get(iid, empty))
        pb = pb.reshape(-1, 4)
        gsz = np.sqrt(np.prod(gb[:, 2:] - gb[:, :2], axis=1)) if len(gb) else np.zeros(0)
        psz = np.sqrt(np.prod(np.clip(pb[:, 2:] - pb[:, :2], 0, None), axis=1)) if len(pb) else np.zeros(0)
        for c in range(nc):
            gi = np.where(gc == c)[0]
            di = np.where(pc == c)[0]
            g_ign = (gsz[gi] < lo) | (gsz[gi] >= hi)
            npos[c] += int((~g_ign).sum())
            if len(di) == 0:
                continue
            di = di[np.argsort(-ps[di], kind="stable")]  # ترتيب الكشوف من الأعلى ثقة إلى الأقل.
            iou = box_iou(pb[di], gb[gi])
            d_out = (psz[di] < lo) | (psz[di] >= hi)
            for t, thr in enumerate(iou_thrs):  # لكل حد تداخل من 0.5 إلى 0.95.
                matched = np.zeros(len(gi), bool)
                for k in range(len(di)):
                    best, best_iou, best_ign = -1, thr, True
                    for j in range(len(gi)):
                        if matched[j] or iou[k, j] < thr:
                            continue
                        ign = g_ign[j]
                        if (best_ign and not ign) or (ign == best_ign and iou[k, j] >= best_iou):
                            best, best_iou, best_ign = j, iou[k, j], ign
                    if best >= 0:
                        matched[best] = True
                        recs[c][t].append((ps[di[k]], 1, bool(g_ign[best])))  # كشف صحيح.
                    else:
                        recs[c][t].append((ps[di[k]], 0, bool(d_out[k])))  # كشف خاطئ.
    ap = np.full((nc, T), np.nan)
    curves = {}
    for c in range(nc):
        if npos[c] == 0:
            continue
        for t in range(T):
            r = [x for x in recs[c][t] if not x[2]]
            if not r:
                ap[c, t] = 0.0
                continue
            r.sort(key=lambda x: -x[0])
            tp = np.cumsum([x[1] for x in r])
            fp = np.cumsum([1 - x[1] for x in r])
            rec = tp / npos[c]  # الاسترجاع: نسبة الأجسام الحقيقية التي اكتُشفت.
            prec = tp / np.maximum(tp + fp, 1e-9)  # الدقة: نسبة الكشوف الصحيحة من كل الكشوف.
            ap[c, t] = _ap101(rec, prec)
            if t == 0:
                curves[c] = (np.array([x[0] for x in r]), tp, fp)
    # البحث عن حد الثقة الذي يعطي أعلى F1 (متوسط بين الدقة والاسترجاع).
    best = dict(precision=float("nan"), recall=float("nan"), f1=float("nan"), conf=float("nan"))
    valid = [c for c in range(nc) if npos[c] > 0]
    if valid:
        best_f1 = -1.0
        for th in np.linspace(0.01, 0.99, 99):
            P, R = [], []
            for c in valid:
                if c not in curves:
                    P.append(0.0)
                    R.append(0.0)
                    continue
                sc, tp, fp = curves[c]
                k = int((sc >= th).sum())
                if k == 0:
                    P.append(0.0)
                    R.append(0.0)
                    continue
                P.append(tp[k - 1] / (tp[k - 1] + fp[k - 1]))
                R.append(tp[k - 1] / npos[c])
            p, r_ = float(np.mean(P)), float(np.mean(R))
            f1 = 2 * p * r_ / (p + r_ + 1e-9)
            if f1 > best_f1:
                best_f1, best = f1, dict(precision=p, recall=r_, f1=f1, conf=float(th))
    with np.errstate(all="ignore"):
        return dict(map50=float(np.nanmean(ap[:, 0])) if valid else float("nan"),  # mAP@50: متوسط AP عند تداخل 50%.
                    map50_95=float(np.nanmean(ap)) if valid else float("nan"),  # mAP@50:95: متوسط AP عند كل الحدود.
                    per_class={CLASSES[c]: dict(ap50=float(ap[c, 0]), ap50_95=float(np.nanmean(ap[c])),
                                                instances=int(npos[c])) for c in valid},
                    instances=int(npos.sum()), images=len(ids), **best)


# التقييم لكل حجم أجسام على حدة، لمعرفة هل النموذج ضعيف مع الأجسام الصغيرة.
def evaluate_by_size(gts: dict, preds: dict, image_ids=None) -> dict:
    return {name: evaluate_detections(gts, preds, area_range=rng, image_ids=image_ids)
            for name, rng in SIZE_BUCKETS.items()}


# عدّ بسيط عند حد ثقة واحد (25%): الكشوف الصحيحة TP والخاطئة FP والأجسام الفائتة FN،
# وهذا ما يراه الأدمن فعلاً على الشاشة.
def counts_at_threshold(gts: dict, preds: dict, conf: float = 0.25, iou_thr: float = 0.5) -> dict:
    """Plain TP / FP / FN counts at one operating point (what the operator actually sees)."""
    tp = fp = fn = 0
    empty = (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))
    for iid in set(gts) | set(preds):
        gb, gc = (np.asarray(x) for x in gts.get(iid, empty)[:2])
        pb, pc, ps = (np.asarray(x) for x in preds.get(iid, empty))
        keep = ps >= conf  # نبقي الكشوف التي ثقتها 25% أو أكثر.
        pb, pc = pb.reshape(-1, 4)[keep], pc[keep]
        iou = box_iou(gb.reshape(-1, 4), pb)
        used = set()
        for g in range(len(gc)):
            cand = [j for j in np.argsort(-iou[g]) if j not in used and iou[g, j] >= iou_thr and pc[j] == gc[g]]
            if cand:
                used.add(cand[0])
                tp += 1
            else:
                fn += 1
        fp += len(pc) - len(used)  # الكشوف التي لم تطابق أي جسم حقيقي.
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)
