# ملف التقييم: يحسب دقة النموذج بطريقة COCO المعروفة، ويستخدمه النظام والمختبر والاختبارات بالطريقة نفسها
# حتى تكون كل الأرقام قابلة للمقارنة. المقاييس: mAP@50 وmAP@50:95 والدقة (Precision) والاسترجاع (Recall) وF1.
import numpy as np  # مكتبة المصفوفات.

from .config import CLASSES  # أسماء الفئات الأربع.

SIZE_BUCKETS = {"tiny": (0, 16), "small": (16, 32), "medium": (32, 96), "large": (96, 1e9)}  # أحجام الأجسام بالبكسل.


def box_iou(a, b):  # نسبة التداخل IoU بين كل مربعين = مساحة التقاطع ÷ مساحة الاتحاد.
    a = np.asarray(a, np.float32).reshape(-1, 4)  # المربعات الأولى.
    b = np.asarray(b, np.float32).reshape(-1, 4)  # المربعات الثانية.
    if len(a) == 0 or len(b) == 0:  # قائمة فارغة.
        return np.zeros((len(a), len(b)), dtype=np.float32)  # جدول أصفار.
    tl = np.maximum(a[:, None, :2], b[None, :, :2])  # الزاوية العليا اليسرى للتقاطع.
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])  # الزاوية السفلى اليمنى للتقاطع.
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)  # مساحة التقاطع.
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)  # مساحات المربعات الأولى.
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)  # مساحات المربعات الثانية.
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)  # التقاطع ÷ الاتحاد (1 = تطابق تام).


def _ap101(rec, prec):  # متوسط الدقة AP بطريقة COCO عند 101 مستوى استرجاع (0، 0.01، ...، 1).
    if len(rec) == 0:  # لا توجد كشوف.
        return 0.0  # الدقة صفر.
    envelope = np.maximum.accumulate(prec[::-1])[::-1]  # أفضل دقة وصلنا لها عند كل استرجاع أو أعلى منه.
    levels = np.linspace(0, 1, 101)  # مستويات الاسترجاع الـ101.
    idx = np.searchsorted(rec, levels, side="left")  # أول نقطة تصل لكل مستوى.
    q = np.zeros(101)  # الدقة عند كل مستوى.
    ok = idx < len(rec)  # المستويات التي وصلنا لها.
    q[ok] = envelope[idx[ok]]  # نأخذ أفضل دقة عندها.
    return float(q.mean())  # المتوسط = AP.


def evaluate_detections(gts, preds, area_range=(0, 1e9), image_ids=None, iou_thrs=np.linspace(0.5, 0.95, 10)):  # الدالة الأساسية للتقييم.
    ids = list(gts) if image_ids is None else list(image_ids)  # الصور (أو الإطارات) التي نقيّمها.
    nc = len(CLASSES)  # عدد الفئات.
    lo, hi = area_range  # مدى حجم الأجسام المقيّمة (للتقييم حسب الحجم).
    T = len(iou_thrs)  # عشرة حدود تداخل من 0.5 إلى 0.95.
    recs = {c: [[] for _ in range(T)] for c in range(nc)}  # لكل فئة وكل حد: قائمة (الثقة، صحيح أم لا، يُتجاهل أم لا).
    npos = np.zeros(nc, int)  # عدد الأجسام الحقيقية لكل فئة.
    empty = (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))  # قيمة فارغة للصورة بدون أجسام.
    for iid in ids:  # لكل صورة.
        gb, gc = (np.asarray(x) for x in gts.get(iid, empty)[:2])  # الملصقات الصحيحة: المربعات والفئات.
        gb = gb.reshape(-1, 4)  # شكل المصفوفة (N, 4).
        pb, pc, ps = (np.asarray(x) for x in preds.get(iid, empty))  # الكشوف: المربعات والفئات والثقة.
        pb = pb.reshape(-1, 4)  # شكل المصفوفة.
        gsz = np.sqrt(np.prod(gb[:, 2:] - gb[:, :2], axis=1)) if len(gb) else np.zeros(0)  # حجم كل ملصق (جذر المساحة).
        psz = np.sqrt(np.prod(np.clip(pb[:, 2:] - pb[:, :2], 0, None), axis=1)) if len(pb) else np.zeros(0)  # حجم كل كشف.
        for c in range(nc):  # لكل فئة.
            gi = np.where(gc == c)[0]  # ملصقات هذه الفئة.
            di = np.where(pc == c)[0]  # كشوف هذه الفئة.
            g_ign = (gsz[gi] < lo) | (gsz[gi] >= hi)  # الملصقات خارج مدى الحجم تُتجاهل.
            npos[c] += int((~g_ign).sum())  # عدد الأجسام المحسوبة.
            if len(di) == 0:  # لا كشوف لهذه الفئة.
                continue  # ننتقل.
            di = di[np.argsort(-ps[di], kind="stable")]  # ترتيب الكشوف من الأعلى ثقة.
            iou = box_iou(pb[di], gb[gi])  # التداخل بين الكشوف والملصقات.
            d_out = (psz[di] < lo) | (psz[di] >= hi)  # الكشوف خارج مدى الحجم.
            for t, thr in enumerate(iou_thrs):  # لكل حد تداخل.
                matched = np.zeros(len(gi), bool)  # الملصقات التي طابقها كشف.
                for k in range(len(di)):  # لكل كشف.
                    best, best_iou, best_ign = -1, thr, True  # أفضل ملصق مطابق.
                    for j in range(len(gi)):  # نبحث في الملصقات.
                        if matched[j] or iou[k, j] < thr:  # مستخدم أو تداخل قليل.
                            continue  # نتجاوزه.
                        ign = g_ign[j]  # هل هذا الملصق متجاهل.
                        if (best_ign and not ign) or (ign == best_ign and iou[k, j] >= best_iou):  # نفضّل غير المتجاهل والأعلى تداخلاً.
                            best, best_iou, best_ign = j, iou[k, j], ign  # أفضل مطابقة حتى الآن.
                    if best >= 0:  # وجدنا ملصقاً.
                        matched[best] = True  # نعلّمه مستخدماً.
                        recs[c][t].append((ps[di[k]], 1, bool(g_ign[best])))  # كشف صحيح.
                    else:  # لم نجد.
                        recs[c][t].append((ps[di[k]], 0, bool(d_out[k])))  # كشف خاطئ.
    ap = np.full((nc, T), np.nan)  # جدول AP لكل فئة وكل حد.
    curves = {}  # منحنيات الدقة لكل فئة عند حد 0.5.
    for c in range(nc):  # لكل فئة.
        if npos[c] == 0:  # لا أجسام لهذه الفئة.
            continue  # لا تُحسب.
        for t in range(T):  # لكل حد.
            r = [x for x in recs[c][t] if not x[2]]  # الكشوف غير المتجاهلة.
            if not r:  # لا كشوف.
                ap[c, t] = 0.0  # AP صفر.
                continue  # ننتقل.
            r.sort(key=lambda x: -x[0])  # ترتيب حسب الثقة.
            tp = np.cumsum([x[1] for x in r])  # عدد الكشوف الصحيحة تراكمياً.
            fp = np.cumsum([1 - x[1] for x in r])  # عدد الكشوف الخاطئة تراكمياً.
            rec = tp / npos[c]  # الاسترجاع: نسبة الأجسام التي اكتُشفت.
            prec = tp / np.maximum(tp + fp, 1e-9)  # الدقة: نسبة الكشوف الصحيحة.
            ap[c, t] = _ap101(rec, prec)  # AP لهذه الفئة وهذا الحد.
            if t == 0:  # عند حد 0.5.
                curves[c] = (np.array([x[0] for x in r]), tp, fp)  # نحفظ المنحنى لحساب F1.
    best = dict(precision=float("nan"), recall=float("nan"), f1=float("nan"), conf=float("nan"))  # أفضل F1 وحد ثقته.
    valid = [c for c in range(nc) if npos[c] > 0]  # الفئات الموجودة في البيانات.
    if valid:  # إذا وُجدت.
        best_f1 = -1.0  # أفضل F1 حتى الآن.
        for th in np.linspace(0.01, 0.99, 99):  # نجرب حدود ثقة من 1% إلى 99%.
            P, R = [], []  # الدقة والاسترجاع لكل فئة.
            for c in valid:  # لكل فئة.
                if c not in curves:  # لا كشوف لها.
                    P.append(0.0)  # دقة صفر.
                    R.append(0.0)  # استرجاع صفر.
                    continue  # ننتقل.
                sc, tp, fp = curves[c]  # منحنى الفئة.
                k = int((sc >= th).sum())  # عدد الكشوف فوق الحد.
                if k == 0:  # لا كشوف فوق الحد.
                    P.append(0.0)  # دقة صفر.
                    R.append(0.0)  # استرجاع صفر.
                    continue  # ننتقل.
                P.append(tp[k - 1] / (tp[k - 1] + fp[k - 1]))  # الدقة عند هذا الحد.
                R.append(tp[k - 1] / npos[c])  # الاسترجاع عند هذا الحد.
            p, r_ = float(np.mean(P)), float(np.mean(R))  # المتوسط على الفئات.
            f1 = 2 * p * r_ / (p + r_ + 1e-9)  # F1 = المتوسط التوافقي للدقة والاسترجاع.
            if f1 > best_f1:  # أفضل من السابق.
                best_f1, best = f1, dict(precision=p, recall=r_, f1=f1, conf=float(th))  # نحفظه.
    with np.errstate(all="ignore"):  # نخفي تحذيرات المتوسط على قيم فارغة.
        return dict(map50=float(np.nanmean(ap[:, 0])) if valid else float("nan"),  # mAP@50: متوسط AP عند تداخل 50%.
                    map50_95=float(np.nanmean(ap)) if valid else float("nan"),  # mAP@50:95: متوسط AP عند كل الحدود.
                    per_class={CLASSES[c]: dict(ap50=float(ap[c, 0]), ap50_95=float(np.nanmean(ap[c])),  # AP لكل فئة،
                                                instances=int(npos[c])) for c in valid},  # وعدد أجسامها.
                    instances=int(npos.sum()), images=len(ids), **best)  # المجموع وعدد الصور وأفضل F1.


def evaluate_by_size(gts, preds, image_ids=None):  # التقييم لكل حجم أجسام على حدة.
    return {name: evaluate_detections(gts, preds, area_range=rng, image_ids=image_ids)  # تقييم الحجم،
            for name, rng in SIZE_BUCKETS.items()}  # لكل الأحجام الأربعة.


def counts_at_threshold(gts, preds, conf=0.25, iou_thr=0.5):  # عدّ بسيط عند حد ثقة واحد (ما يراه الأدمن فعلاً).
    tp = fp = fn = 0  # الصحيح والخاطئ والفائت.
    empty = (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))  # قيمة فارغة.
    for iid in set(gts) | set(preds):  # كل الصور.
        gb, gc = (np.asarray(x) for x in gts.get(iid, empty)[:2])  # الملصقات.
        pb, pc, ps = (np.asarray(x) for x in preds.get(iid, empty))  # الكشوف.
        keep = ps >= conf  # نبقي الكشوف التي ثقتها 25% أو أكثر.
        pb, pc = pb.reshape(-1, 4)[keep], pc[keep]  # الكشوف المقبولة.
        iou = box_iou(gb.reshape(-1, 4), pb)  # التداخل.
        used = set()  # الكشوف المستخدمة.
        for g in range(len(gc)):  # لكل ملصق.
            cand = [j for j in np.argsort(-iou[g]) if j not in used and iou[g, j] >= iou_thr and pc[j] == gc[g]]  # كشف بنفس الفئة وتداخل كافٍ.
            if cand:  # وُجد.
                used.add(cand[0])  # نستخدمه.
                tp += 1  # كشف صحيح.
            else:  # لم يوجد.
                fn += 1  # جسم فائت.
        fp += len(pc) - len(used)  # الكشوف التي لم تطابق أي جسم.
    p = tp / (tp + fp) if tp + fp else 0.0  # الدقة.
    r = tp / (tp + fn) if tp + fn else 0.0  # الاسترجاع.
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)  # النتيجة.
