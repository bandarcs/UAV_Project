# ملف المتتبّع: يعطي كل جسم رقماً ثابتاً عبر الإطارات.
# يتوقع مكان الجسم في الإطار التالي بمرشح كالمان، ثم يربط الكشوف الجديدة بالمسارات القديمة على مرحلتين
# (الكشوف الواثقة أولاً ثم الضعيفة) بأسلوب ByteTrack. ويحل مشكلتين وجدناهما في الاختبار:
# المسارين المكررين على الجسم نفسه يُدمجان، والمسار المتوقع يُخفى إذا غطّاه مسار مرئي.
from collections import Counter  # عداد لأصوات الفئات.
from dataclasses import dataclass, field  # كلاس بيانات مختصر.

import numpy as np  # مكتبة المصفوفات.

from .evaluation import box_iou  # نسبة التداخل بين المربعات.


def box_ios(a, b):  # نسبة التقاطع إلى مساحة المربع الأصغر (تساوي 1 إذا كان مربع داخل مربع آخر).
    a = np.asarray(a, np.float32).reshape(-1, 4)  # المربعات الأولى (N مربع).
    b = np.asarray(b, np.float32).reshape(-1, 4)  # المربعات الثانية (M مربع).
    if len(a) == 0 or len(b) == 0:  # إذا كانت إحدى القائمتين فارغة.
        return np.zeros((len(a), len(b)), np.float32)  # جدول أصفار.
    tl = np.maximum(a[:, None, :2], b[None, :, :2])  # الزاوية العليا اليسرى للتقاطع.
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])  # الزاوية السفلى اليمنى للتقاطع.
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)  # مساحة التقاطع بين كل مربعين.
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)  # مساحة كل مربع في a.
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)  # مساحة كل مربع في b.
    return inter / (np.minimum(area_a[:, None], area_b[None, :]) + 1e-9)  # التقاطع ÷ مساحة الأصغر.


class KalmanBox:  # مرشح كالمان لمربع واحد: يحفظ المركز والحجم وسرعة تغيّرهما، فيتوقع مكان الجسم القادم.
    def __init__(self, box):  # يبدأ من أول مربع مكتشف.
        cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]  # المركز والعرض والارتفاع.
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], float)  # الحالة: الموقع والحجم، والسرعات تبدأ من صفر.
        self.P = np.diag([10, 10, 10, 10, 1e3, 1e3, 1e3, 1e3]).astype(float)  # عدم اليقين: كبير في السرعة لأننا لا نعرفها.
        self.F = np.eye(8)  # مصفوفة الحركة.
        self.F[:4, 4:] = np.eye(4)  # الموقع الجديد = الموقع القديم + السرعة (سرعة ثابتة).
        self.H = np.eye(4, 8)  # الكاشف يقيس الموقع والحجم فقط، لا السرعة.

    def predict(self):  # خطوة التوقع: تحريك المربع حسب سرعته.
        s = max(self.x[2], self.x[3], 1.0)  # حجم الجسم.
        Q = np.diag([0.05 * s] * 4 + [0.01 * s] * 4) ** 2  # ضوضاء الحركة، تتناسب مع حجم الجسم.
        self.x = self.F @ self.x  # الحالة الجديدة.
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)  # العرض والارتفاع لا يقلان عن بكسل.
        self.P = self.F @ self.P @ self.F.T + Q  # عدم اليقين يزيد مع التوقع.
        return self.box()  # المربع المتوقع.

    def update(self, box):  # خطوة التصحيح: دمج المربع المكتشف مع التوقع.
        z = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]])  # القياس: المركز والحجم.
        s = max(z[2], z[3], 1.0)  # حجم الجسم.
        R = np.diag([0.05 * s] * 4) ** 2  # ضوضاء القياس.
        S = self.H @ self.P @ self.H.T + R  # عدم اليقين الكلي.
        K = self.P @ self.H.T @ np.linalg.inv(S)  # مكسب كالمان: كم نثق بالقياس مقارنة بالتوقع.
        self.x = self.x + K @ (z - self.H @ self.x)  # الحالة المصححة.
        self.P = (np.eye(8) - K @ self.H) @ self.P  # عدم اليقين يقل بعد القياس.

    def box(self):  # المربع الحالي بصيغة (x1, y1, x2, y2).
        cx, cy, w, h = self.x[:4]  # المركز والحجم.
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float32)  # الزوايا.


@dataclass  # كلاس بيانات.
class Track:  # مسار جسم واحد.
    tid: int  # رقم التتبع.
    kf: KalmanBox  # مرشح كالمان الخاص به.
    cls_votes: Counter = field(default_factory=Counter)  # كل كشف يصوّت لفئة، والفئة النهائية الأكثر أصواتاً.
    score: float = 0.0  # ثقة آخر كشف.
    hits: int = 1  # عدد الإطارات التي اكتُشف فيها.
    lost: int = 0  # عدد الإطارات المتتالية التي لم يُكتشف فيها.
    confirmed: bool = False  # لا يظهر إلا بعد اكتشافه مرتين، حتى لا تظهر كشوف عابرة خاطئة.
    matched_now: bool = True  # هل اكتُشف في الإطار الحالي.
    last_box: np.ndarray = None  # آخر مربع اكتُشف فعلاً (للتعرّف على الجسم إذا رجع بعد اختفاء).

    @property  # تُقرأ مثل متغير.
    def cls(self):  # فئة المسار.
        return self.cls_votes.most_common(1)[0][0]  # الفئة الأكثر تصويتاً.


class Tracker:  # المتتبّع: يدير كل المسارات.
    def __init__(self, high=0.5, low=0.1, iou_match=0.3, max_lost=150, min_hits=2, duplicate_ios=0.7):  # الإعدادات.
        self.high, self.low, self.iou_match = high, low, iou_match  # حد الكشف الواثق 50%، والضعيف 10%، وأقل تداخل للربط 30%.
        self.max_lost, self.min_hits, self.duplicate_ios = max_lost, min_hits, duplicate_ios  # الحذف بعد 150 إطاراً (5 ثواني)، والتأكيد بعد كشفين، والتكرار عند 70%.
        self.tracks = []  # المسارات الحالية.
        self.next_id = 1  # رقم التتبع القادم.
        self.total_created = 0  # عدد المسارات التي أُنشئت.
        self.merged_duplicates = 0  # عدد المسارات المكررة التي دُمجت.

    def _assign(self, tracks, boxes):  # تربط المسارات بالكشوف بحيث يكون مجموع التداخل أكبر ما يمكن.
        from scipy.optimize import linear_sum_assignment  # الطريقة الهنغارية لأفضل توزيع.

        if not tracks or len(boxes) == 0:  # لا يوجد ما نربطه.
            return [], list(range(len(tracks))), list(range(len(boxes)))  # لا روابط، والكل غير مربوط.
        iou = box_iou(np.array([t.kf.box() for t in tracks]), boxes)  # التداخل بين كل مسار وكل كشف.
        r, c = linear_sum_assignment(-iou)  # أفضل توزيع (السالب لأن الدالة تبحث عن الأصغر).
        m = [(i, j) for i, j in zip(r, c) if iou[i, j] >= self.iou_match]  # نقبل الربط إذا كان التداخل 30% أو أكثر.
        mi, mj = {i for i, _ in m}, {j for _, j in m}  # المسارات والكشوف المربوطة.
        return m, [i for i in range(len(tracks)) if i not in mi], [j for j in range(len(boxes)) if j not in mj]  # الروابط والباقي.

    def predict_only(self):  # إطار متخطى: لا يوجد كشف، فنحرك المسارات بالتوقع فقط.
        for t in self.tracks:  # لكل مسار.
            t.kf.predict()  # توقع مكانه.
            t.matched_now = False  # لم يُكتشف في هذا الإطار.
        return self.outputs(predicted=True)  # المسارات كلها متوقعة.

    def update(self, boxes, scores, cls):  # إطار محلل: نربط الكشوف بالمسارات وننشئ مسارات للأجسام الجديدة.
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)  # المربعات.
        scores = np.asarray(scores, np.float32).reshape(-1)  # الثقة.
        cls = np.asarray(cls, int).reshape(-1)  # الفئات.
        for t in self.tracks:  # لكل مسار.
            t.kf.predict()  # نتوقع مكانه أولاً.
            t.matched_now = False  # لم يُربط بعد.
        hi, lo = scores >= self.high, (scores >= self.low) & (scores < self.high)  # كشوف واثقة (50% فأكثر) وضعيفة (10% إلى 50%).
        recent = [t for t in self.tracks if t.lost <= 30]  # مسارات شفناها خلال آخر 30 إطاراً.
        for t in self.tracks:  # المسارات المختفية من فترة أطول...
            if t.lost > 30:  # ...ما تدخل المرحلتين الأولى والثانية،
                t.lost += 1  # ...وتنتظر المرحلة الثالثة.
        m, ut, ud = self._assign(recent, boxes[hi])  # المرحلة الأولى: الكشوف الواثقة.
        hi_idx = np.where(hi)[0]  # أرقام الكشوف الواثقة.
        for i, j in m:  # كل ربط.
            self._hit(recent[i], boxes[hi_idx[j]], scores[hi_idx[j]], cls[hi_idx[j]])  # نحدّث المسار.
        rest = [recent[i] for i in ut]  # المرحلة الثانية: المسارات التي لم تُربط...
        lo_idx = np.where(lo)[0]  # ...نحاول ربطها بالكشوف الضعيفة.
        m2, ut2, _ = self._assign(rest, boxes[lo])  # الربط.
        for i, j in m2:  # كل ربط.
            self._hit(rest[i], boxes[lo_idx[j]], scores[lo_idx[j]], cls[lo_idx[j]])  # نحدّث المسار.
        for i in ut2:  # مسارات لم تجد أي كشف.
            rest[i].lost += 1  # نزيد عداد الفقدان.
        ud = self._reconnect([hi_idx[j] for j in ud], boxes, scores, cls)  # المرحلة الثالثة: جسم رجع بعد اختفاء ياخذ رقمه القديم.
        for k in ud:  # كشوف واثقة ما ارتبطت بأي مسار = أجسام جديدة.
            self.tracks.append(Track(self.next_id, KalmanBox(boxes[k]), Counter({int(cls[k]): 1}), float(scores[k]), last_box=boxes[k].copy()))  # مسار جديد.
            self.next_id += 1  # الرقم القادم.
            self.total_created += 1  # عدّ المسار.
        self._merge_duplicates()  # دمج المسارات المكررة على الجسم نفسه.
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]  # حذف المسارات المفقودة منذ أكثر من 150 إطاراً.
        return self.outputs()  # المسارات للرسم والحفظ.

    def _reconnect(self, det_idx, boxes, scores, cls):  # جسم صغير أو مختفي لحظات: نربطه بالمسار القريب من آخر مكان شفناه فيه.
        from scipy.optimize import linear_sum_assignment  # الطريقة الهنغارية لأفضل توزيع.

        waiting = [t for t in self.tracks if not t.matched_now and t.last_box is not None]  # مسارات ما لقت كشف في هذا الإطار.
        if not waiting or not det_idx:  # ما فيه شي نربطه.
            return det_idx  # كل الكشوف أجسام جديدة.
        old = np.array([t.last_box for t in waiting])  # آخر مكان لكل مسار.
        new = boxes[det_idx]  # الكشوف الجديدة.
        oc, nc = (old[:, :2] + old[:, 2:]) / 2, (new[:, :2] + new[:, 2:]) / 2  # مراكز المربعات.
        dist = np.linalg.norm(oc[:, None] - nc[None], axis=2)  # المسافة بين كل مسار وكل كشف.
        size = np.linalg.norm(old[:, 2:] - old[:, :2], axis=1)  # قطر مربع كل مسار.
        lost = np.array([t.lost for t in waiting])  # كم إطار اختفى كل مسار.
        gate = np.minimum(1.5 * size + 3.0 * lost, 150.0)[:, None]  # أبعد مسافة مقبولة: تكبر كل ما طال الاختفاء.
        same = np.array([[t.cls == int(cls[k]) for k in det_idx] for t in waiting])  # نفس الفئة فقط.
        ok = (dist <= gate) & same  # قريب ونفس الفئة.
        r, c = linear_sum_assignment(np.where(ok, dist, 1e6))  # أقرب توزيع.
        used = set()  # الكشوف اللي ارتبطت.
        for i, j in zip(r, c):  # كل ربط.
            if ok[i, j]:  # قريب ونفس الفئة.
                t, k = waiting[i], det_idx[j]  # المسار والكشف.
                if t.lost > 5:  # اختفى فترة: سرعته القديمة ما عادت صحيحة.
                    t.kf = KalmanBox(boxes[k])  # نبدأ التوقع من مكانه الجديد.
                    t.hits, t.confirmed = 0, False  # يرجع يظهر بعد كشفين، مثل أي جسم جديد، بس برقمه القديم.
                self._hit(t, boxes[k], scores[k], cls[k])  # نفس الرقم القديم.
                used.add(k)  # نعلّمه.
        return [k for k in det_idx if k not in used]  # الباقي أجسام جديدة.

    def _hit(self, t, box, score, c):  # تحديث مسار وجد كشفاً.
        t.kf.update(box)  # تصحيح الموقع.
        t.last_box = np.asarray(box, np.float32).copy()  # آخر مكان شفناه فيه.
        t.cls_votes[int(c)] += 1  # صوت للفئة.
        t.score, t.hits, t.lost, t.matched_now = float(score), t.hits + 1, 0, True  # الثقة، وعدد الكشوف، وتصفير الفقدان.
        t.confirmed = t.confirmed or t.hits >= self.min_hits  # يتأكد المسار بعد كشفين.

    def _merge_duplicates(self):  # مساران على الجسم نفسه (تداخل 70% فأكثر): نبقي الأقدم ونعطيه أصوات الآخر.
        live = [t for t in self.tracks if t.matched_now]  # المسارات المكتشفة في هذا الإطار.
        if len(live) < 2:  # لا يوجد ما ندمجه.
            return  # نخرج.
        ios = box_ios(np.array([t.kf.box() for t in live]), np.array([t.kf.box() for t in live]))  # التداخل بين كل مسارين.
        removed = set()  # أرقام المسارات المحذوفة.
        order = sorted(range(len(live)), key=lambda i: (-live[i].hits, live[i].tid))  # الأكثر كشوفاً ثم الأقدم أولاً.
        for a in order:  # كل مسار.
            if live[a].tid in removed:  # حُذف سابقاً.
                continue  # نتجاوزه.
            for b in order:  # نقارنه بالبقية.
                if b == a or live[b].tid in removed or ios[a, b] < self.duplicate_ios:  # نفسه، أو محذوف، أو تداخل قليل.
                    continue  # ليس مكرراً.
                live[a].cls_votes.update(live[b].cls_votes)  # ننقل الأصوات للمسار الباقي.
                removed.add(live[b].tid)  # نحذف المكرر.
                self.merged_duplicates += 1  # نعدّه.
        if removed:  # إذا حُذف شيء.
            self.tracks = [t for t in self.tracks if t.tid not in removed]  # نزيله من القائمة.

    def outputs(self, predicted=False):  # تجهيز المسارات للرسم: المؤكدة فقط، والمتوقع يُخفى إذا غطّاه مسار مرئي.
        out = []  # النتيجة.
        for t in self.tracks:  # لكل مسار.
            if t.confirmed and t.lost <= 2:  # مؤكد ولم يُفقد أكثر من إطارين.
                out.append(dict(id=t.tid, cls=t.cls, box=t.kf.box(),  # الرقم والفئة والمربع،
                                score=t.score * (0.9 if predicted or t.lost else 1.0),  # والثقة (أقل قليلاً إذا كان متوقعاً)،
                                predicted=bool(predicted or t.lost > 0)))  # وهل هو متوقع.
        measured = [o for o in out if not o["predicted"]]  # المسارات المكتشفة فعلاً.
        if measured:  # إذا وُجدت.
            boxes = np.array([o["box"] for o in measured])  # مربعاتها.
            out = [o for o in out if not o["predicted"] or box_ios(o["box"][None], boxes).max() < 0.3]  # نخفي المتوقع المغطى.
        return out  # المسارات النهائية.
