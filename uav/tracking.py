"""Multi-object tracker: constant-velocity Kalman filter + two-stage (ByteTrack-style) association.

The tracker is independent of the detector, so track IDs survive model switches and skipped frames.
Two fixes found in the audit are built in:
  * duplicate tracks on one object are merged (intersection over the smaller box),
  * a track that is only predicted is hidden while a measured track covers the same object.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .evaluation import box_iou


def box_ios(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over the smaller box, (N, M). 1.0 when one box lies inside the other."""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (np.minimum(area_a[:, None], area_b[None, :]) + 1e-9)


class KalmanBox:
    """Constant-velocity Kalman filter on (cx, cy, w, h)."""

    def __init__(self, box):
        cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], float)
        self.P = np.diag([10, 10, 10, 10, 1e3, 1e3, 1e3, 1e3]).astype(float)
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def predict(self):
        s = max(self.x[2], self.x[3], 1.0)
        Q = np.diag([0.05 * s] * 4 + [0.01 * s] * 4) ** 2
        self.x = self.F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = self.F @ self.P @ self.F.T + Q
        return self.box()

    def update(self, box):
        z = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]])
        s = max(z[2], z[3], 1.0)
        R = np.diag([0.05 * s] * 4) ** 2
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float32)


@dataclass
class Track:
    tid: int
    kf: KalmanBox
    cls_votes: Counter = field(default_factory=Counter)
    score: float = 0.0
    hits: int = 1
    age: int = 0
    lost: int = 0
    confirmed: bool = False
    matched_now: bool = True

    @property
    def cls(self) -> int:
        return self.cls_votes.most_common(1)[0][0]


class Tracker:
    def __init__(self, high=0.5, low=0.1, iou_match=0.3, max_lost=30, min_hits=2, duplicate_ios=0.7):
        self.high, self.low, self.iou_match = high, low, iou_match
        self.max_lost, self.min_hits, self.duplicate_ios = max_lost, min_hits, duplicate_ios
        self.tracks: list[Track] = []
        self.next_id = 1
        self.total_created = 0
        self.merged_duplicates = 0

    def _assign(self, tracks, boxes):
        from scipy.optimize import linear_sum_assignment

        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        iou = box_iou(np.array([t.kf.box() for t in tracks]), boxes)
        r, c = linear_sum_assignment(-iou)
        m = [(i, j) for i, j in zip(r, c) if iou[i, j] >= self.iou_match]
        mi, mj = {i for i, _ in m}, {j for _, j in m}
        return m, [i for i in range(len(tracks)) if i not in mi], [j for j in range(len(boxes)) if j not in mj]

    def predict_only(self):
        """Skipped frame: advance every track with the motion model only."""
        for t in self.tracks:
            t.kf.predict()
            t.age += 1
            t.matched_now = False
        return self.outputs(predicted=True)

    def update(self, boxes, scores, cls):
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        scores = np.asarray(scores, np.float32).reshape(-1)
        cls = np.asarray(cls, int).reshape(-1)
        for t in self.tracks:
            t.kf.predict()
            t.age += 1
            t.matched_now = False
        hi, lo = scores >= self.high, (scores >= self.low) & (scores < self.high)
        m, ut, ud = self._assign(self.tracks, boxes[hi])           # stage 1: confident detections  المرحلة الأولى: الكشوف الواثقة.
        hi_idx = np.where(hi)[0]
        for i, j in m:
            self._hit(self.tracks[i], boxes[hi_idx[j]], scores[hi_idx[j]], cls[hi_idx[j]])
        rest = [self.tracks[i] for i in ut]                          # stage 2: weak detections rescue tracks  المرحلة الثانية: الكشوف الضعيفة تنقذ المسارات.
        lo_idx = np.where(lo)[0]
        m2, ut2, _ = self._assign(rest, boxes[lo])
        for i, j in m2:
            self._hit(rest[i], boxes[lo_idx[j]], scores[lo_idx[j]], cls[lo_idx[j]])
        for i in ut2:
            rest[i].lost += 1
        for j in ud:                                                 # new tracks from unmatched confident boxes
            k = hi_idx[j]
            self.tracks.append(Track(self.next_id, KalmanBox(boxes[k]), Counter({int(cls[k]): 1}), float(scores[k])))
            self.next_id += 1
            self.total_created += 1
        self._merge_duplicates()
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]
        return self.outputs()

    def _hit(self, t, box, score, c):
        t.kf.update(box)
        t.cls_votes[int(c)] += 1
        t.score, t.hits, t.lost, t.matched_now = float(score), t.hits + 1, 0, True
        t.confirmed = t.confirmed or t.hits >= self.min_hits

    def _merge_duplicates(self):
        """Two measured tracks covering the same object: keep the older one, give it the votes."""
        live = [t for t in self.tracks if t.matched_now]
        if len(live) < 2:
            return
        ios = box_ios(np.array([t.kf.box() for t in live]), np.array([t.kf.box() for t in live]))
        removed = set()
        order = sorted(range(len(live)), key=lambda i: (-live[i].hits, live[i].tid))
        for a in order:
            if live[a].tid in removed:
                continue
            for b in order:
                if b == a or live[b].tid in removed or ios[a, b] < self.duplicate_ios:
                    continue
                live[a].cls_votes.update(live[b].cls_votes)
                removed.add(live[b].tid)
                self.merged_duplicates += 1
        if removed:
            self.tracks = [t for t in self.tracks if t.tid not in removed]

    def outputs(self, predicted=False):
        out = []
        for t in self.tracks:
            if t.confirmed and t.lost <= 2:
                out.append(dict(id=t.tid, cls=t.cls, box=t.kf.box(),
                                score=t.score * (0.9 if predicted or t.lost else 1.0),
                                predicted=bool(predicted or t.lost > 0)))
        measured = [o for o in out if not o["predicted"]]
        if measured:  # hide a predicted ghost that overlaps an object we can actually see
            boxes = np.array([o["box"] for o in measured])
            out = [o for o in out if not o["predicted"] or box_ios(o["box"][None], boxes).max() < 0.3]
        return out
