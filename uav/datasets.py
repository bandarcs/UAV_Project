# ملف قراءة الملصقات: ملصقات Halmstad محفوظة بصيغة MATLAB لا تقرؤها مكتبة scipy مباشرة،
# فكتبنا قارئاً خاصاً يفك محتوى الملف ويستخرج مربع كل جسم في كل إطار.
"""Ground-truth readers used to score a video automatically.

Halmstad Drone Detection dataset: each video has a MATLAB groundTruth file (<video>_LABELS.mat).
The file stores a MATLAB object, which scipy cannot decode directly, so the MAT5 subsystem is parsed here.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .config import CLASS_ID

# ترتيب الفئات داخل ملفات Halmstad.
HALMSTAD_COLUMNS = ["airplane", "bird", "drone", "helicopter"]  # column order inside the label files
_MI = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8"}  # أنواع الأرقام في صيغة MATLAB وما يقابلها في numpy.


# تقرأ عناصر ملف MATLAB واحداً بعد الآخر: كل عنصر له نوع وطول ثم البيانات.
def _mat_tags(buf, pos, end):
    while pos + 8 <= end:
        t, n = struct.unpack_from("<II", buf, pos)
        if t >> 16:  # small data element
            n = t >> 16
            t &= 0xFFFF
            yield t, buf[pos + 4:pos + 4 + n]
            pos += 8
            continue
        yield t, buf[pos + 8:pos + 8 + n]
        pos += 8 + n + ((8 - n % 8) % 8)


# تفك مصفوفة MATLAB: إذا كانت أرقاماً تُحفظ، وإذا كانت خلايا أو كائناً ندخل داخلها ونكمل.
def _mat_matrix(data, out, depth):
    sub = list(_mat_tags(data, 0, len(data)))
    if len(sub) < 2:
        return
    cls = struct.unpack_from("<I", sub[0][1], 0)[0] & 0xFF
    dims = np.frombuffer(sub[1][1], dtype="<i4")
    if cls in range(6, 16):  # numeric array
        t, d = sub[3] if len(sub) > 3 else sub[-1]
        if t in _MI:
            arr = np.frombuffer(d, dtype="<" + _MI[t])
            if arr.size == int(np.prod(dims)):
                out.append((depth, tuple(int(x) for x in dims), arr.reshape(tuple(dims[::-1])).T))
    else:  # cell / struct / object
        for t, d in sub[2:]:
            if t == 14:
                _mat_matrix(d, out, depth + 1)


# تقرأ ملف ملصقات Halmstad وترجع لكل إطار قائمة: (اسم الفئة، المربع [x, y, عرض, ارتفاع]).
# في الملف كل إطار عبارة عن صف فيه علامة ثم أربع خلايا (خلية لكل فئة).
def parse_halmstad_mat(path: Path) -> list[list[tuple[str, np.ndarray]]]:
    """Per frame: list of (class name, box [x, y, w, h], 0-based pixels)."""
    import scipy.io as sio

    ws = sio.loadmat(str(path))["__function_workspace__"].tobytes()  # الجزء الذي يحتوي بيانات الكائن.
    arrays: list = []
    for t, d in _mat_tags(ws, 8, len(ws)):
        if t == 14:
            _mat_matrix(d, arrays, 0)
    seq = [a for a in arrays if a[0] >= 4]
    kinds = ["S" if a[1] == (6, 1) else "C" if (a[2].size == 0 or (len(a[1]) == 2 and a[1][1] == 4)) else "?"
             for a in seq]
    frames, i = [], 0
    while i < len(seq):
        if kinds[i] == "S" and i + 4 < len(seq) and all(k == "C" for k in kinds[i + 1:i + 5]):
            row = []
            for c in range(4):
                cell = seq[i + 1 + c][2]
                if cell.size:
                    for b in np.atleast_2d(cell):
                        row.append((HALMSTAD_COLUMNS[c], np.array([b[0] - 1, b[1] - 1, b[2], b[3]], np.float32)))  # MATLAB يبدأ العد من 1 وبايثون من 0، فنطرح 1.
            frames.append(row)
            i += 5
        else:
            i += 1
    return frames


# تبحث عن ملف الملصقات بجانب الفيديو، مثل V_DRONE_001.mp4 ← V_DRONE_001_LABELS.mat.
def find_labels(video: Path) -> Path | None:
    """Halmstad convention: V_DRONE_001.mp4 → V_DRONE_001_LABELS.mat in the same folder."""
    candidate = video.with_name(f"{video.stem}_LABELS.mat")
    return candidate if candidate.is_file() else None


# تحوّل الملصقات إلى الصيغة التي يستخدمها التقييم: لكل إطار المربعات (x1, y1, x2, y2) وأرقام الفئات.
def load_ground_truth(labels: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{frame index: (boxes Nx4 xyxy, class ids N)} in the unified label space."""
    if labels.suffix.lower() != ".mat":
        raise ValueError("Only Halmstad MATLAB label files (*_LABELS.mat) are supported.")
    gts = {}
    for index, rows in enumerate(parse_halmstad_mat(labels)):
        boxes = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for _, b in rows], np.float32).reshape(-1, 4)
        gts[index] = (boxes, np.array([CLASS_ID[name] for name, _ in rows], int))
    return gts
