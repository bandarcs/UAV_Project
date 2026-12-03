# ملف قراءة الملصقات: ملصقات Halmstad محفوظة داخل ملف MATLAB (<video>_LABELS.mat) بصيغة كائن
# لا تقرؤه مكتبة scipy مباشرة، فكتبنا قارئاً يفك محتوى الملف ويستخرج مربع كل جسم في كل إطار.
import struct  # لقراءة الأرقام من البايتات.

import numpy as np  # مكتبة المصفوفات.

from .config import CLASS_ID  # رقم كل فئة.

HALMSTAD_COLUMNS = ["airplane", "bird", "drone", "helicopter"]  # ترتيب الفئات داخل ملفات Halmstad.
_MI = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8"}  # أنواع أرقام MATLAB وما يقابلها في numpy.


def _mat_tags(buf, pos, end):  # تقرأ عناصر ملف MATLAB واحداً بعد الآخر: كل عنصر له نوع وطول ثم بيانات.
    while pos + 8 <= end:  # ما دام يوجد عنصر كامل.
        t, n = struct.unpack_from("<II", buf, pos)  # نوع العنصر وطوله.
        if t >> 16:  # عنصر صغير: الطول مخزّن مع النوع في 4 بايتات.
            n = t >> 16  # الطول.
            t &= 0xFFFF  # النوع.
            yield t, buf[pos + 4:pos + 4 + n]  # نعطي النوع والبيانات.
            pos += 8  # العنصر الصغير يأخذ 8 بايتات.
            continue  # العنصر التالي.
        yield t, buf[pos + 8:pos + 8 + n]  # عنصر عادي: نعطي النوع والبيانات.
        pos += 8 + n + ((8 - n % 8) % 8)  # ننتقل للعنصر التالي (البيانات تُكمَّل إلى مضاعفات 8).


def _mat_matrix(data, out, depth):  # تفك مصفوفة MATLAB: الأرقام تُحفظ، والخلايا والكائنات ندخل داخلها.
    sub = list(_mat_tags(data, 0, len(data)))  # أجزاء المصفوفة.
    if len(sub) < 2:  # مصفوفة ناقصة.
        return  # نتجاهلها.
    cls = struct.unpack_from("<I", sub[0][1], 0)[0] & 0xFF  # نوع المصفوفة.
    dims = np.frombuffer(sub[1][1], dtype="<i4")  # أبعادها.
    if cls in range(6, 16):  # مصفوفة أرقام.
        t, d = sub[3] if len(sub) > 3 else sub[-1]  # جزء البيانات.
        if t in _MI:  # نوع أرقام معروف.
            arr = np.frombuffer(d, dtype="<" + _MI[t])  # قراءة الأرقام.
            if arr.size == int(np.prod(dims)):  # العدد يطابق الأبعاد.
                out.append((depth, tuple(int(x) for x in dims), arr.reshape(tuple(dims[::-1])).T))  # نحفظ العمق والأبعاد والمصفوفة.
    else:  # خلايا أو كائن.
        for t, d in sub[2:]:  # العناصر الداخلية.
            if t == 14:  # النوع 14 = مصفوفة.
                _mat_matrix(d, out, depth + 1)  # نفكها بنفس الطريقة.


def parse_halmstad_mat(path):  # ترجع لكل إطار قائمة: (اسم الفئة، المربع [x, y, عرض, ارتفاع]).
    import scipy.io as sio  # مكتبة scipy لفتح ملف MATLAB.

    ws = sio.loadmat(str(path))["__function_workspace__"].tobytes()  # الجزء الذي يحتوي بيانات الكائن.
    arrays = []  # كل المصفوفات الموجودة في الملف.
    for t, d in _mat_tags(ws, 8, len(ws)):  # نقرأ العناصر.
        if t == 14:  # مصفوفة.
            _mat_matrix(d, arrays, 0)  # نفكها.
    seq = [a for a in arrays if a[0] >= 4]  # المصفوفات العميقة هي صفوف الإطارات.
    kinds = ["S" if a[1] == (6, 1) else "C" if (a[2].size == 0 or (len(a[1]) == 2 and a[1][1] == 4)) else "?"  # S = علامة بداية صف، C = خلية فئة،
             for a in seq]  # لكل مصفوفة.
    frames, i = [], 0  # الإطارات، وموضع القراءة.
    while i < len(seq):  # نمر على المصفوفات.
        if kinds[i] == "S" and i + 4 < len(seq) and all(k == "C" for k in kinds[i + 1:i + 5]):  # صف إطار: علامة ثم أربع خلايا.
            row = []  # أجسام هذا الإطار.
            for c in range(4):  # خلية لكل فئة.
                cell = seq[i + 1 + c][2]  # محتوى الخلية.
                if cell.size:  # فيها مربعات.
                    for b in np.atleast_2d(cell):  # لكل مربع.
                        row.append((HALMSTAD_COLUMNS[c], np.array([b[0] - 1, b[1] - 1, b[2], b[3]], np.float32)))  # MATLAB يبدأ العد من 1، فنطرح 1.
            frames.append(row)  # نضيف الإطار.
            i += 5  # الصف التالي.
        else:  # ليس صفاً.
            i += 1  # نتقدم.
    return frames  # قائمة الإطارات.


def find_labels(video):  # تبحث عن ملف الملصقات بجانب الفيديو، مثل V_DRONE_001.mp4 ← V_DRONE_001_LABELS.mat.
    candidate = video.with_name(f"{video.stem}_LABELS.mat")  # الاسم المتوقع.
    return candidate if candidate.is_file() else None  # الملف إن وُجد.


def load_ground_truth(labels):  # تحوّل الملصقات إلى صيغة التقييم: لكل إطار المربعات (x1, y1, x2, y2) وأرقام الفئات.
    if labels.suffix.lower() != ".mat":  # ليس ملف MATLAB.
        raise ValueError("Only Halmstad MATLAB label files (*_LABELS.mat) are supported.")  # رسالة خطأ.
    gts = {}  # النتيجة.
    for index, rows in enumerate(parse_halmstad_mat(labels)):  # لكل إطار.
        boxes = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for _, b in rows], np.float32).reshape(-1, 4)  # من (x, y, عرض, ارتفاع) إلى زوايا.
        gts[index] = (boxes, np.array([CLASS_ID[name] for name, _ in rows], int))  # المربعات وأرقام الفئات.
    return gts  # القاموس: رقم الإطار ← الملصقات.
