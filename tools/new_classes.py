# أداة المرحلة الثانية من المشروع: الفئات الجديدة.
#   1) نموذج تصنيف (مدني أو عسكري) للطيارات والهليكوبترات المكتشفة، ويعرف المسيّرة العسكرية بجناح ثابت.
#   2) كاشف جديد بست فئات: طيارة، هليكوبتر، درون، طير، مسيّرة بجناح ثابت، صاروخ كروز.
# الأوامر:
#   python tools/new_classes.py prepare     ← تنزيل البيانات وتجهيزها
#   python tools/new_classes.py train       ← تدريب النموذجين على كرت الشاشة وتقييمهما على صور الاختبار
#   python tools/new_classes.py all         ← الاثنين ورا بعض
import argparse  # قراءة الأوامر.
import hashlib  # بصمة لتقسيم الصور بشكل ثابت.
import io  # قراءة الصور من الذاكرة.
import json  # حفظ النتائج.
import os  # متغيرات البيئة.
import shutil  # نسخ الملفات ومعرفة المساحة الفاضية.
import sys  # مسار بايثون.
import time  # الوقت.
import zipfile  # قراءة ملفات zip بدون فكّها كاملة.
from collections import Counter  # العدّ.
from pathlib import Path  # المسارات.

ROOT = Path(__file__).resolve().parents[1]  # مجلد المشروع.
sys.path.insert(0, str(ROOT))  # حتى نقدر نستورد uav و lab.
from uav.config import AFFILIATION, CLASSES  # noqa: E402  الفئات الست وإعدادات التصنيف.

PROCESSED = ROOT / "data" / "processed"  # البيانات الجاهزة للتدريب (نفس مكان بيانات المرحلة الأولى).
RESULTS = ROOT / "docs" / "new_classes_results.json"  # ملف النتائج النهائي.
LOG_FILE = ROOT / "runs" / "new_classes" / "log.txt"  # سجل كل خطوة (نتابع منه التقدم).

MILITARY_REPO = "Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset"  # بيانات الطائرات العسكرية (87 نوعاً) مع صور طيارات مدنية.
HELICOPTER_REPO = "dcskycam/helicopter-classification"  # صور هليكوبترات مدنية وعسكرية مقصوصة من كاميرا تصوّر السماء.
FGVC_REPO = "Donghyun99/FGVC-Aircraft"  # بيانات FGVC-Aircraft: 10 آلاف صورة طائرات (أغلبها مدنية) مصنفة حسب الطراز.
FGVC_NAMES = ['MD-11', 'BAE-125', 'C-130', 'DC-3', 'A300', 'SR-20', 'MD-80', 'DC-8', 'Falcon 2000', 'Boeing 757', 'Tu-134', 'Boeing 727', 'DR-400', 'Saab 2000', 'Spitfire', 'Il-76', 'ATR-42', 'Beechcraft 1900', 'DC-9', 'Embraer ERJ 145', 'Cessna Citation', 'A340', 'CRJ-200', 'Boeing 767', 'Tu-154', 'An-12', 'Boeing 747', 'EMB-120', 'Cessna 172', 'Fokker 50', 'Boeing 737', 'Embraer Legacy 600', 'BAE 146', 'Metroliner', 'Fokker 70', 'Yak-42', 'Saab 340', 'C-47', 'Global Express', 'Boeing 777', 'Cessna 208', 'F-16', 'DC-6', 'CRJ-700', 'F/A-18', 'Challenger 600', 'PA-28', 'Hawk T1', 'DH-82', 'A310', 'ATR-72', 'DHC-6', 'King Air', 'Boeing 707', 'A330', 'DHC-1', 'Fokker 100', 'L-1011', 'Dash 8', 'A380', 'Embraer E-Jet', 'Eurofighter Typhoon', 'MD-90', 'Boeing 717', 'Gulfstream', 'DC-10', 'Tornado', 'Dornier 328', 'Falcon 900', 'A320']  # أسماء الطرازات بترتيب أرقامها في البيانات.
FGVC_MILITARY = {"C-130", "Spitfire", "Il-76", "An-12", "C-47", "F-16", "F/A-18", "Hawk T1", "Eurofighter Typhoon", "Tornado"}  # الطرازات العسكرية فيها.
MISSILE_ROBOFLOW = ("soham-erande-gpvsc", "missiles-wwktr", 5)  # بيانات الصواريخ في Roboflow (تحتاج مفتاحاً مجانياً).

# أرقام فئات بيانات الطائرات العسكرية كما في ملف README حقها.
MILITARY_NAMES = ("A10 A400M AG600 AH64 AKINCI AV8B An124 An22 An225 An72 B1 B2 B52 Be200 C1 C130 C17 C2 C390 C5 CH47 CH53 "
                  "CL415 E2 E7 EF2000 EMB314 F117 F14 F15 F16 F18 F2 F22 F35 F4 FCK1 H6 Il76 J10 J20 J35 J36 JAS39 JF17 JH7 "
                  "KAAN KC135 KF21 KJ600 Ka27 Ka52 MQ9 Mi24 Mi26 Mi28 Mi8 Mig29 Mig31 Mirage2000 P3 RQ4 Rafale SR71 Su24 Su25 "
                  "Su34 Su47 Su57 TB001 TB2 Tejas Tornado Tu160 Tu22M Tu95 U2 UH60 US2 V22 Vulcan WZ7 X32 XB70 Y20 YF23 Z10 Z19").split()
UAV_TYPES = {"AKINCI", "MQ9", "RQ4", "TB2", "TB001", "WZ7"}  # مسيّرات عسكرية بجناح ثابت.
HELI_TYPES = {"AH64", "CH47", "CH53", "Ka27", "Ka52", "Mi24", "Mi26", "Mi28", "Mi8", "UH60", "Z10", "Z19"}  # هليكوبترات عسكرية.
SKIP_TYPES = {"V22"}  # V-22 نصّها طيارة ونصّها هليكوبتر، فنتركها حتى لا نلخبط النموذج.

# أنواع الهليكوبترات في بيانات DCSkyCam: مدني أو عسكري.
CIVIL_HELIS = {"as350", "b412", "ec35", "ec45", "s76", "aw139", "b206", "b429", "md52"}  # إسعاف وشرطة وأخبار ونقل.
MILITARY_HELIS = {"uh1n", "h60", "mh65", "vh3d", "vh92", "uh72", "ah6"}  # هليكوبترات عسكرية وحكومية عسكرية.

CAP_TRAIN = 3000  # أقصى عدد صور تدريب لكل فئة تصنيف، حتى تكون الفئات متوازنة.


def log(msg):  # تطبع الرسالة وتحفظها في ملف السجل مع الوقت.
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"  # السطر.
    print(line, flush=True)  # الطباعة.
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)  # مجلد السجل.
    with LOG_FILE.open("a", encoding="utf-8") as f:  # نضيف للسجل.
        f.write(line + "\n")  # الكتابة.


def data_root():  # مكان تنزيل البيانات الخام: قرص فيه مساحة كافية (الهارديسك غالباً) حتى لا يمتلئ القرص C.
    if os.environ.get("UAV_DATA_DIR"):  # المستخدم حدده بنفسه.
        return Path(os.environ["UAV_DATA_DIR"])  # نستخدمه.
    if os.name == "nt":  # ويندوز.
        for letter in "DEFG":  # نجرب الأقراص الثانية.
            drive = Path(f"{letter}:/")  # القرص.
            if drive.exists() and shutil.disk_usage(drive).free > 20e9:  # موجود وفيه أكثر من 20 جيجا.
                return drive / "UAV_Project_Data"  # مجلد البيانات عليه.
    return ROOT / "data" / "raw"  # وإلا داخل مجلد المشروع.


def split_of(name):  # تقسيم ثابت للصور اللي ما لها تقسيم جاهز: 70% تدريب، 15% تحقق، 15% اختبار.
    r = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100  # رقم ثابت من 0 إلى 99 لكل اسم.
    return "train" if r < 70 else "val" if r < 85 else "test"  # القسم.


def group_of(type_name):  # نوع الطائرة العسكرية ← فئة التصنيف.
    if type_name in SKIP_TYPES:  # V-22.
        return None  # نتركها.
    if type_name in UAV_TYPES:  # مسيّرة.
        return "military_uav"  # مسيّرة عسكرية.
    return "military_helicopter" if type_name in HELI_TYPES else "military_plane"  # هليكوبتر أو طيارة عسكرية.


def crop_and_save(image, box, out, pad=0.10, max_side=256):  # تقص الجسم من الصورة وتحفظه بحجم صغير.
    w, h = image.size  # أبعاد الصورة.
    cx, cy, bw, bh = box  # المربع بصيغة YOLO (نسب من 0 إلى 1).
    x1, y1 = max(0, (cx - bw / 2 - bw * pad) * w), max(0, (cy - bh / 2 - bh * pad) * h)  # الزاوية العليا مع هامش.
    x2, y2 = min(w, (cx + bw / 2 + bw * pad) * w), min(h, (cy + bh / 2 + bh * pad) * h)  # الزاوية السفلى مع هامش.
    if min(x2 - x1, y2 - y1) < 16:  # جسم صغير جداً ما يفيد التصنيف.
        return False  # ما حفظنا شيء.
    crop = image.crop((int(x1), int(y1), int(x2), int(y2)))  # القص.
    crop.thumbnail((max_side, max_side))  # تصغير مع الحفاظ على النسبة.
    out.parent.mkdir(parents=True, exist_ok=True)  # المجلد.
    crop.save(out, quality=92)  # الحفظ.
    return True  # تم.


def save_small(image, out, max_side=256):  # تحفظ الصورة كاملة بحجم صغير (للصور اللي ما لها مربعات).
    image = image.copy()  # نسخة حتى لا نغيّر الأصل.
    image.thumbnail((max_side, max_side))  # التصغير.
    out.parent.mkdir(parents=True, exist_ok=True)  # المجلد.
    image.save(out, quality=92)  # الحفظ.


def download_hf(repo, filename=None, raw=None):  # تنزيل من Hugging Face (ملف واحد أو كل البيانات).
    from huggingface_hub import hf_hub_download, snapshot_download  # مكتبة التنزيل الرسمية.
    target = raw / repo.replace("/", "__")  # مجلد التنزيل.
    log(f"Downloading {repo} {filename or '(all files)'} → {target}")  # طباعة.
    if filename:  # ملف واحد (zip).
        return Path(hf_hub_download(repo, filename, repo_type="dataset", local_dir=target))  # مسار الملف.
    return Path(snapshot_download(repo, repo_type="dataset", local_dir=target, max_workers=4))  # مسار المجلد.


def prepare_military(raw, cls_dir, det_rows, counts):  # بيانات الطائرات العسكرية: قص للتصنيف + صور للكاشف.
    from PIL import Image  # مكتبة الصور.
    zpath = download_hf(MILITARY_REPO, "dataset.zip", raw)  # ملف zip الكبير (2.9 جيجا).
    with zipfile.ZipFile(zpath) as z:  # نقرأ منه مباشرة بدون فكّه كله.
        names = set(z.namelist())  # كل الملفات.
        images = sorted(n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png")))  # الصور فقط.
        det_military = Counter()  # عدد صور الطائرات والهليكوبترات العسكرية المضافة للكاشف.
        for i, name in enumerate(images):  # لكل صورة.
            split = name.split("/")[0]  # train أو val أو test (تقسيم البيانات الأصلي).
            base = Path(name).stem  # اسم الصورة بدون امتداد.
            if base.startswith("bg_"):  # صورة خلفية بدون مربعات.
                if base.startswith("bg_commercial") and counts[(split, "civil_plane")] < (CAP_TRAIN if split == "train" else 10**9):  # طيارة مدنية.
                    save_small(Image.open(io.BytesIO(z.read(name))).convert("RGB"), cls_dir / split / "civil_plane" / f"{base}.jpg")  # الصورة كاملة.
                    counts[(split, "civil_plane")] += 1  # العدّ.
                if base.startswith(("bg_train", "bg_test")):  # سماء فاضية: تعلّم الكاشف إنه ما فيه جسم.
                    det_rows.append((split, f"mil_{base}", z.read(name), []))  # صورة بدون مربعات.
                continue  # صور الطيور والدرونات المدنية بدون مربعات، فما نستخدمها للكاشف.
            label_name = name.rsplit(".", 1)[0] + ".txt"  # ملف المربعات.
            if label_name not in names:  # ما له ملصقات.
                continue  # نتركها.
            rows = [line.split() for line in z.read(label_name).decode().splitlines() if line.strip()]  # المربعات.
            objects = [(group_of(MILITARY_NAMES[int(r[0])]), [float(v) for v in r[1:5]]) for r in rows]  # (الفئة، المربع).
            if not objects or any(g is None for g, _ in objects):  # فاضية أو فيها V-22.
                continue  # نتركها.
            image = None  # نفتح الصورة فقط إذا احتجناها.
            for k, (g, box) in enumerate(objects):  # لكل جسم: قص للتصنيف.
                if split == "train" and counts[(split, g)] >= CAP_TRAIN:  # الفئة اكتملت.
                    continue  # نتجاوز.
                image = image or Image.open(io.BytesIO(z.read(name))).convert("RGB")  # فتح الصورة.
                if crop_and_save(image, box, cls_dir / split / g / f"{base}_{k}.jpg"):  # القص والحفظ.
                    counts[(split, g)] += 1  # العدّ.
            groups = {g for g, _ in objects}  # فئات الصورة.
            if "military_uav" in groups or det_military[split] < {"train": 2500, "val": 400, "test": 400}[split]:  # الكاشف: كل صور المسيّرات وجزء من الباقي.
                det_cls = {"military_uav": CLASSES.index("fixed_wing_uav"), "military_helicopter": CLASSES.index("helicopter"),  # فئة الكاشف لكل مجموعة.
                           "military_plane": CLASSES.index("airplane")}  # الطيارة العسكرية = طيارة في الكاشف.
                det_rows.append((split, f"mil_{base}", z.read(name), [(det_cls[g], b) for g, b in objects]))  # الصورة ومربعاتها.
                if "military_uav" not in groups:  # عدّ الطائرات العادية فقط.
                    det_military[split] += 1  # العدّ.
            if i % 2000 == 0:  # كل 2000 صورة.
                log(f"  military dataset: {i}/{len(images)} images read")  # طباعة التقدم.


def prepare_helicopters(raw, cls_dir, counts):  # بيانات DCSkyCam: هليكوبترات مدنية وعسكرية مقصوصة من كاميرا السماء.
    from PIL import Image  # مكتبة الصور.
    folder = download_hf(HELICOPTER_REPO, raw=raw)  # تنزيل كل الصور (8100 صورة صغيرة).
    for path in sorted((folder / "train").glob("*.jp*g")):  # لكل صورة.
        kind = path.name.split("-")[0].lower()  # نوع الهليكوبتر من اسم الملف، مثل as350.
        group = "civil_helicopter" if kind in CIVIL_HELIS else "military_helicopter" if kind in MILITARY_HELIS else None  # مدني أو عسكري.
        if group is None:  # ليست هليكوبتر (not_helicopter) أو نوع غير واضح.
            continue  # نتركها.
        split = split_of(path.name)  # القسم.
        try:  # بعض الصور تالفة.
            save_small(Image.open(path).convert("RGB"), cls_dir / split / group / f"dcsky_{path.stem}.jpg")  # الحفظ.
            counts[(split, group)] += 1  # العدّ.
        except OSError:  # صورة تالفة.
            counts[("bad", "images")] += 1  # نعدّها للتقرير.


def prepare_fgvc(raw, cls_dir, counts):  # صور FGVC-Aircraft: الطائرة تملأ الصورة، فتشبه الصورة المقصوصة اللي يعطيها الكاشف.
    import pyarrow.parquet as pq  # قراءة ملفات parquet.
    from huggingface_hub import hf_hub_download  # التنزيل.
    from PIL import Image  # الصور.
    names = None  # أسماء الطرازات.
    for split in ("train", "val", "test"):  # الأقسام الجاهزة في البيانات.
        for part in ("00000", "00001"):  # كل قسم في ملفين.
            path = hf_hub_download(FGVC_REPO, f"data/{split}-{part}-of-00002.parquet", repo_type="dataset",  # التنزيل.
                                   local_dir=raw / FGVC_REPO.replace("/", "__"))  # مكانه.
            table = pq.ParquetFile(path)  # الملف.
            if names is None:  # أسماء الطرازات من وصف البيانات.
                meta = json.loads((table.schema_arrow.metadata or {}).get(b"huggingface", b"{}"))  # الوصف.
                names = meta.get("info", {}).get("features", {}).get("label", {}).get("names") or FGVC_NAMES  # القائمة.
            for batch in table.iter_batches(batch_size=200, columns=["image", "label"]):  # 200 صورة كل مرة حتى لا تمتلئ الذاكرة.
                for k, (img, label) in enumerate(zip(batch.column("image").to_pylist(), batch.column("label").to_pylist())):  # لكل صورة.
                    group = "military_plane" if names[label] in FGVC_MILITARY else "civil_plane"  # مدني أو عسكري.
                    if split == "train" and counts[(split, group)] >= CAP_TRAIN + 1700:  # حد التوازن.
                        continue  # نتجاوز.
                    image = Image.open(io.BytesIO(img["bytes"])).convert("RGB")  # فتح الصورة.
                    image = image.crop((0, 0, image.width, image.height - 20))  # نشيل شريط حقوق الصورة (20 بكسل تحت).
                    save_small(image, cls_dir / split / group / f"fgvc_{part}_{counts[(split, 'fgvc')]}.jpg")  # الحفظ.
                    counts[(split, group)] += 1  # العدّ.
                    counts[(split, "fgvc")] += 1  # رقم الصورة.
    log(f"FGVC-Aircraft added: { {k: v for k, v in counts.items() if k[1] == 'fgvc'} }")  # طباعة.


def prepare_missiles(raw, det_rows):  # صور الصواريخ من Roboflow (اختياري: يحتاج مفتاح ROBOFLOW_API_KEY المجاني).
    key = os.environ.get("ROBOFLOW_API_KEY")  # المفتاح.
    if not key:  # ما فيه مفتاح.
        log("Cruise missile data skipped: set ROBOFLOW_API_KEY (free account at roboflow.com) and run prepare again.")  # رسالة.
        return 0  # صفر صور.
    from roboflow import Roboflow  # مكتبة Roboflow.
    ws, project, version = MISSILE_ROBOFLOW  # بيانات المشروع.
    folder = raw / "roboflow_missiles"  # مكان التنزيل.
    Roboflow(api_key=key).workspace(ws).project(project).version(version).download("yolov8", location=str(folder))  # التنزيل بصيغة YOLO.
    n = 0  # العدد.
    for split, rf_split in (("train", "train"), ("val", "valid"), ("test", "test")):  # أسماء الأقسام عندهم.
        for img in sorted((folder / rf_split / "images").glob("*")):  # كل صورة.
            lbl = folder / rf_split / "labels" / (img.stem + ".txt")  # مربعاتها.
            boxes = [[float(v) for v in line.split()[1:5]] for line in lbl.read_text().splitlines() if line.strip()] if lbl.exists() else []  # المربعات.
            det_rows.append((split, f"missile_{img.stem}", img.read_bytes(), [(CLASSES.index("cruise_missile"), b) for b in boxes]))  # كلها صاروخ.
            n += 1  # العدّ.
    log(f"Missile images added: {n}")  # طباعة.
    return n  # العدد.


def add_halmstad(det_rows):  # إضافة بيانات المرحلة الأولى (Halmstad) حتى لا ينسى الكاشف الدرون والطير.
    src = PROCESSED / "halmstad_v"  # البيانات الجاهزة من المرحلة الأولى.
    if not (src / "data.yaml").exists():  # غير موجودة على هذا الجهاز.
        log("Halmstad data not found at data/processed/halmstad_v — the detector trains without it (prepare it with lab/uav_lab.py).")  # رسالة.
        return 0  # صفر.
    n = 0  # العدد.
    for split in ("train", "val", "test"):  # الأقسام.
        for img in sorted((src / "images" / split).glob("*")):  # كل صورة.
            lbl = src / "labels" / split / (img.stem + ".txt")  # مربعاتها.
            rows = [line.split() for line in lbl.read_text().splitlines() if line.strip()] if lbl.exists() else []  # الأسطر.
            det_rows.append((split, f"hal_{img.stem}", img.read_bytes(), [(int(r[0]), [float(v) for v in r[1:5]]) for r in rows]))  # نفس الفئات الأربع.
            n += 1  # العدّ.
    log(f"Halmstad images added: {n}")  # طباعة.
    return n  # العدد.


def write_detector_dataset(det_rows, out):  # كتابة بيانات الكاشف بنفس صيغة المرحلة الأولى (حتى تشتغل أدوات lab عليها).
    from PIL import Image  # مكتبة الصور.
    if out.exists():  # نسخة قديمة.
        shutil.rmtree(out)  # نحذفها ونبدأ من جديد.
    manifest, totals = [], Counter()  # قائمة الصور وعدد الأجسام لكل فئة.
    for split, name, data, objects in det_rows:  # لكل صورة.
        image = Image.open(io.BytesIO(data))  # لمعرفة الأبعاد.
        w, h = image.size  # الأبعاد.
        (out / "images" / split).mkdir(parents=True, exist_ok=True)  # مجلد الصور.
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)  # مجلد المربعات.
        (out / "images" / split / f"{name}.jpg").write_bytes(data if image.format == "JPEG" else _to_jpeg(image))  # الصورة.
        lines = [f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for c, b in objects]  # صيغة YOLO.
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))  # المربعات.
        sizes = [round(((b[2] * w) * (b[3] * h)) ** 0.5, 2) for _, b in objects]  # حجم كل جسم بالبكسل.
        manifest.append(dict(file=f"{name}.jpg", split=split, source=name.split("_")[0], group=name, w=w, h=h,  # بيانات الصورة.
                             n_boxes=len(objects), classes=[c for c, _ in objects], sizes=sizes))  # أجسامها.
        totals.update(CLASSES[c] + "/" + split for c, _ in objects)  # العدّ.
    version = hashlib.sha1("".join(sorted(m["file"] + str(m["classes"]) for m in manifest)).encode()).hexdigest()[:12]  # بصمة النسخة.
    (out / "data.yaml").write_text(f"# detector with six classes — dataset version {version}\npath: {out.resolve()}\n"  # ملف YOLO.
                                   "train: images/train\nval: images/val\ntest: images/test\nnames:\n"  # المسارات.
                                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")  # الفئات الست.
    (out / "manifest.json").write_text(json.dumps({"name": out.name, "version": version, "created": time.strftime("%Y-%m-%d %H:%M"),  # القائمة.
                                                   "images": manifest}, indent=1), encoding="utf-8")  # الحفظ.
    return dict(images=Counter(m["split"] for m in manifest), objects=dict(sorted(totals.items())), version=version)  # الإحصائيات.


def _to_jpeg(image):  # تحويل صورة PNG إلى JPG.
    buf = io.BytesIO()  # ذاكرة.
    image.convert("RGB").save(buf, "JPEG", quality=95)  # الحفظ.
    return buf.getvalue()  # البايتات.


def prepare():  # تنزيل كل البيانات وتجهيز بيانات التصنيف والكاشف.
    raw = data_root()  # مكان البيانات الخام.
    raw.mkdir(parents=True, exist_ok=True)  # إنشاؤه.
    cls_dir = PROCESSED / "affiliation"  # بيانات التصنيف.
    if cls_dir.exists():  # نسخة قديمة.
        shutil.rmtree(cls_dir)  # نحذفها.
    counts, det_rows = Counter(), []  # عدد صور التصنيف، وصور الكاشف.
    log(f"Raw data folder: {raw}")  # طباعة.
    prepare_military(raw, cls_dir, det_rows, counts)  # الطائرات العسكرية والمدنية.
    prepare_helicopters(raw, cls_dir, counts)  # الهليكوبترات.
    prepare_fgvc(raw, cls_dir, counts)  # طائرات مدنية مقصوصة (حتى لا يتعلم النموذج إن كل صورة كاملة = مدنية).
    missiles = prepare_missiles(raw, det_rows)  # الصواريخ (إذا فيه مفتاح).
    halmstad = add_halmstad(det_rows)  # بيانات المرحلة الأولى.
    det_stats = write_detector_dataset(det_rows, PROCESSED / "detector_v2")  # كتابة بيانات الكاشف.
    summary = {"classifier_images": {f"{s}/{g}": n for (s, g), n in sorted(counts.items()) if g != "fgvc"},  # صور التصنيف لكل قسم وفئة.
               "detector": det_stats, "missile_images": missiles, "halmstad_images": halmstad, "raw_folder": str(raw)}  # الكاشف.
    (PROCESSED / "new_classes_data.json").write_text(json.dumps(summary, indent=2, default=dict), encoding="utf-8")  # الحفظ.
    log("Data ready: " + json.dumps(summary, default=dict))  # طباعة.
    return summary  # الملخص.


def gpu_info():  # اسم كرت الشاشة (أو المعالج) للتقرير.
    import torch  # مكتبة PyTorch.
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (no CUDA GPU found)"  # الاسم.


def train_classifier(device, epochs):  # تدريب نموذج التصنيف وتقييمه على صور الاختبار.
    from ultralytics import YOLO  # مكتبة YOLO.
    data = PROCESSED / "affiliation"  # البيانات (مجلدات train و val و test، وداخل كل واحد مجلد لكل فئة).
    model = YOLO("yolo11n-cls.pt")  # نموذج تصنيف صغير مدرّب مسبقاً على ImageNet.
    started = time.time()  # البداية.
    model.train(data=str(data), epochs=epochs, imgsz=224, batch=64, device=device, patience=10, seed=42, workers=2,  # التدريب.
                project=str(ROOT / "runs" / "new_classes"), name="affiliation", exist_ok=True, verbose=False, plots=True)  # مكان الحفظ.
    hours = (time.time() - started) / 3600  # زمن التدريب.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"  # أفضل نموذج حسب التحقق.
    target = ROOT / AFFILIATION["weights"]  # المكان اللي يقرأ منه النظام.
    target.parent.mkdir(parents=True, exist_ok=True)  # المجلد.
    shutil.copy2(best, target)  # النسخ.
    final = YOLO(str(target))  # النموذج النهائي.
    names = [final.names[i] for i in range(len(final.names))]  # أسماء الفئات بالترتيب.
    matrix = [[0] * len(names) for _ in names]  # مصفوفة الخلط: matrix[الحقيقة][التوقع].
    for t, name in enumerate(names):  # لكل فئة حقيقية.
        files = sorted((data / "test" / name).glob("*.jpg"))  # صور الاختبار لهذه الفئة.
        for i in range(0, len(files), 64):  # دفعات من 64 صورة.
            for r in final.predict([str(f) for f in files[i:i + 64]], imgsz=224, device=device, verbose=False):  # التوقع.
                matrix[t][int(r.probs.top1)] += 1  # نعدّ التوقع.
    total = sum(map(sum, matrix))  # كل صور الاختبار.
    per_class = {n: round(100 * matrix[i][i] / max(1, sum(matrix[i])), 1) for i, n in enumerate(names)}  # دقة كل فئة بالنسبة المئوية.
    civil = {i for i, n in enumerate(names) if n.startswith("civil")}  # الفئات المدنية.
    right = sum(matrix[t][p] for t in range(len(names)) for p in range(len(names)) if (p in civil) == (t in civil))  # مدني↔مدني وعسكري↔عسكري.
    top1 = sum(matrix[i][i] for i in range(len(names))) / max(1, total)  # الدقة على الفئات الخمس.
    result = dict(weights=str(target.relative_to(ROOT)), epochs=epochs, train_hours=round(hours, 3), device=gpu_info(),  # الملخص.
                  test_images=total, test_top1_percent=round(100 * top1, 1),  # الدقة على الاختبار (الفئات الخمس).
                  civil_vs_military_percent=round(100 * right / max(1, total), 1),  # الدقة في مدني أو عسكري فقط.
                  per_class_percent=per_class, confusion_matrix={"classes": names, "rows_true_cols_predicted": matrix})  # لكل فئة.
    log("Classifier: " + json.dumps(result))  # طباعة.
    return result  # النتيجة.


def train_detector(device, epochs):  # تدريب الكاشف بست فئات وتقييمه على صور الاختبار.
    from ultralytics import YOLO  # مكتبة YOLO.
    data = PROCESSED / "detector_v2" / "data.yaml"  # البيانات.
    start = ROOT / "weights" / "academic" / "halmstad_visible_yolo11n.pt"  # نبدأ من نموذج المرحلة الأولى (يعرف الدرون والطير).
    model = YOLO(str(start) if start.exists() else "yolo11n.pt")  # إذا ما وُجد نبدأ من أوزان COCO.
    started = time.time()  # البداية.
    model.train(data=str(data), epochs=epochs, imgsz=640, batch=16, device=device, patience=20, seed=42, cos_lr=True, workers=2,  # التدريب (عاملين فقط حتى لا تمتلئ الذاكرة).
                project=str(ROOT / "runs" / "new_classes"), name="detector_v2", exist_ok=True, verbose=False, plots=True)  # مكان الحفظ.
    hours = (time.time() - started) / 3600  # الزمن.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"  # أفضل نموذج.
    target = ROOT / "weights" / "candidates" / "detector_v2_six_classes_yolo11n.pt"  # مكان حفظه.
    target.parent.mkdir(parents=True, exist_ok=True)  # المجلد.
    shutil.copy2(best, target)  # النسخ.
    test = YOLO(str(target)).val(data=str(data), split="test", imgsz=640, device=device, verbose=False, plots=True,  # التقييم على الاختبار.
                                 project=str(ROOT / "runs" / "new_classes"), name="detector_v2_test", exist_ok=True)  # مكان الحفظ.
    per_class = {test.names[int(c)]: round(100 * float(test.box.ap50[i]), 1) for i, c in enumerate(test.box.ap_class_index)}  # mAP50 لكل فئة.
    result = dict(weights=str(target.relative_to(ROOT)), epochs=epochs, train_hours=round(hours, 3), device=gpu_info(),  # الملخص.
                  test_map50_percent=round(100 * float(test.box.map50), 1), test_map50_95_percent=round(100 * float(test.box.map), 1),  # الدقة العامة.
                  per_class_map50_percent=per_class)  # لكل فئة.
    log("Detector: " + json.dumps(result))  # طباعة.
    return result  # النتيجة.


def train(cls_epochs=40, det_epochs=80, only=None):  # تدريب النموذجين (أو واحد منهما) وحفظ النتائج.
    import torch  # مكتبة PyTorch.
    device = 0 if torch.cuda.is_available() else "cpu"  # كرت الشاشة إذا موجود.
    log(f"Training on: {gpu_info()}")  # طباعة.
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}  # نحتفظ بنتائج التدريب السابق.
    results.update(date=time.strftime("%Y-%m-%d %H:%M"), device=gpu_info())  # التاريخ والجهاز.
    if only in (None, "classifier"):  # تدريب التصنيف.
        results["classifier"] = train_classifier(device, cls_epochs)  # التصنيف أولاً (أسرع).
        RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")  # حفظ مبدئي.
    if only in (None, "detector"):  # تدريب الكاشف.
        results["detector"] = train_detector(device, det_epochs)  # الكاشف.
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")  # الحفظ النهائي.
    log(f"All results saved to {RESULTS}")  # طباعة.
    return results  # النتائج.


def main():  # قراءة الأمر.
    parser = argparse.ArgumentParser(description="New classes: civil/military classifier and six-class detector.")  # الوصف.
    parser.add_argument("command", choices=["prepare", "train", "all"])  # الأمر.
    parser.add_argument("--cls-epochs", type=int, default=40)  # دورات التصنيف.
    parser.add_argument("--det-epochs", type=int, default=80)  # دورات الكاشف.
    parser.add_argument("--only", choices=["classifier", "detector"])  # تدريب نموذج واحد فقط.
    args = parser.parse_args()  # القراءة.
    if args.command in ("prepare", "all"):  # التجهيز.
        prepare()  # تنزيل وتجهيز.
    if args.command in ("train", "all"):  # التدريب.
        train(args.cls_epochs, args.det_epochs, args.only)  # تدريب وتقييم.


if __name__ == "__main__":  # عند تشغيل الملف مباشرة.
    main()  # نبدأ.
