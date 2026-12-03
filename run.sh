#!/usr/bin/env bash
# تشغيل البرنامج على ماك أو لينكس (نفس run.bat في ويندوز). أول مرة:
#   python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
cd "$(dirname "$0")" || exit 1  # ندخل مجلد المشروع حتى لو شغّلنا الملف من مكان ثاني
if [ ! -x "venv/bin/python" ]; then  # إذا بيئة بايثون مو مجهزة
  echo "Set up Python first:  python3 -m venv venv && ./venv/bin/pip install -r requirements.txt"  # نطبع طريقة التجهيز
  exit 2  # نوقف مع رمز خطأ
fi  # نهاية الشرط
exec ./venv/bin/python uav_project.py "$@"  # نشغّل البرنامج ونمرر له نفس الأوامر
