# راهنمای مستقل Kaggle: داده و سیاست نوشتار پایلوت فارسی، مرحلهٔ ۲

> این راهنما سابقهٔ بازتولید پایلوت دادهٔ مرحلهٔ ۲ در آذر ۱۴۰۵ است. امکان‌سنجی اولیه خاتمه یافته و gateهای تاریخی دیگر جزو برنامهٔ فعال نیستند. مسیر فعلی آموزش در [نقشهٔ راه](PERSIAN_SURT_ROADMAP_FA.md) و [runbook فارسی CV27](KAGGLE_SURT_CV27_PHASE1_FA.md) ثبت شده است.

وضعیت ۲۰۲۶-۱۲-۰۲: اجرای `pilot2-20261202-b` تا سلول ۷ موفق گزارش شده؛ لاگ ۶
BPE فقط از ۳۲ جملهٔ train با ۵۱۲ قطعه و gate باز با پنج مانع را ثبت کرده است. موفقیت
سلول‌ها به معنی پذیرش نهایی نیست. بستهٔ کوچک review بررسی شد: هفت hash منطبق، ۶۴ کلیپ/هشت گوینده/۲۶۵٫۲۷۲ ثانیه، تست‌های قرارداد پاس. پیش از مرحلهٔ ۳ باید پنج مانع سلامت MP3، تداوم شناسه، exposure history، duplicate بازکدگذاری‌شده و حساب تاریخی انتقال تعیین تکلیف شوند. بستهٔ PRIVATE لازم نیست عمومی شود.
[نتیجه، محدودیت‌ها و تصمیم شروع پروژه](experiments/surt_pilot_2_review_2026-12-02.md).
بخش‌های v2/v3/v4 پایین سابقهٔ رفع خطا هستند؛ وضعیت فعلی را از همین یادداشت بخوانید.


به‌روزرسانی ۲۰۲۶-۱۲-۰۱، بازیابی v4 از cache. پیاده‌سازی محلی؛ **هیچ تست یا پردازش صوت اجرا نشده و gate باز است.**
[قرارداد داده، موانع دسترسی و تفسیر گزارش‌ها](SURT_PILOT_DATA_CONTRACT_FA.md) جزء این راهنماست.
اجرا فقط روی Kaggle است؛ GPU برای این مرحله لازم نیست. مراحل قبلی دوباره اجرا نمی‌شوند.
این runbook آموزش، feature یا مخلوط نمی‌سازد. کاربر commit/push می‌کند؛ SHA تازه هنوز
معلوم نیست و حتماً باید SHA کامل commit حاوی همین تغییرات در سلول اول قرار گیرد.

هر سلول در شروع می‌گوید چه کاری می‌کند؛ در پایان آخرین خط خلاصهٔ واقعی فرمان را نشان
می‌دهد و مسیر log کامل را اعلام می‌کند. در خطا، exit code حفظ و انتهای log نمایش داده
می‌شود. بنابراین نتیجه فقط «02 ok» نیست. متن یا مشخصات صوت test روی notebook چاپ نمی‌شود.
هر block یک سلول مستقل است؛ shellها با `%%bash` شروع می‌شوند. سلول ۲ب پایتون است
تا Secret از API خود Kaggle گرفته شود و در shell یا notebook نوشته نشود. از run ID استفاده‌شده دوباره
استفاده نکنید؛ نمونهٔ `pilot2-20261201-e` فقط وقتی مجاز است که هنوز وجود نداشته باشد.
تمام cacheها، خروجی‌های موفق و شکست‌خورده حفظ شوند؛ هیچ reset/delete پیشنهاد نشده است.

در session قبلی محیط و mini اصلی استفاده می‌شوند. در session تازه، wheelhouse خصوصی
اختیاری و **کل** run پذیرفته‌شدهٔ `mini-20261119-d` را متصل کنید؛ review archive کافی
نیست. mini در مسیر canonical قدیمی بازیابی می‌شود تا مسیر مطلق manifestها معتبر بماند.
restart قبلی را merge/overwrite نکنید. برای ledger سایر attemptها پوشهٔ خصوصی جدا بدهید.

کاربر اکنون خروجی HTTP 200، Range با HTTP 206 و ۵۰۰۰ ردیف metadata از Kaggle
ارائه کرده است؛ دسترسی واقعی از این شواهد پذیرفته است و کفایت subset هنوز جداست.
Secret موجود با نام `Persian_ASR_SURT` کافی است؛ دسترسی notebook به آن فعال بماند و
مقدارش داخل سلول نوشته نشود. برای این اصلاح نیازی به ساخت Secret تازه نیست.
**وضعیت فعلی v4:** اجرای d به سقف تجمعی رسید؛ سلول ۴ اکنون فقط cache موجود را می‌خواند،
از فایل‌های کاملِ در دسترس pool تازه می‌سازد و بعد split را فریز می‌کند. هیچ دانلود یا
درخواست URL جدیدی ندارد. توضیحات v2/v3 زیر سابقهٔ رسیدن به این وضعیت‌اند؛ مسیر جاری
سلول ۴ بخش cache-only است. دریافت کامل کنار گذاشته شده است. مسیر جدید سلول ۴ به sample منتشرشده وابسته نیست:
نسخهٔ v2 در اجرای `pilot2-20261201-b` با ۵۰۰۰ ردیف و چهار گوینده متوقف شد. انتخاب
۵۰۰۰ ردیف اول، تنوع گوینده را تضمین نمی‌کرد؛ تکرار همان نسخه/seed این مشکل را حل نمی‌کند.
نسخهٔ v3 کل فایل کوچک metadata یعنی `train.tsv` را فقط در سقف مشخص بررسی می‌کند و
با seed قبلی حداکثر ۶۰ گوینده و ۸ کلیپ برای هر گوینده برمی‌گزیند. سپس split فریز و
همان MP3های منتخب در archive جست‌وجو می‌شوند. حداقل شش گوینده و استقلال splitها
حفظ می‌شود؛ اگر فایل کامل هم کافی نباشد یا صوت‌ها در سقف پیدا نشوند، توقف واقعی است.
نسخهٔ v3 هنوز روی Kaggle اجرا نشده است؛ این تغییر تضمین دریافت تمام صوت‌های منتخب نیست.

سلول ۲ب برای عیب‌یابی دسترسی اختیاری است. برای دریافت داده، سلول‌های ۱، ۲، ۳ و ۴ را
با SHA تازه و Run ID تازه اجرا کنید؛ نیازی به تکرار probe یا sample نیست. سلول ۴ در صورت
نیاز به بلوک تازه فقط یک بار URL می‌گیرد، retry ندارد و در 429 متوقف می‌شود. run و cache
قبلی حفظ شوند. انتخاب‌ها پس از مشاهدهٔ test یا کمبود صوت با seed دیگر جایگزین نمی‌شوند.

پروفایل v3 دو سقف متفاوت دارد: بررسی کامل TSV منبع حداکثر ۱۶MiB متن بازشده و
۴۰هزار ردیف؛ snapshot نگهداری‌شده و ردیف‌های خامِ منتخب، مجموعاً حداکثر ۸MiB و حداکثر
۵۰۰۰ رکورد snapshot. با سهمیهٔ ۶۰ گوینده × ۸ کلیپ، معمولاً حداکثر ۴۸۰ رکورد نگه داشته
می‌شود. این سقف بررسی منبع، افزایش صریح نسبت به توقف قبلی در اولین ۵۰۰۰ ردیف است؛
حجم اعلام‌شدهٔ TSV رسمی ۹٬۴۰۳٬۲۱۵ بایت است و در سقف متن منبع جا می‌گیرد.
سقف prefix فشردهٔ metadata همچنان ۱۶MiB و سقف تجمعی رزرو انتقال archive همچنان
۲۵۶MiB است؛ دریافت کل corpus صوتی مجاز نشده است. انتقال‌های ردشده/تکراری و حداقل ۹٬۶۹۹٬۳۲۹ بایت گزارش‌شدهٔ قبلی
در ledger باقی می‌مانند. تاریخچهٔ کامل گذشته معلوم نیست و این محدودیت در gate ثبت می‌شود.
گویندگان و کلیپ‌ها با hash ثابت در کل TSV محدود انتخاب می‌شوند؛ نمونهٔ یکنواخت از
تمام CV27 نیست. اگر بررسی کامل TSV در سقف‌ها تمام نشود، به اولین چند هزار ردیف fallback نمی‌شود.

## سلول ۱ — checkout دقیق و Run ID تازه

این سلول در شکست checkout هم log مستقل نگه می‌دارد. پوشهٔ قبلی یا تغییر محلی را حذف
نمی‌کند. نسخهٔ recipe قبلی دست نمی‌خورد؛ این مرحله نیازی به clone دوبارهٔ Icefall ندارد.

```bash
%%bash
set -euo pipefail
PILOT=/kaggle/working/surt-pilot-2
RUN_ID=pilot2-20261201-e
PROJECT_COMMIT=PASTE_FULL_PUSHED_COMMIT_SHA_HERE
[[ "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]]
[[ "$PROJECT_COMMIT" =~ ^[0-9a-f]{40}$ ]]
RUN="$PILOT/runs/$RUN_ID"
test ! -e "$RUN"
mkdir -p "$PILOT"
LOG="$PILOT/bootstrap-$RUN_ID-$(date -u +%Y%m%dT%H%M%S)-$$.log"
echo "کار: دریافت کد روی SHA تعیین‌شده و ساخت run تازه؛ log: $LOG"
trap 'status=$?; if [ "$status" -eq 0 ]; then tail -n 1 "$LOG"; else echo "خطا در checkout یا ساخت run ($status)؛ خروجی قبلی حفظ شد"; tail -n 25 "$LOG"; fi; exit "$status"' EXIT
(
set -euo pipefail
PROJECT=/kaggle/working/English-Streaming-ASR
REMOTE=https://github.com/manzourali/English-Streaming-ASR.git
if [ -d "$PROJECT/.git" ]; then
  test "$(git -C "$PROJECT" remote get-url origin)" = "$REMOTE"
  git -C "$PROJECT" diff --quiet
  git -C "$PROJECT" diff --cached --quiet
else
  test ! -e "$PROJECT"
  git clone --filter=blob:none --no-checkout "$REMOTE" "$PROJECT"
fi
git -C "$PROJECT" fetch --no-tags origin "$PROJECT_COMMIT"
git -C "$PROJECT" checkout --no-overwrite-ignore --detach "$PROJECT_COMMIT"
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$PROJECT_COMMIT"
# Bootstrap uses stdlib only; activate a previous venv if present.
if [ -x /kaggle/working/surt-venv-py312/bin/python ]; then
  source "$PROJECT/scripts/surt_pilot/env.sh"
fi
python3 "$PROJECT/scripts/surt_pilot/pipeline.py" init "$RUN"
printf '%s\n' "$PROJECT_COMMIT" > "$RUN/project-commit.txt"
printf '%s\n' "$RUN" > "$PILOT/active-run.txt"
echo "کد روی SHA $PROJECT_COMMIT قرار گرفت؛ run $RUN_ID تازه ساخته شد و دریافت داده صفر بود."
) > "$LOG" 2>&1
cp -n "$LOG" "$RUN/logs/$(basename "$LOG")"
```

## سلول ۲ — محیط پین‌شده، نصب فقط در صورت نبود محیط

```bash
%%bash
set -euo pipefail
PILOT=/kaggle/working/surt-pilot-2
RUN="$(cat "$PILOT/active-run.txt")"
[[ "$RUN" == "$PILOT"/runs/* ]]
test -d "$RUN/logs"
LOG="$RUN/logs/cell-02-$(date -u +%Y%m%dT%H%M%S)-$$.log"
echo "کار: بازیابی یا بررسی محیط با pinهای قبلی؛ log: $LOG"
trap 'status=$?; if [ "$status" -eq 0 ]; then tail -n 1 "$LOG"; echo "لاگ کامل: $LOG"; else echo "خطا ($status)؛ run و cache حفظ شدند"; tail -n 25 "$LOG"; fi; exit "$status"' EXIT
(
set -euo pipefail
WORK=/kaggle/working
PROJECT="$WORK/English-Streaming-ASR"
WHEELHOUSE=""
export UV_LINK_MODE=copy
unset UV_SYSTEM_PYTHON
if [ ! -x "$WORK/surt-venv-py312/bin/python" ]; then
  mkdir -p "$WORK/uv-bin"
  curl -LsSf https://astral.sh/uv/0.8.22/install.sh | env UV_INSTALL_DIR="$WORK/uv-bin" UV_NO_MODIFY_PATH=1 sh
  "$WORK/uv-bin/uv" venv --seed --python 3.12.10 "$WORK/surt-venv-py312"
  source "$WORK/surt-venv-py312/bin/activate"
  if [ -n "$WHEELHOUSE" ]; then
    (cd "$WHEELHOUSE" && sha256sum -c SHA256SUMS)
    python -m pip install --no-index --find-links "$WHEELHOUSE" -r "$PROJECT/configs/surt_base/requirements-kaggle.txt"
  else
    python -m pip install -r "$PROJECT/configs/surt_base/requirements-kaggle.txt" \
      --extra-index-url https://download.pytorch.org/whl/cu121 \
      -f https://k2-fsa.github.io/k2/cuda.html \
      -f https://csukuangfj.github.io/kaldifeat/cuda.html
  fi
fi
source "$PROJECT/scripts/surt_pilot/env.sh"
python -c 'import sys; assert sys.version_info[:3] == (3, 12, 10), sys.version'
python -m pip freeze > "$RUN/logs/freeze-$(date -u +%Y%m%dT%H%M%S)-$$.txt"
python -m pip check
python "$PROJECT/scripts/surt_base/dependencies.py" --report "$RUN/logs/dependencies-$(date -u +%Y%m%dT%H%M%S)-$$.json"
echo 'محیط Python 3.12.10 و تمام بسته‌های پین‌شده بررسی شدند؛ drift مشاهده نشد و هیچ مدل یا صوتی بارگذاری نشد.'
) > "$LOG" 2>&1
```

نصب جدید ممکن است بیش از زمان پردازش پایلوت طول بکشد؛ سقف ۹۰۰ ثانیه برای هر فرمان
pipeline است. شکست resolver/drift را با تغییر pin یا حذف cache حل نکنید؛ log را نگه دارید.

## سلول ۲ب — بررسی توکن از Kaggle Secrets، بدون دریافت صوت

نام Secret حساب شما `Persian_ASR_SURT` است؛ مقدار آن فقط برای فرایند فرزند در متغیر
محیطی استاندارد `MDC_API_KEY` قرار می‌گیرد. نام Secret با نام متغیر محیطی یکی نیست.

این یک سلول **پایتون** است؛ `%%bash` نگذارید. Secret و درخواست کنترلی HTTP با همان
Python میزبان notebook و `requests` موجود در آن اجرا می‌شوند تا با کد موفق کاربر یکسان
باشند. محیط عددی پین‌شدهٔ مرحلهٔ ۲ دست‌نخورده می‌ماند؛ پکیج تازه نصب نمی‌شود و نسخهٔ
requests/Python میزبان در گزارش ثبت می‌شود. POST بدون body و بدون Content-Type اجباری
ارسال می‌شود؛ GET کاتالوگ قبل از آن حذف شده است. header، کلید و پاسخ خام چاپ نمی‌شوند.
کاراکتر نامرئی U+200D گزارش‌شده در کلید حذف و قالب ASCII بررسی می‌شود.

به‌صورت پیش‌فرض فقط `/download` بررسی می‌شود: یک درخواست صدور لینک، بدون retry،
HEAD یا دریافت صوت. `CHECK_SAMPLE=False` را برای بررسی دسترسی حساب نگه دارید؛ sample
بررسی مستقلی است و تنها با `True` یک درخواست دوم می‌فرستد. این تغییر درخواست را با کد
موفق کاربر هماهنگ می‌کند، اما بدون اجرای Kaggle نمی‌توان رفع 403 را تضمین کرد.

```python
from pathlib import Path
import os
import subprocess
import sys
import time
from kaggle_secrets import UserSecretsClient

pilot = Path('/kaggle/working/surt-pilot-2')
run = Path((pilot / 'active-run.txt').read_text().strip())
if run.parent != pilot / 'runs' or not (run / 'logs').is_dir():
    raise RuntimeError('ابتدا سلول ۱ را با Run ID تازه اجرا کنید')
CHECK_SAMPLE = False
log_path = run / 'logs' / f'cell-02b-access-{time.time_ns()}.log'
print(f'کار: بررسی دسترسی دیتاست با requests؛ sample اختیاری={CHECK_SAMPLE}؛ log: {log_path}')
try:
    secret = UserSecretsClient().get_secret('Persian_ASR_SURT')
except Exception:
    raise RuntimeError('Secret با نام Persian_ASR_SURT و دسترسی notebook را در Kaggle تنظیم کنید') from None
child_env = dict(os.environ)
child_env['MDC_API_KEY'] = secret
try:
    with log_path.open('x') as log:
        completed = subprocess.run([
            sys.executable,
            '/kaggle/working/English-Streaming-ASR/scripts/surt_pilot/access.py', str(run),
            *(['--check-sample'] if CHECK_SAMPLE else [])
        ], env=child_env, stdout=log, stderr=subprocess.STDOUT)
finally:
    child_env.pop('MDC_API_KEY', None)
    del secret
lines = log_path.read_text().splitlines()
print('\n'.join(lines[-5:]))
if completed.returncode:
    raise RuntimeError(f'بررسی API کامل نشد؛ exit={completed.returncode}؛ log و گزارش را حفظ کنید')
```

اگر فقط HTTP 403 دیده‌اید، خط کامل تعیین‌کننده است: `download HTTP=403` یعنی همین
درخواست صدور لینک رد شده است؛ sample هنوز درخواستی نداشته است. `download HTTP=200`
و `sample HTTP=403` یعنی دسترسی دیتاست تأیید شده و فقط بررسی sample رد شده است؛ این
حالت شکست توکن محسوب نمی‌شود. علت دقیق 403 در اجرای قبلی کاربر مشخص نیست: نسخهٔ قدیمی
از urllib در venv و POST با `{}` استفاده می‌کرد، درحالی‌که کد موفق کاربر requests میزبان
و POST بدون body بود. تفاوت client/بدنه علت‌های محتمل‌اند و اثبات نشده‌اند.

برای اعمال تغییر، ابتدا کاربر commit/push کند؛ سلول ۱ را با SHA دقیق تازه و Run ID تازه،
سپس سلول ۲ و ۲ب اجرا کنید. محیط موجود در سلول ۲ فقط ممیزی می‌شود. run شکست‌خوردهٔ
`pilot2-20261120-a` و logهای آن حفظ شوند؛ فایل‌ها را در همان run ویرایش یا overwrite نکنید.
از هر دو گزارش HTTP status و نوع پاسخ استفاده کنید؛ پاسخ HTML/challenge می‌تواند به
بررسی لایهٔ وب کمک کند ولی به‌تنهایی علت را اثبات نمی‌کند. کلید و URL را ارسال نکنید.

`download HTTP=200` همراه `authenticated_access_confirmed=true` یعنی صدور لینک واقعی
تأیید شده است. sample برابر 404 یعنی دیتاست یافت نشد یا sample منتشر نشده؛ از این status
به‌تنهایی «حتماً sample ندارد» نتیجه نگیرید. پاسخ 200 sample همراه حجم زیر سقف نیز هنوز
کفایت metadata/split را اثبات نمی‌کند. هیچ URL موقتی ذخیره نمی‌شود و این سلول جای سلول ۴
را نمی‌گیرد. خروجی گزارش در review archive حفظ می‌شود. نمونه‌کد `curl -o` کاربر و
`download_dataset/load_dataset` را در این پایلوت اجرا نکنید؛ سقف دریافت محدود باقی است.
پیوست جدید کاربر ثابت می‌کند HEAD موفق شرط لازم نیست: HEAD برابر 403 و GET Range
برابر 206 بوده است. این سلول HEAD نمی‌فرستد و همچنان هیچ body آرشیوی دریافت نمی‌کند.
filename/size/checksum پاسخ تازه با metadata آرشیوِ شواهد بازبینی‌شده مقایسه می‌شوند؛
تغییر/فقدان آن‌ها مانع ادامهٔ خودکار است، نه مجوز تغییر pin. هش کامل archive محاسبه نشده است.

خواندن prefix در کد ارسالی کاربر، امکان مشاهدهٔ metadata را نشان داد، اما ۹٫۲۵MiB انتقال
و فقط ۴ گوینده گزارش کرد؛ هنوز دریافت مطابق سقف metadata و صوت منتخب ثابت نیست.
آن کد را جای سلول ۴ قرار ندهید. فایل کامل ۵۰۰۰ردیفی یا ledger خصوصی همان آزمایش را
برای حفظ provenance نگه دارید؛ ۴۹۹۷ ردیف در پیوست شناسه ندارند. این بررسی صرفاً
metadata دسترسی منبع بود، نه مصرف مدل/کیفیت test؛ این کمبود به‌تنهایی دلیل حذف کل pool نیست.
[جزئیات ممیزی و کنترل‌های لازم برای Range](SURT_PILOT_DATA_CONTRACT_FA.md).

اگر probe موفق شد، مسیر و SHA256 گزارش و زمان آن را در `account_access_evidence` و
`access_verified_at` receipt خصوصی ارجاع دهید. فیلدهای `official_subset_route` و مدرک
metadata را فقط پس از احراز subset تکمیل کنید؛ لینک archive کامل جای آن‌ها نیست.

## سلول ۳ — بازیابی mini و تست قرارداد مرحلهٔ ۲

```bash
%%bash
set -euo pipefail
PILOT=/kaggle/working/surt-pilot-2
RUN="$(cat "$PILOT/active-run.txt")"
[[ "$RUN" == "$PILOT"/runs/* ]]
test -d "$RUN/logs"
LOG="$RUN/logs/cell-03-$(date -u +%Y%m%dT%H%M%S)-$$.log"
echo "کار: اعتبارسنجی mini پذیرفته‌شده و اجرای تست‌های داده/متن روی Kaggle؛ log: $LOG"
trap 'status=$?; if [ "$status" -eq 0 ]; then tail -n 1 "$LOG"; echo "لاگ کامل: $LOG"; else echo "خطا ($status)؛ run و cache حفظ شدند"; tail -n 25 "$LOG"; fi; exit "$status"' EXIT
(
set -euo pipefail
source /kaggle/working/English-Streaming-ASR/scripts/surt_pilot/env.sh
MINI_INPUT=""
python - "$RUN" "$MINI_INPUT" <<'PYCODE'
import json, sys
from pathlib import Path
from support import restore
report = restore(Path(sys.argv[2]) if sys.argv[2] else None)
with (Path(sys.argv[1]) / 'private/restored-mini.json').open('x') as f:
    json.dump(report, f, indent=2)
print('mini پذیرفته‌شده با hashهای قبلی در مسیر canonical معتبر است؛ مراحل قبلی اجرا نشدند.')
PYCODE
cd "$PROJECT"
python -m unittest discover -s tests -p 'test_surt_pilot*.py' -v
python - "$RUN" <<'PYCODE'
import hashlib, json, subprocess, sys
from pathlib import Path
run=Path(sys.argv[1])
tests=sorted(Path('tests').glob('test_surt_pilot*.py'))
with (run/'tests-passed.json').open('x') as f:
    json.dump(dict(status='passed', suites={str(test): hashlib.sha256(test.read_bytes()).hexdigest() for test in tests},
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
        scope='contract unit tests only; not real CV27 or ASR quality evidence'), f, indent=2)
print('mini بازیابی/تأیید شد و تست‌های قرارداد متن، split، حذف exposure، سقف و قفل hash پاس شدند؛ شواهد CV27 هنوز لازم است.')
PYCODE
) > "$LOG" 2>&1
```

اگر mini خصوصی ناقص است، مسیر واقعی پوشهٔ کامل را در `MINI_INPUT` قرار دهید. این سلول
وزن یا feature را برای محاسبه load نمی‌کند؛ فایل‌ها فقط hash/بازیابی می‌شوند. شکست به
معنی لزوم اجرای دوبارهٔ 1A/1B نیست. receipt و metadata هنوز لازم نیستند.

## سلول ۴ — انتخاب تازه از فایل‌های کامل موجود در cache، بدون شبکه

اصلاح v5 پس از اجرای h: تقاطع با pool قدیمی ۴۲۰ردیفی زودتر از موعد انجام می‌شد و
فقط ۲۴ کلیپ از ۳ گوینده می‌داد. اکنون ابتدا همهٔ فایل‌های کامل cache فهرست و با کل
train.tsv محدود و معتبر تطبیق داده می‌شوند، سپس نمونه‌گیری گوینده/کلیپ با همان seed
و سقف‌ها انجام می‌شود. هیچ دانلود تازه‌ای نداریم؛ کافی‌بودن cache هنوز اثبات نشده است.
پس از commit/push توسط کاربر، سلول‌های ۱، ۲، ۳ و ۴ را با SHA دقیق تازه و Run ID
استفاده‌نشده (مثلاً `pilot2-20261202-a`) اجرا کنید. ابتدا سلول ۷ اجرای h را حفظ کند.
اگر باز کمتر از شش گویندهٔ مستقل باقی ماند، محدودیت واقعی cache است؛ gate باز می‌ماند.

اصلاح v4 پس از توقف `pilot2-20261201-d`: سقف تجمعی ۲۵۶MiB پر شده است؛ اینجا
درخواست API/storage تازه، افزایش سقف یا پاک‌کردن ledger نداریم. ابتدا همهٔ اعضای کامل
موجود در cache فقط با خواندن بایت و hash فهرست و سپس با کل metadata منبع تطبیق داده می‌شوند.
سپس در **Run ID تازه** انتخاب و split فریز و فقط فایل‌های منتخب از cache کپی می‌شوند.
هیچ صوتی قبل از split decode/شنیده/برای مدل مصرف نمی‌شود. انتخاب قبلی ۱۲۸تایی و هفت
فایل آن دست‌نخورده می‌مانند؛ این کار کم‌کردن test قبلی به هفت فایل نیست.

این انتخاب به موجودبودن فایل در prefix وابسته است و نمونهٔ یکنواخت corpus نیست. حداقل
دو گوینده در هر split و حذف برخوردهای mini از held-out حفظ می‌شوند؛ اگر cache کافی
نباشد، توقف می‌شود. در این سلول Secret لازم نیست. نسخهٔ جدید هنوز روی Kaggle اجرا نشده است.

اگر notebook هنوز `acquire.py` را صدا می‌زند و پیام
`Network acquisition is disabled in this profile` می‌دهد، کد سلول قدیمی است؛ روشن‌بودن
Internet یا تغییر Secret این توقف را برطرف نمی‌کند. **کل محتوای سلول ۴ را با بلوک زیر
جایگزین کنید**؛ به‌روزرسانی checkout به‌تنهایی سلول ذخیره‌شدهٔ notebook را تغییر نمی‌دهد.
این guard پیش از ساخت `private/acquisition/` متوقف می‌شود؛ اگر تنها شکست run همین
پیام بوده و این پوشه وجود ندارد، می‌توانید سلول اصلاح‌شده را در همان run با همان SHA
اجرا کنید. اگر پوشه وجود دارد یا SHA/config را تغییر داده‌اید، شواهد را با سلول ۷ حفظ
و run تازه بسازید. cache و ledger قبلی باید باقی بمانند.

```python
from pathlib import Path
import subprocess
import sys
import time

pilot = Path('/kaggle/working/surt-pilot-2')
run = Path((pilot / 'active-run.txt').read_text().strip())
if run.parent != pilot / 'runs' or not (run / 'logs').is_dir():
    raise RuntimeError('ابتدا سلول ۱ را با SHA تازه و Run ID تازه اجرا کنید')
if (run / 'private/acquisition').exists():
    raise RuntimeError('این run قبلاً دریافت/بررسی cache را شروع کرده؛ سلول ۷ را اجرا و run تازه بسازید؛ cache را حفظ کنید')
EXTRA_LEDGERS = ''
command = [sys.executable,
    '/kaggle/working/English-Streaming-ASR/scripts/surt_pilot/cache_subset.py', str(run)]
if EXTRA_LEDGERS:
    command += ['--ledgers', EXTRA_LEDGERS]
log_path = run / 'logs' / f'cell-04-acquire-{time.time_ns()}.log'
print(f'کار: فهرست cache موجود، split تازه و کپی بدون دانلود؛ log: {log_path}')
with log_path.open('x') as log:
    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
print('\n'.join(log_path.read_text().splitlines()[-8:]))
if completed.returncode:
    raise RuntimeError(f'انتخاب از cache کامل نشد؛ exit={completed.returncode}؛ run و cache را حفظ و سلول ۷ را اجرا کنید')
```

فیلتر availability پیش از plan، در `available-metadata.jsonl` ثبت می‌شود. فایل ناقص در
انتهای prefix واجد شرایط نیست. مقدار `cache_ledger_unchanged` باید true و دریافت شبکه
و درخواست‌های API/storage همگی صفر باشند.

خروجی‌ها زیر `private/acquisition/` ساخته می‌شوند: pool منبع، فهرست کلیپ‌های کامل موجود، metadata منتخب، ردیف‌های خام منتخب،
`metadata-sampling.json` شامل count/hash کل TSV و روش انتخاب، receipt،
ledger بررسی‌ها و `clips/` برای MP3های انتخاب ثابت. گزارش بدون شناسه/متن در
`review/acquisition-summary.json` است. `selection.jsonl` و قفل آن پیش از کپی صوت ساخته
می‌شوند. نبود گویندهٔ مستقل یا cache ناقص/ناسازگار توقف واقعی است؛ پس از فریز،
انتخاب را با فایل دیگر یا seed تازه پر نکنید.

بلوک‌های cache در اجرای قبلی با کنترل Range دریافت شده‌اند؛ اکنون فقط اندازه و hash
آن‌ها دوباره بررسی می‌شود و هیچ GET/POST تازه نداریم. cache و ledger در مسیر زیر می‌مانند:
`/kaggle/working/surt-pilot-2/acquisition-cache/`.
در session تازه این پوشه را هم خصوصی و با حفظ ledger بازیابی کنید؛ حذفش برای دورزدن
بودجه مجاز نیست. رزرو درخواست ناموفق نیز بازپرداخت خودکار نمی‌شود؛ مقدار رزرو و مقدار
بدنهٔ واقعاً خوانده‌شده جدا هستند. هیچ صوتی در این سلول decode یا برای آموزش مصرف نمی‌شود.

برای توقف بودجهٔ اجرای قبل، ابتدا سلول ۷ را روی run قبلی برای حفظ شواهد اجرا
کنید. سپس پس از commit/push، سلول‌های ۱، ۲، ۳ و ۴ را با SHA تازه و Run ID جدید مثل
`pilot2-20261201-e` اجرا کنید. cache و ledger همان مسیر قبلی را حفظ کنید؛ نه نیازی به
پاک‌کردن cache است و نه به تغییر Secret/seed. بخش موجود cache با hash بازاستفاده می‌شود؛
بلوک مفقود فقط انتهای cache را مشخص می‌کند و هیچ دریافت/رزرو تازه‌ای انجام نمی‌شود.

در خلاصهٔ cache-only، `metadata_source_rows_scanned` و `metadata_source_speakers_seen` کل
TSV بررسی‌شده را توصیف می‌کنند؛ `metadata_rows` و `metadata_speakers` pool نگهداری‌شده‌اند.
`archive_body_bytes_this_attempt=0` فقط یعنی این تلاش body تازه نخوانده است؛ صفر بودن
کل انتقال تاریخی نیست. گزارش جمع رزرو و cache جداست.

**سلول ۵ را فقط پس از موفقیت کامل سلول ۴ اجرا کنید.** در شکست، سلول ۷ را برای حفظ
شواهد اجرا کنید؛ full download، ساخت mixture و آموزش راه رفع خطا نیستند.

## سلول ۵ — بررسی صوت همان انتخاب، بدون پرکردن جای حذف‌ها

اصلاح پس از اجرای `pilot2-20261202-a`: هر ۶۴ فایل با پیام ترکیبی
`Invalid/partial/nonfinite decode` حذف شد؛ گزارش قدیمی اختلاف تعداد نمونه و NaN/Inf را
جدا نکرده و علت نهایی از آن معلوم نیست. دیگر برابری طول اعلامی MP3 با خروجی decoder
شرط سلامت نیست؛ مدت از نمونه‌های واقعی با خواندن محدود تا EOF محاسبه می‌شود. طول اعلامی،
طول decode و اختلافشان در manifest ثبت می‌شود. دادهٔ خالی، NaN/Inf، خطای decoder،
مدت خارج از سقف و اختلاف طول فرمت غیر MP3 همچنان حذف می‌شوند. اختلاف طول MP3 یک
مانع بازبینی مستقل سلامت منبع در gate نهایی است؛ به معنی تأیید کامل‌بودن منبع نیست.

پس از commit/push، SHA دقیق تازه و Run ID استفاده‌نشده مثل `pilot2-20261202-b` را
در سلول ۱ بگذارید و سلول‌های ۱، ۲، ۳، ۴، ۵ را اجرا کنید. run قبلی، انتخاب و cache را
حفظ کنید؛ ۲ب لازم نیست. نسخهٔ جدید تست‌های decoder با fixture ساختگی را در سلول ۳
روی Kaggle اجرا می‌کند. فقط در صورت موفقیت ۵ به ۶ بروید؛ ۷ را برای حفظ خروجی‌ها اجرا
کنید. seed، سقف و سیاست split تغییر نکرده‌اند؛ تنظیمات را از کیفیت test تغییر ندهید.

```bash
%%bash
set -euo pipefail
PILOT=/kaggle/working/surt-pilot-2
RUN="$(cat "$PILOT/active-run.txt")"
[[ "$RUN" == "$PILOT"/runs/* ]]
test -d "$RUN/logs"
LOG="$RUN/logs/cell-05-$(date -u +%Y%m%dT%H%M%S)-$$.log"
echo "کار: decode محدود و اندازه‌گیری صوت با حفظ raw و normalized در manifest؛ log: $LOG"
trap 'status=$?; if [ "$status" -eq 0 ]; then tail -n 1 "$LOG"; echo "لاگ کامل: $LOG"; else echo "خطا ($status)؛ run و cache حفظ شدند"; tail -n 25 "$LOG"; fi; exit "$status"' EXIT
(
set -euo pipefail
source /kaggle/working/English-Streaming-ASR/scripts/surt_pilot/env.sh
AUDIO_ROOT="$RUN/private/acquisition/clips"
python "$PROJECT/scripts/surt_pilot/pipeline.py" audio "$RUN" --audio-root "$AUDIO_ROOT"
) > "$LOG" 2>&1
```

ورودی فقط فایل‌های کلیپ با basename اصلی است؛ آرشیو قابل قبول نیست. همهٔ اندازه‌ها قبل
از خواندن صوت با رزرو طرح کنترل می‌شوند؛ فایل خراب، مدت نامعتبر و duplicate با دلیل حذف
می‌شوند. decoder ورودی را resample/mono می‌کند؛ شکل و rate اصلی و خروجی جدا ثبت می‌شوند.
این سلول صرفاً سلامت فنی را گزارش می‌کند و ادعای تأیید شنیداری ندارد.

اگر سلول ۵ با `Audio exclusions left insufficient split clips` متوقف شد، این پیام علت
حذف نیست؛ فقط ناکافی‌شدن یکی از splitها بعد از حذف را نشان می‌دهد. قبل از تغییر کدک،
مدت مجاز، seed یا split، سلول تشخیصی زیر را اجرا کنید. هیچ صوتی پردازش نمی‌شود و چیزی
نمی‌نویسد؛ روی run قدیمی نیز کار می‌کند. خروجی را برای بررسی علت بفرستید. سلول ۶ را
اجرا نکنید و سلول ۵ را روی همان run تکرار نکنید؛ سلول ۷ شواهد را حفظ می‌کند.

```python
from pathlib import Path
from collections import Counter
import json

pilot = Path('/kaggle/working/surt-pilot-2')
run = Path((pilot / 'active-run.txt').read_text().strip())
report = json.loads((run / 'review/audio-summary.json').read_text())
excluded = [json.loads(line) for line in
            (run / 'private/exclusions-audio.jsonl').read_text().splitlines() if line]
print('کار: خواندن گزارش موجود؛ بدون decode، دانلود یا تغییر فایل')
print(json.dumps(report, ensure_ascii=False, indent=2))
reasons = Counter(item['reason'].replace(item['source_id'], '<clip>') for item in excluded)
print('علت‌های حذف (شناسهٔ کلیپ پوشانده شده):')
for reason, count in reasons.most_common():
    print(f'{count}: {reason}')
```

در نسخهٔ جدید، خود سلول ۵ شمار کلیپ/گویندهٔ باقی‌مانده در هر split و دستهٔ علت حذف‌ها
را پیش از توقف چاپ می‌کند. این اصلاح تشخیصی است؛ حداقل‌ها یا معیارهای حذف تغییر نمی‌کنند.

## سلول ۶ — tokenizer فقط با train، سپس گزارش بدون tune

```bash
%%bash
set -euo pipefail
PILOT=/kaggle/working/surt-pilot-2
RUN="$(cat "$PILOT/active-run.txt")"
[[ "$RUN" == "$PILOT"/runs/* ]]
test -d "$RUN/logs"
LOG="$RUN/logs/cell-06-$(date -u +%Y%m%dT%H%M%S)-$$.log"
echo "کار: ساخت BPE train، فریز vocabulary و گزارش پوشش splitها؛ log: $LOG"
trap 'status=$?; if [ "$status" -eq 0 ]; then tail -n 1 "$LOG"; echo "لاگ کامل: $LOG"; else echo "خطا ($status)؛ run و cache حفظ شدند"; tail -n 25 "$LOG"; fi; exit "$status"' EXIT
(
set -euo pipefail
source /kaggle/working/English-Streaming-ASR/scripts/surt_pilot/env.sh
python "$PROJECT/scripts/surt_pilot/pipeline.py" tokenizer "$RUN"
python "$PROJECT/scripts/surt_pilot/pipeline.py" finalize "$RUN"
python - "$RUN" <<'PYCODE'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
report = json.loads((run/'review/tokenizer-summary.json').read_text())
result = json.loads((run/'review/result.json').read_text())
counts = '، '.join(f"{split}: {item['unknown']}/{item['tokens']} unknown" for split, item in report['splits'].items())
print(f"BPE با {report['actual_vocab']} قطعه فریز شد؛ {counts}؛ gate={result['gate_2']} با {len(result['blockers'])} مانع؛ test برای tune استفاده نشد.")
PYCODE
) > "$LOG" 2>&1
```

`tokenizer-summary.json` پوشش، unknown و round-trip train/validation/test را دارد؛
برای گزارش نامطلوب test تنظیمات عوض نکنید. کیفیت بازشناسی یا سازگاری checkpoint از آن
نتیجه نمی‌شود. `finalize` در نبود شواهد تداوم گوینده و duplicate gate را باز نگه می‌دارد.
`REVIEW_REQUIRED` نیز نیازمند بازبینی است. اگر فرمان tokenizer شکست بخورد finalize اجرا
نمی‌شود؛ لاگ و `failure-*.json` حفظ می‌شوند.

## سلول ۷ — آرشیو کوچک حتی پس از شکست؛ حفظ restart خصوصی

```bash
%%bash
set -euo pipefail
PILOT=/kaggle/working/surt-pilot-2
RUN="$(cat "$PILOT/active-run.txt")"
[[ "$RUN" == "$PILOT"/runs/* ]]
test -d "$RUN/logs"
LOG="$RUN/logs/cell-07-$(date -u +%Y%m%dT%H%M%S)-$$.log"
echo "کار: بسته‌بندی summaryهای قابل بازبینی بدون صوت و متن؛ log: $LOG"
trap 'status=$?; if [ "$status" -eq 0 ]; then tail -n 1 "$LOG"; echo "لاگ کامل: $LOG"; else echo "خطا ($status)؛ run و cache حفظ شدند"; tail -n 25 "$LOG"; fi; exit "$status"' EXIT
(
set -euo pipefail
source /kaggle/working/English-Streaming-ASR/scripts/surt_pilot/env.sh
python "$PROJECT/scripts/surt_pilot/pipeline.py" archive "$RUN"
python "$PROJECT/scripts/surt_pilot/restart.py" pack "$RUN"
echo "review کوچک و restart خصوصی با hash ساخته شدند؛ هر دو کنار run هستند و restart برای انتشار نیست."
) > "$LOG" 2>&1
```

آرشیو `pilot2-...-review-....tar.gz` کنار run ساخته می‌شود؛ هر بار نام تازه دارد.
فقط summaryهای review و نتیجهٔ تست و hashهای آن‌ها وارد می‌شوند؛ full log، متن، شناسه،
vocabulary، receipt، وزن و صوت بیرون review هستند. برای خطای دقیق، log همان سلول را در
فضای خصوصی ببینید؛ failureهای کامل هم خصوصی‌اند. `review/status.json` وضعیت آغازین است؛
اگر `review/result.json` وجود داشت نتیجهٔ نهایی را بخوانید، نبود آن یعنی کار کامل نشده است.

برای restart، کل `$RUN` را به‌همراه logها، manifest، tokenizer، raw metadata، receipt و
صوت canonical **خصوصی** حفظ کنید؛ ورودی رسمی اصلی، full mini پذیرفته‌شده و wheelhouse/
freeze قبلی را هم نگه دارید. سلول ۷ index دارای SHA256 تمام فایل‌ها را در restart خصوصی ذخیره می‌کند. برای بازیابی،
پس از checkout همان SHA و source محیط، فرمان زیر را فقط روی Kaggle اجرا کنید؛
restore تمام hashها را پیش از نوشتن می‌سنجد و مقصد موجود را رد می‌کند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/English-Streaming-ASR/scripts/surt_pilot/env.sh
ARCHIVE=/kaggle/input/REPLACE_PRIVATE_RESTART/pilot2-REPLACE-PRIVATE-restart.tar.gz
RESTORE_LOG=/kaggle/working/pilot2-restore-$(date -u +%Y%m%dT%H%M%S)-$$.log
echo "کار: بازیابی restart خصوصی پس از کنترل hash؛ log: $RESTORE_LOG"
trap 'status=$?; if [ "$status" -eq 0 ]; then tail -n 1 "$RESTORE_LOG"; else echo "بازیابی ناموفق؛ پوشهٔ قبلی حفظ شد"; tail -n 25 "$RESTORE_LOG"; fi; exit "$status"' EXIT
python "$PROJECT/scripts/surt_pilot/restart.py" restore "$ARCHIVE" > "$RESTORE_LOG" 2>&1
```

این بازیابی active-run را تغییر نمی‌دهد؛ run بازسازی‌شده سابقهٔ محفوظ است. برای تلاش
جدید از سلول ۱ و Run ID تازه شروع کنید.  مسیر canonical این run را عیناً حفظ کنید چون manifest مطلق است؛
پوشهٔ موجود merge یا overwrite نشود. برای تلاش تازه، Run ID جدید و plan تازهٔ ثبت‌شده
لازم است؛ test قبلاً دیده‌شده همچنان exposed محسوب می‌شود. cache قدیمی پاک نشود.
هیچ‌یک از این مراحل commit/push نمی‌کند.

فایل‌های اصلی برای تفسیر: `plan-summary.json` تعداد/رزرو و hash انتخاب؛
`audio-summary.json` آمار واقعی/حذف/محدودیت duplicate؛ `tokenizer-summary.json` پوشش
بدون tune و وضعیت انتقال UNVERIFIED؛ `result.json` gate و موانع. قرارداد کامل schema،
سیاست فارسی/لاتین و شروط پذیرش در سند همراه است. تا بازبینی و رفع موانع، مرحلهٔ ۳،
FastMSS و آموزش شروع نشوند.
