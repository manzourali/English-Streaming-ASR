# فاز مستقل بررسی آکوستیکی فارسی — پنج gate پیش از تولید

این راهنما به درخواست ۲۰۲۶-۱۲-۰۴ مربوط است. مراحل قبلی، دادهٔ LibriCSS، وزن‌ها و
نتایج پذیرفته‌شده تغییر نمی‌کنند. هیچ آموزش، vocabulary transfer یا تقسیم داده انجام
نمی‌شود. اجرای زیر فقط در Kaggle است؛ موفقیت واقعی آن هنوز مشاهده نشده است.
[Audit و طرح](experiments/persian_acoustic_phase1_audit_2026-12-04.md).

ترتیب الزامی: **Audit → دریافت محدود CV27 → هم‌ترازی فارسی → یک نمونهٔ FastMSS →
همان نمونه در SURT اصلی → گزارش پنج gate → تأیید کاربر → کالیبراسیون → تولید کامل**.
هیچ فرمان smoke به‌طور خودکار چهار ساعت تولید نمی‌کند.

## ۱. checkout مستقل از SHA دقیق push‌شده

کاربر تغییرات را commit/push می‌کند؛ مقدار زیر باید SHA کامل همان commit باشد.
هیچ branch/commit/push از طرف این پیاده‌سازی انجام نمی‌شود. Internet و یک GPU فعال
باشند. سلول‌های shell همگی با `%%bash` شروع می‌شوند؛ shell state به سلول بعد نمی‌رود.

```bash
%%bash
set -euo pipefail
PROJECT_COMMIT=""  # SHA کامل ۴۰حرفی push‌شده
ACOUSTIC=/kaggle/working/persian-acoustic-phase1
PROJECT="$ACOUSTIC/project"
mkdir -p "$ACOUSTIC"
BOOT_LOG="$ACOUSTIC/bootstrap-$(date -u +%s)-$$.log"
set +e
(
set -euo pipefail
[[ "$PROJECT_COMMIT" =~ ^[0-9a-f]{40}$ ]]
if [ ! -d "$PROJECT/.git" ]; then
  test ! -e "$PROJECT"
  git clone --filter=blob:none --no-checkout https://github.com/manzourali/English-Streaming-ASR.git "$PROJECT"
fi
test "$(git -C "$PROJECT" remote get-url origin)" = https://github.com/manzourali/English-Streaming-ASR.git
test -z "$(git -C "$PROJECT" status --porcelain)"
git -C "$PROJECT" fetch --no-tags origin "$PROJECT_COMMIT"
git -C "$PROJECT" checkout --no-overwrite-ignore --detach "$PROJECT_COMMIT"
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$PROJECT_COMMIT"
RUN="$ACOUSTIC/runs/fa-acoustic-$(date -u +%Y%m%dT%H%M%S)-$(python3 -c 'import secrets; print(secrets.token_hex(3))')"
python3 "$PROJECT/scripts/persian_acoustic/run.py" init "$RUN"
printf '%s\n' "$RUN" > "$ACOUSTIC/active-run.txt"
) > "$BOOT_LOG" 2>&1
STATUS=$?
set -e
tail -n 8 "$BOOT_LOG"
exit "$STATUS"
```

تکرار سلول ۱ attempt تازه می‌سازد. برای ادامهٔ همان run سلول ۱ را تکرار نکنید.
فایل‌ها و markerها را حذف نکنید. اگر source/config تغییر کرده، attempt تازه لازم است.

## ۲. محیط پایه، session قبلی یا تازه

اگر `/kaggle/working/surt-venv-py312/bin/python` موجود است فقط audit می‌شود. در session
تازه، همان Python و freeze پذیرفته‌شده نصب می‌شوند؛ نیازی به اجرای آزمایش 1A نیست.
این محیط مشترک است؛ setup اختصاصی FastMSS هیچ بستهٔ ML پایه را تغییر نمی‌دهد.

```bash
%%bash
set -euo pipefail
export ACOUSTIC=/kaggle/working/persian-acoustic-phase1
export PROJECT="$ACOUSTIC/project"
export RUN="$(cat "$ACOUSTIC/active-run.txt")"
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 02-base bash <<'SH'
set -euo pipefail
export UV_LINK_MODE=copy
unset UV_SYSTEM_PYTHON
if [ ! -x /kaggle/working/surt-venv-py312/bin/python ]; then
  mkdir -p "$ACOUSTIC/uv-bin"
  curl -LsSf https://astral.sh/uv/0.8.22/install.sh | env UV_INSTALL_DIR="$ACOUSTIC/uv-bin" UV_NO_MODIFY_PATH=1 sh
  "$ACOUSTIC/uv-bin/uv" venv --seed --python 3.12.10 /kaggle/working/surt-venv-py312
  source /kaggle/working/surt-venv-py312/bin/activate
  python -m pip install -r "$PROJECT/configs/surt_base/requirements-kaggle.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -f https://k2-fsa.github.io/k2/cuda.html -f https://csukuangfj.github.io/kaldifeat/cuda.html
fi
source /kaggle/working/surt-venv-py312/bin/activate
python "$PROJECT/scripts/surt_base/dependencies.py" --report "$RUN/logs/base-$(date -u +%s)-$$.json"
python -m pip check
if ! python -c 'import importlib.metadata as m; assert m.version("pyloudnorm")=="0.1.1" and m.version("future")=="1.0.0"'; then
  python -m pip install --no-deps --require-hashes --only-binary=:all: \
    --constraint "$PROJECT/configs/surt_base/requirements-kaggle.txt" \
    -r "$PROJECT/configs/surt_libricss_eval/requirements-extra.txt"
fi
python -m pip check
SH
```

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 02-overlay bash "$PROJECT/scripts/persian_acoustic/setup.sh"
```

FastMSS با revision ثابت و `--no-deps` در overlay مستقل نصب می‌شود. forced aligner در
venv جدا با `--system-site-packages` همان Torch/torchaudio پایه را می‌خواند. `pip check`
و audit هر دو محیط الزامی‌اند. FastMSS در `__init__` حتی برای حالت بدون RIR به
`pyroomacoustics==0.8.6` نیاز دارد؛ این نسخه در Linux/Python 3.12 build بومی می‌خواهد.
`pybind11==2.13.6` ابتدا در overlay و سپس آن بسته بدون تغییر numpy/scipy نصب می‌شوند.
adapter مستقیماً simulator را صدا می‌زند و recipe چندپردازشی را import نمی‌کند. اگر نصب نیمه‌کاره
ماند، محیط را پاک نکنید؛ log را بررسی کنید. نسخه‌ها بدون بررسی عوض نشوند.

## ۳. دریافت محدود CV27 با Secret موجود

این یک سلول **Python میزبان notebook** است، همان روش موفق قبلی؛ نه Python عددی venv.
Secret با `UserSecretsClient().get_secret('Persian_ASR_SURT')` خوانده و فقط در environment
فرزند با نام `MDC_API_KEY` ارسال می‌شود. کلید یا لینک امضاشده در notebook/log ذخیره نمی‌شود.
نام Secret را عوض نکنید و token را در سلول ننویسید.

```python
from pathlib import Path
import os, subprocess, sys, time
from kaggle_secrets import UserSecretsClient
root = Path('/kaggle/working/persian-acoustic-phase1')
run = Path((root / 'active-run.txt').read_text().strip())
assert run.parent == root / 'runs'
log_path = run / 'logs' / f'03-acquire-{time.time_ns()}.log'
secret = UserSecretsClient().get_secret('Persian_ASR_SURT')
child_env = dict(os.environ)
child_env['MDC_API_KEY'] = secret
try:
    with log_path.open('x') as log:
        result = subprocess.run([sys.executable, str(root / 'project/scripts/persian_acoustic/run.py'),
                                 'acquire', str(run)], env=child_env, stdout=log, stderr=subprocess.STDOUT)
finally:
    child_env.pop('MDC_API_KEY', None)
    del secret
print(f'acquire exit={result.returncode}; evidence={run}; log={log_path}')
if result.returncode:
    raise RuntimeError('Bounded CV27 stage failed; inspect blocked-status/failure files; preserve cache and ledger')
```

کش پیش‌فرض همان `/kaggle/working/surt-pilot-2/acquisition-cache` و ledger آن است. در session
تازه، کش و ledger قبلی را با هم در مسیر اصلی restore کنید؛ تغییر cache_root یا حذف ledger
راه عبور از سقف نیست. اگر کشی قبلاً وجود نداشته، دریافت تازه فقط تا ۱۶MiB در این فرمان
و زیر سقف تجمعی قدیمی ۲۵۶MiB انجام می‌شود. آرشیو gzip ترتیبی است؛ ممکن است همین سقف
برای حداقل ۸ کلیپ از دو گوینده کافی نباشد. در آن صورت توقف صحیح است، نه افزایش خودکار
سقف یا دریافت کامل ۱۰+GB. بخش صوت فقط اعضای کامل و checksumشده را انتخاب می‌کند.
HTTP=200 صدور لینک به‌تنهایی این gate را پاس نمی‌کند؛ صوت کامل و metadata لازم‌اند.
پاسخ 429 حداکثر دو retry با backoff محدود دارد؛ Retry-After بزرگ‌تر از بودجه موجب توقف است.

## ۴. snapshot پین‌شدهٔ aligner و هم‌ترازی واقعی

مدل فارسی XLSR در revision ثابت جدا از SURT دریافت می‌شود. سقف مدل ۱٫۴GB، با ledger
و مقایسهٔ SHA256 برای LFS و Git blob ID برای metadata است. مدل انگلیسی SURT تغییر نمی‌کند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 04-align bash <<'SH'
set -euo pipefail
"$ALIGN_ENV/bin/python" "$PROJECT/scripts/persian_acoustic/download_aligner.py" "$RUN" "$ALIGN_MODEL"
"$ALIGN_ENV/bin/python" "$PROJECT/scripts/persian_acoustic/run.py" align "$RUN" --model-dir "$ALIGN_MODEL"
SH
```

اصل متن و span هر واژه حفظ می‌شود. ZWNJ داخل واژه حذف می‌شود، نه اینکه مرز واژهٔ تازه
بسازد. ی/ک عربی یکسان و نشانه‌ها/اعراب حذف می‌شوند. عدد یا حرف خارج vocabulary قرنطینه
می‌شود؛ UNK یا زمان‌بندی یکنواخت مجاز نیست. همهٔ نویسه‌های هدف باید روی مسیر CTC Viterbi
پوشش داشته باشند. confidence خودکار کالیبره نیست؛ در بازبینی واقعی چند واژه را با شنیدن
و waveform تطبیق دهید. `alignment/*/aligned.json` زمان واژه و نگاشت اصلی را نگه می‌دارد.
اختلاف header MP3 و samples رمزگشایی‌شده جدا ثبت می‌شود؛ gate تاریخی مرحلهٔ ۲ بسته نمی‌شود.

## ۵. فقط یک نمونهٔ کوتاه دوگوینده‌ای

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 05-smoke \
  python "$PROJECT/scripts/persian_acoustic/run.py" smoke "$RUN"
```

خروجی `smoke/input.wav` و `speaker_{1,2}.wav` همراه متن، alignment، activity، source ID،
seed و `cuts.jsonl.gz` است. mono/16kHz/FLOAT و -23 LUFS با همان Lhotse LibriCSS اعمال
می‌شود. یک gain مشترک برای mix و مرجع‌ها حفظ می‌شود. فایل‌های PCM موقت همین فراخوانی
پس از اعتبارسنجی آزاد می‌شوند و hash/اندازهٔ آن‌ها می‌ماند؛ فایل runهای قبلی یا cache
حذف نمی‌شود. target=20% ادعای overlap دقیق نیست.

## ۶. همان مسیر اصلی SURT، بدون تغییر وزن

checkout اختصاصی Icefall، تنها patch sampler قبلی و دانلود مدل رسمی از ابزار موجود
LibriCSS بازاستفاده می‌کنند. این فرمان‌ها روی مسیر مستقل همین فاز می‌نویسند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 06-original-surt bash <<'SH'
set -euo pipefail
SEED="$ACOUSTIC/icefall-seed"
if [ ! -d "$SEED/.git" ]; then
  test ! -e "$SEED"
  git clone --filter=blob:none --no-checkout https://github.com/k2-fsa/icefall.git "$SEED"
  git -C "$SEED" fetch --no-tags origin f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1
fi
python "$PROJECT/scripts/surt_libricss_eval/source_checkout.py" "$SEED" "$ICEFALL" "$RUN"
python "$PROJECT/scripts/surt_libricss_eval/source.py" "$ICEFALL" "$RUN"
mkdir -p "$ACOUSTIC/cache"
python "$PROJECT/scripts/surt_libricss_eval/download_model.py" "$RUN"
python "$PROJECT/scripts/persian_acoustic/run.py" infer "$RUN" --icefall "$ICEFALL" --assets "$ASSETS"
SH
```

مدل با `load()` و `decode()` موجود اجرا می‌شود؛ B=1، FP32، beam=4، chunk=32، left chunks=4.
هش checkpoint و هر سه asset انگلیسی قبل/بعد کنترل و کل state مدل مقایسه می‌شود.
گزارش Encoder، ReLU feature masks، logits خطی CTC، LogSoftmax CTC و logits واقعی Joint
در beam search جداست. entropy برای توزیع‌های posterior محاسبه می‌شود؛ برای ماسک ReLU
احتمالی نیست و null است. مقایسهٔ SI-SDR با reference صوتی انجام نمی‌شود.
آمار پنجره‌های متوالی خروجی با streaming state parity یا تأخیر زنده برابر نیست.

## ۷. تحویل پنج مورد؛ توقف برای تأیید کاربر

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 07-review bash <<'SH'
set -euo pipefail
python "$PROJECT/scripts/persian_acoustic/run.py" review "$RUN"
python "$PROJECT/scripts/persian_acoustic/run.py" report "$RUN"
python "$PROJECT/scripts/persian_acoustic/run.py" bundle "$RUN"
SH
```

فقط وقتی هر پنج gate موفق و hash فایل‌هایشان سالم است، `five-gates.json` ساخته می‌شود.
در غیر این صورت `gate-status-*.json` و علت شکست باقی می‌ماند. بستهٔ `review-PRIVATE-*.zip`
شامل صوت smoke و گزارش کوچک است؛ وزن، صوت اصلی CV27 و خروجی کامل چهار ساعت را ندارد.
این بسته restart نیست. کاربر باید آن را همراه نمونهٔ شنیداری و alignment بازبینی کند.
تا تأیید صریح، **سلول بعد اجرا نشود**.

پس از تأیید، receipt خصوصی `approval.json` را در run با این ساختار ثبت کنید. هش باید
SHA256 واقعی همان `five-gates.json` باشد؛ ابزار این receipt را خودکار ایجاد نمی‌کند.

```json
{
  "decision": "approve-four-hour-generation",
  "run": "/kaggle/working/persian-acoustic-phase1/runs/ACTUAL_RUN_ID",
  "five_gates_sha256": "ACTUAL_SHA256_OF_FIVE_GATES_JSON",
  "reviewer": "user",
  "reviewed_at": "ACTUAL_REVIEW_TIME_WITH_TIMEZONE"
}
```

## ۸. فقط پس از تأیید: کالیبراسیون و تولید نزدیک چهار ساعت

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 08-production bash <<'SH'
set -euo pipefail
python "$PROJECT/scripts/persian_acoustic/run.py" calibrate "$RUN" --approval "$RUN/approval.json"
python "$PROJECT/scripts/persian_acoustic/run.py" full "$RUN" --approval "$RUN/approval.json"
python "$PROJECT/scripts/persian_acoustic/run.py" evaluate-full "$RUN" --icefall "$ICEFALL" --assets "$ASSETS"
python "$PROJECT/scripts/persian_acoustic/run.py" report "$RUN"
SH
```

کالیبراسیون با چند نمونهٔ کوتاه، boostهای مختلف و seed مشترک انجام می‌شود؛ اگر فاصلهٔ
هر target از میانگین اندازه‌گیری‌شده بیش از ۸ واحد درصد باشد، تولید متوقف است. برای
تغییر grid/config، attempt نسخه‌بندی‌شدهٔ تازه لازم است؛ نتایج قبلی ویرایش نشوند.
overlap اصلی از union بازه‌های واژه برای هر گوینده محاسبه می‌شود:
`D2 / T` زمان فعالیت همزمان روی timeline، `D2 / A` نسبت به مجموع speaker-seconds،
و `2*D2 / A` سهم speaker-seconds هم‌پوشان است. overlap بازهٔ کامل utterance جداست.

برچسب‌های ۱۰/۲۰/۳۰/۴۰٪ در ترتیب تصادفی با seed ثابت متوازن می‌شوند. برای هر target حدود
۳۶۰۰ثانیهٔ واقعی تولید می‌شود و آخرین utterance کامل ممکن است اندکی اضافه شود؛ چهار ساعت
داده به معنای چهار ساعت **گفتار منبع یکتا** نیست. reuse هر source ثبت می‌شود؛ این نسخهٔ
smoke با ۸ تا ۳۲ کلیپ، آزمایش تنوع مقیاس آموزش نیست. بزرگ‌کردن pool تنظیم مستقل و بررسی
امکان دریافت محدود می‌خواهد، نه دانلود خودکار corpus.

فضای لازم پیش از تولید با سه stream نهایی FLOAT، PCM16 موقت یک جلسه، overshoot و حاشیه
برآورد می‌شود. سقف run برابر ۸GiB و فضای آزاد ذخیره ۱GiB است؛ مدل/محیط و cache خارجی
هم از فضای آزاد واقعی کسر می‌شوند. برای restart یک جلسهٔ تازه، مسیر کامل run، کش CV27
و ledger، cache مدل‌ها و checkoutهای source را در مسیرهای canonical قبلی restore کنید؛
محیط را از pinها بازسازی کنید. صرف review.zip برای ادامه کافی نیست. full و evaluate-full
واحدهای تکمیل‌شده را بازاستفاده می‌کنند؛ attempt ناقص حفظ و با نام تازه دنبال می‌شود.
خروجی کامل در run می‌ماند؛ archive دوبارهٔ چندگیگابایتی خودکار ساخته نمی‌شود.

## بررسی‌های قراردادی اختیاری

تست‌ها نوشته شده‌اند و در این پیاده‌سازی اجرا نشده‌اند. مطابق `master_prompt.md` اجرای
تست نیازمند دستور صریح کاربر است. پس از چنین دستوری فقط در Kaggle:

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" contract-tests \
  python -m pytest -q "$PROJECT/tests/test_persian_acoustic.py"
```

این تست‌ها قرارداد متن/زمان/approval را می‌سنجند؛ موفقیتشان جایگزین دریافت واقعی،
forced alignment واقعی، FastMSS واقعی یا inference واقعی نیست.
