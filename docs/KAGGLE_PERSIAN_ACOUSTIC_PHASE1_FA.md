# فاز مستقل بررسی آکوستیکی فارسی — پنج gate پیش از تولید

> این راهنما دستور بازتولید آزمایش آکوستیکی تاریخی ۲۰۲۶-۱۲-۰۴ است. اجرای نهایی آن در [گزارش شواهد](experiments/persian_acoustic_phase1_final_review_2026-12-04.md) بررسی شده است. ابزار FastMSS در فاز تهیهٔ میکس‌های فارسی استفاده می‌شود و gateهای امکان‌سنجی تاریخی جزو برنامهٔ فعال نیستند. [فازهای فعلی](../phases.md)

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
set -Eeuo pipefail
PROJECT_COMMIT=""  # SHA کامل ۴۰حرفی همان commit push‌شده
ACOUSTIC=/kaggle/working/persian-acoustic-phase1
PROJECT="$ACOUSTIC/project"
REMOTE=https://github.com/manzourali/English-Streaming-ASR.git
mkdir -p "$ACOUSTIC"
BOOT_LOG="$ACOUSTIC/bootstrap-$(date -u +%s)-$$.log"
printf 'Bootstrap log: %s\n' "$BOOT_LOG"
set +e
(
set -Eeuo pipefail
STEP=validate-commit
MATERIALIZE_EMPTY_CLONE=false
trap 'RC=$?; printf "ERROR: step=%s line=%s exit=%s; log=%s\n" "$STEP" "$LINENO" "$RC" "$BOOT_LOG" >&2; exit "$RC"' ERR
step() { STEP="$1"; printf '\nSTEP: %s\n' "$STEP"; }
step validate-commit
if [[ ! "$PROJECT_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  printf 'ERROR: Set PROJECT_COMMIT to the full 40-character lowercase pushed commit SHA.\n' >&2
  exit 1
fi
step clone-or-reuse
if [ ! -d "$PROJECT/.git" ]; then
  if [ -e "$PROJECT" ]; then
    printf 'ERROR: Project path exists without a Git repository; preserved: %s\n' "$PROJECT" >&2
    exit 1
  fi
  git clone --filter=blob:none --no-checkout "$REMOTE" "$PROJECT"
fi
step verify-remote
test "$(git -C "$PROJECT" remote get-url origin)" = "$REMOTE"
step inspect-working-tree
DIRTY="$(git -C "$PROJECT" status --porcelain --untracked-files=all)"
if [ -n "$DIRTY" ]; then
  # --no-checkout leaves an empty index and no materialized worktree. Accept
  # ONLY that exact shape; a real edit/deletion/untracked file still blocks.
  if python3 - "$PROJECT" <<'PY'
import pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
entries = list(root.iterdir())
index = subprocess.check_output(['git', '-C', str(root), 'ls-files', '--stage', '-z'])
unmaterialized = not index and len(entries) == 1 and entries[0].name == '.git' and entries[0].is_dir()
raise SystemExit(0 if unmaterialized else 1)
PY
  then
    MATERIALIZE_EMPTY_CLONE=true
    printf 'Detected unmaterialized --no-checkout clone; continuing to first checkout.\n'
  else
    printf 'ERROR: Existing edits/files detected; checkout refused and all files preserved.\n' >&2
    git -C "$PROJECT" status --short
    exit 1
  fi
fi
step fetch-requested-commit
git -C "$PROJECT" fetch --no-tags origin "$PROJECT_COMMIT"
if [ "$MATERIALIZE_EMPTY_CLONE" = true ]; then
  step materialize-empty-clone
  # Proven empty index and directory: create the requested tracked files.
  # This is never applied to a populated or modified working tree.
  git -C "$PROJECT" restore --source="$PROJECT_COMMIT" --staged --worktree -- .
fi
step checkout-requested-commit
git -C "$PROJECT" checkout --no-overwrite-ignore --detach "$PROJECT_COMMIT"
ACTUAL_COMMIT="$(git -C "$PROJECT" rev-parse HEAD)"
printf 'Expected commit: %s\nActual commit:   %s\n' "$PROJECT_COMMIT" "$ACTUAL_COMMIT"
test "$ACTUAL_COMMIT" = "$PROJECT_COMMIT"
test -z "$(git -C "$PROJECT" status --porcelain --untracked-files=all)"
step initialize-experiment
RUN="$ACOUSTIC/runs/fa-acoustic-$(date -u +%Y%m%dT%H%M%S)-$(python3 -c 'import secrets; print(secrets.token_hex(3))')"
python3 "$PROJECT/scripts/persian_acoustic/run.py" init "$RUN"
printf '%s\n' "$RUN" > "$ACOUSTIC/active-run.txt"
printf 'BOOTSTRAP COMPLETED: %s\n' "$RUN"
) > "$BOOT_LOG" 2>&1
STATUS=$?
set -e
if [ "$STATUS" -eq 0 ]; then
  tail -n 12 "$BOOT_LOG"
else
  printf 'Bootstrap FAILED (exit %s). Full log: %s\n' "$STATUS" "$BOOT_LOG" >&2
  tail -n 40 "$BOOT_LOG"
fi
exit "$STATUS"
```


اصلاح bootstrap پس از خطای ۲۰۲۶-۱۲-۰۴: clone با `--no-checkout` پیش از نخستین checkout
می‌تواند همهٔ فایل‌ها را با `D` نشان دهد. سلول فقط وقتی index کاملاً خالی و تنها ورودی
پوشهٔ project خود `.git` باشد، آن را clone هنوز checkout‌نشده تشخیص می‌دهد و ادامه می‌دهد.
وجود هر فایل دیگر یا index غیرخالی همراه تغییر، موجب توقف با حفظ فایل‌ها می‌شود.
نیازی به حذف project، reset یا پاک‌کردن cache نیست. مرحله، خط و exit code در log ثبت می‌شود.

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

### رفع خطای دیده‌نشدن بسته‌های پایه در alignment-env

گزینهٔ `--system-site-packages` بسته‌های نصب پایهٔ Python را در دسترس می‌گذارد، نه
بسته‌های venv دیگری که دستور از داخل آن اجرا شده است. در این پروژه Torch و numpy
داخل venv مستقل SURT هستند. setup اکنون مسیر دقیق site-packages همان محیط را با فایل
`surt_base_site_packages.pth` به alignment-env اضافه می‌کند؛ بسته‌های اختصاصی alignment
اولویت خود را حفظ می‌کنند. pip check و audit نسخه‌های پایه همچنان الزامی‌اند.

اگر 02-overlay پیش از audit با پیام missing dependencies شکست خورده، در همان session
می‌توانید سلول ترمیم زیر را اجرا کنید. کد پروژه، implementation-lock، run و cache تغییر
نمی‌کنند؛ فقط لینک محیط ساخته می‌شود و همان setup قبلی دوباره اجرا می‌شود. نصب دوبارهٔ
Torch لازم نیست. برای استفاده از اصلاح نسخه‌بندی‌شده، commit جدید را push کنید و با
SHA جدید attempt تازه بسازید؛ محیط‌ها و دانلودهای موجود بازاستفاده می‌شوند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
python - "$ALIGN_ENV" <<'PY'
import json, pathlib, subprocess, sys, sysconfig
base_site = pathlib.Path(sysconfig.get_path('purelib')).resolve()
if sys.prefix == sys.base_prefix:
    raise RuntimeError('Activate the pinned SURT venv before linking alignment dependencies')
child_python = pathlib.Path(sys.argv[1]) / 'bin/python'
child = json.loads(subprocess.check_output([str(child_python), '-I', '-c',
    'import json,sys,sysconfig; print(json.dumps(dict(prefix=sys.prefix,site=sysconfig.get_path("purelib"),version=list(sys.version_info[:3]))))'], text=True))
if child['version'] != [3, 12, 10] or pathlib.Path(child['prefix']).resolve() == pathlib.Path(sys.prefix).resolve():
    raise RuntimeError('Expected a separate Python 3.12.10 alignment venv')
link = pathlib.Path(child['site']) / 'surt_base_site_packages.pth'
content = str(base_site) + '\n'
if link.exists() and link.read_text() != content:
    raise RuntimeError('Existing SURT site-packages link differs; preserve and inspect it')
if not link.exists():
    with link.open('x') as stream:
        stream.write(content)
print(f'Alignment dependency link verified: {link} -> {base_site}')
PY
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 02-overlay bash "$PROJECT/scripts/persian_acoustic/setup.sh"
```

این اصلاح از نظر نحوی بررسی شده است؛ موفقیت واقعی pip check/audit باید در Kaggle دیده شود.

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
    from pathlib import Path
    import json
    root = Path('/kaggle/working/persian-acoustic-phase1')
    run = Path((root / 'active-run.txt').read_text().strip())
    paths = sorted(run.glob('acquisition-failure-*.json'))[-1:]
    paths += [run / 'acquisition/blocked-status.json']
    for path in paths:
        if not path.is_file():
            continue
        value = json.loads(path.read_text())
        fields = ('error_type', 'reason', 'step', 'prefix_stop',
                  'authenticated_access_confirmed', 'metadata_source_complete',
                  'metadata_member_seen', 'complete_available_clips', 'network_bytes',
                  'cached_bytes', 'charged_bytes_before', 'charged_bytes_after',
                  'chosen_clips', 'chosen_speakers', 'required_clips', 'required_speakers',
                  'transport_uncertain', 'limiting_budget',
              'invocation_reservation_limit_bytes', 'cumulative_reservation_limit_bytes',
              'effective_reservation_limit_bytes')
        summary = {k: value[k] for k in fields if k in value}
        api = value.get('api', {})
        summary['api'] = {k: api[k] for k in ('http_status', 'response_kind', 'web_challenge') if k in api}
        print(path.name)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise RuntimeError('Bounded CV27 stage failed; see safe diagnostic summary above; preserve cache and ledger')
```

کش پیش‌فرض همان `/kaggle/working/surt-pilot-2/acquisition-cache` و ledger آن است. در session
تازه، کش و ledger قبلی را با هم در مسیر اصلی restore کنید؛ تغییر cache_root یا حذف ledger
راه عبور از سقف نیست. دریافت تازه فقط از ظرفیت باقی‌ماندهٔ همان سقف تجمعی قدیمی
۲۵۶MiB استفاده می‌کند؛ رزروهای قبلی و ناموفق نیز از این ظرفیت کسر می‌شوند. محدودیت
اضافی ۱۶MiB هر فرمان پس از مشاهدهٔ شکست با metadata کامل و prefix فاقد صوت کافی
برداشته شد؛ سقف تجمعی تغییر نکرده است. بلوک‌های سالم موجود دوباره دریافت نمی‌شوند.
هنگام اسکن، تطبیق دوره‌ایِ metadata فقط از کش انجام می‌شود و با رسیدن به ۳۲ کلیپ
واجد شرایط از حداقل دو گوینده، دریافت زودتر متوقف می‌شود. در انتهای سقف، حداقل ۸
کلیپ از دو گوینده همچنان الزامی است. آرشیو gzip ترتیبی است؛ ممکن است همین سقف
برای حداقل ۸ کلیپ از دو گوینده کافی نباشد. در آن صورت توقف صحیح است، نه افزایش خودکار
سقف یا دریافت کامل ۱۰+GB. بخش صوت فقط اعضای کامل و checksumشده را انتخاب می‌کند.
HTTP=200 صدور لینک به‌تنهایی این gate را پاس نمی‌کند؛ صوت کامل و metadata لازم‌اند.
پاسخ 429 حداکثر دو retry با backoff محدود دارد؛ Retry-After بزرگ‌تر از بودجه موجب توقف است.

برای بازیابی شکست نسخهٔ ۱۶MiB: تغییرات را commit/push کنید؛ SHA جدید را در سلول ۱
بگذارید و run تازه بسازید، سپس هر دو بخش سلول ۲ و سلول ۳ را اجرا کنید. run قبلی، کش
و ledger را نگه دارید. محیط پایه، FastMSS و alignment-env موجود بازاستفاده می‌شوند.
فقط پس از موفقیت سلول ۳ به سلول ۴ بروید؛ نیازی به اجرای مراحل قبلی پژوهش نیست.


### تشخیص توقف دریافت بدون درخواست شبکهٔ دوباره

`AcquisitionStop` نام توقف است؛ علت به‌تنهایی از این نام مشخص نمی‌شود. نسخهٔ اصلاح‌شده
علت پاک‌سازی‌شده و مرحلهٔ توقف را در خروجی خطا و گزارش ثبت می‌کند. API ناموفق، تغییر
هویت آرشیو، پایان سقف prefix و کمبود کلیپ/گوینده از هم تفکیک می‌شوند. سقف‌ها و ledger
تغییر نکرده‌اند. برای run شکست‌خوردهٔ قدیمی فقط سلول Python زیر را اجرا کنید؛ هیچ
درخواست API، دریافت داده یا اجرای دوباره انجام نمی‌دهد:

```python
from pathlib import Path
import json
root = Path('/kaggle/working/persian-acoustic-phase1')
run = Path((root / 'active-run.txt').read_text().strip())
paths = sorted(run.glob('acquisition-failure-*.json'))[-1:]
paths += [run / 'acquisition/blocked-status.json']
for path in paths:
    if not path.is_file():
        continue
    value = json.loads(path.read_text())
    fields = ('error_type', 'reason', 'step', 'prefix_stop',
              'authenticated_access_confirmed', 'metadata_source_complete',
              'metadata_member_seen', 'complete_available_clips', 'network_bytes',
              'cached_bytes', 'charged_bytes_before', 'charged_bytes_after',
              'chosen_clips', 'chosen_speakers', 'required_clips', 'required_speakers',
              'transport_uncertain', 'limiting_budget',
              'invocation_reservation_limit_bytes', 'cumulative_reservation_limit_bytes',
              'effective_reservation_limit_bytes')
    summary = {k: value[k] for k in fields if k in value}
    api = value.get('api', {})
    summary['api'] = {k: api[k] for k in ('http_status', 'response_kind', 'web_challenge') if k in api}
    print(path.name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
```

خروجی همین خلاصه را برای تشخیص علت اصلی بفرستید. صرف خطای پوشاننده برای نسبت‌دادن
مشکل به token یا سقف کافی نیست. markerهای شکست و cache را حذف نکنید. اگر کد اصلاح شد،
با SHA جدید run تازه بسازید؛ محیط و cache موجود را نگه دارید. قبل از تشخیص علت اصلی،
صرفاً برای گرفتن پیام بهتر سلول دریافت را دوباره اجرا نکنید.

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

برای شبیه‌سازی، از نخستین تا آخرین واژه با ۵۰ میلی‌ثانیه حاشیه در دو طرف یک نمای
Lhotse ساخته می‌شود. فایل WAV و هم‌ترازی اصلی تغییر نمی‌کنند؛ سکوت‌های بین واژه‌ها
حفظ می‌شوند. زمان واژه‌ها در نمای کوتاه‌شده به همان اندازه جابه‌جا و مبدأ منبع در
`meeting.json` ثبت می‌شود. این نما در smoke، کالیبراسیون و تولید یکسان است.

## ۵. انتخاب یک نمونهٔ کوتاه دوگوینده‌ای

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 05-smoke \
  python "$PROJECT/scripts/persian_acoustic/run.py" smoke "$RUN"
```

حداکثر چهار تلاش ۲۰ثانیه‌ای با seed مشخص و boostهای ۱٫۵ و ۵ اجرا می‌شود؛ با اولین
نمونهٔ دارای هم‌پوشانی واژه‌ای مثبت متوقف می‌شود. target=20% تضمین هم‌پوشانی نیست.
این جست‌وجوی محدود برای سازگاری ورودی است؛ کالیبراسیون یا نمونه‌گیری بی‌طرفانه نیست.
تمام تلاش‌ها در `smoke/attempt-*/` و خلاصهٔ آن‌ها در `smoke/search.json` حفظ می‌شوند.
اگر هر چهار تلاش هم‌پوشانی صفر داشته باشند، gate رد می‌شود و SURT اجرا نمی‌شود.
مسیر نمونهٔ منتخب در فیلد `meeting` فایل `simulation-completed.json` ثبت می‌شود؛
سلول ۶ و بستهٔ بازبینی همان نمونه را استفاده می‌کنند.

خروجی `smoke/attempt-NN/input.wav` و `speaker_{1,2}.wav` همراه متن، alignment، activity، source ID،
seed و `cuts.jsonl.gz` است. mono/16kHz/FLOAT و -23 LUFS با همان Lhotse LibriCSS اعمال
می‌شود. یک gain مشترک برای mix و مرجع‌ها حفظ می‌شود. فایل‌های PCM موقت همین فراخوانی
پس از اعتبارسنجی آزاد می‌شوند و hash/اندازهٔ آن‌ها می‌ماند؛ فایل runهای قبلی یا cache
حذف نمی‌شود. target=20% ادعای overlap دقیق نیست.

کلیپ‌های MP3 انتخاب‌شده در `acquisition/clips/` هستند؛ فهرست و مسیر دقیق آن‌ها در
`acquisition/sources.json` است. WAVهای پذیرفته‌شده در `alignment/<source_id>/source.wav`
و فهرست پذیرش در `alignment/accepted.json` است؛ صرف وجود WAV به معنی پذیرش نیست،
چون کلیپ ردشده ممکن است پیش از شکست هم‌ترازی به WAV تبدیل شده باشد.

برای رفع شکست قدیمی `Smoke sample has no measured word-level overlap`، تغییرات را
commit/push کنید و SHA جدید را در سلول ۱ قرار دهید. سلول ۱ یک run تازه می‌سازد؛
سلول‌های ۲، ۳، ۴ و سپس ۵ را اجرا کنید. cache دانلود، مدل و محیط‌ها حفظ و بازاستفاده
می‌شوند؛ مرحلهٔ هم‌ترازی در run جدید دوباره اجرا می‌شود. run قدیمی و markerهای آن را
حذف یا ویرایش نکنید. این تغییر هنوز به اجرای واقعی Kaggle نیاز دارد.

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
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 08-calibration bash <<'SH'
set -euo pipefail
python "$PROJECT/scripts/persian_acoustic/run.py" calibrate "$RUN" --approval "$RUN/approval.json"
python "$PROJECT/scripts/persian_acoustic/run.py" report "$RUN"
SH
```

پس از موفقیت کالیبراسیون و بررسی گزارش آن، تولید و ارزیابی:

```bash
%%bash
set -euo pipefail
source /kaggle/working/persian-acoustic-phase1/project/scripts/persian_acoustic/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 08-production bash <<'SH'
set -euo pipefail
python "$PROJECT/scripts/persian_acoustic/run.py" full "$RUN" --approval "$RUN/approval.json"
python "$PROJECT/scripts/persian_acoustic/run.py" evaluate-full "$RUN" --icefall "$ICEFALL" --assets "$ASSETS"
python "$PROJECT/scripts/persian_acoustic/run.py" report "$RUN"
SH
```

کالیبراسیون ۱۲ پروفایل از احتمال هم‌پوشانی (`boost`) و عمق آن (`beta_ir/beta_bc`)
را با دو seed مشترک و نمونه‌های ۶۰ثانیه‌ای، هم‌اندازهٔ تولید، بررسی می‌کند. نسبت هر
پروفایل از مجموع ثانیه‌های هم‌پوشانی تقسیم بر مجموع طول نمونه‌ها محاسبه می‌شود.
اگر چهار هدف پوشش داده شوند، هر پروفایل منتخب یک بار با seed مستقل اعتبارسنجی می‌شود.
حداکثر ۲۴ نمونهٔ کالیبراسیون و ۴ نمونهٔ اعتبارسنجی ساخته می‌شود؛ این مدت صوت مصنوعی
است، نه زمان اجرای تضمین‌شده. خطای مجاز هم در کالیبراسیون و هم اعتبارسنجی همان ۸ واحد
درصد است؛ اگر هر هدف شکست بخورد، تولید متوقف می‌شود. نسبت نهایی تولید هم بررسی
می‌شود و در صورت شکست، gate تولید موفق اعلام نمی‌شود. گزارش در `calibration/report.json`
و لاگ پیشرفت هر پروفایل است. برای تغییر grid/config، run تازه لازم است.

رفع شکست نسخهٔ نخست با نسبت‌های ۰ تا ۰٫۸۵٪: دامنهٔ boost به‌تنهایی کافی نبود؛ در
نمونهٔ منتخب، هم‌پوشانی بازهٔ کلیپ ۲۴٫۵۶٪ ولی هم‌پوشانی واژه فقط ۱٫۳۵٪ بود. نسخهٔ
اصلاح‌شده از نمای محدودهٔ گفتار، کنترل عمق هم‌پوشانی و اعتبارسنجی مستقل استفاده
می‌کند. این تغییر هنوز تضمین موفقیت تجربی نیست و معیار قبولی کاهش نیافته است.
در همان نشست Kaggle، commit جدید را در سلول ۱ وارد و سلول‌های ۱ تا ۷ را اجرا کنید؛
run قبلی و approval آن را حفظ کنید. cache و مدل‌ها بازاستفاده می‌شوند و هم‌ترازی
در run جدید دوباره اجرا می‌شود. approval قدیمی به run و هش قدیمی وابسته است؛ آن را
کپی نکنید. تأیید run جدید باید به `five-gates.json` همان run اشاره کند. سپس سلول ۸
را ابتدا فقط تا فرمان `calibrate` اجرا و گزارش را بررسی کنید؛ `full` و `evaluate-full`
را فقط پس از موفقیت کالیبراسیون اجرا کنید.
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
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" contract-tests bash <<'SH'
set -euo pipefail
mkdir -p "$ACOUSTIC/test-tools"
TEST_TOOLS=$(mktemp -d "$ACOUSTIC/test-tools/pytest-9.0.3-XXXXXX")
python -m pip install --disable-pip-version-check --no-deps --only-binary=:all: \
  --target "$TEST_TOOLS" \
  pytest==9.0.3 pluggy==1.6.0 iniconfig==2.1.0 packaging==24.2 pygments==2.19.2
export PYTHONPATH="$TEST_TOOLS:$PYTHONPATH"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
TEST_RESULT="$RUN/contract-tests-$(date -u +%Y%m%dT%H%M%S)-$$.xml"
python -m pytest -q -p no:cacheprovider --color=no \
  --junitxml="$TEST_RESULT" "$PROJECT/tests/test_persian_acoustic.py"
SH
```


`pytest` در محیط تولید SURT نصب نمی‌شود. سلول بالا ابزارهای تست با نسخهٔ ثابت را
در پوشه‌ای تازه خارج از پروژه نصب و فقط در subprocess تست به PYTHONPATH اضافه
می‌کند؛ نصب `--no-deps --target` است و بسته‌های محیط پایه تغییر نمی‌کنند. pluginهای
خودکار غیرفعال و cache پروژه خاموش است. نتیجهٔ JUnit در فایل XML یکتای run می‌ماند؛
آن را همراه خلاصهٔ pytest ارسال کنید، چون bundle فعلی فایل XML را شامل نمی‌شود.
رفع خطای `No module named pytest` در run تکمیل‌شده فقط به جایگزینی همین سلول
در Kaggle نیاز دارد؛ پروژه/SHA/markerها را تغییر ندهید و bootstrap یا تولید را
دوباره اجرا نکنید. نصب و تست این اصلاح محلی اجرا نشده و نیازمند Kaggle است.

این تست‌ها قرارداد متن/زمان/approval را می‌سنجند؛ موفقیتشان جایگزین دریافت واقعی،
forced alignment واقعی، FastMSS واقعی یا inference واقعی نیست.

## بازیابی شکست پوشش هدف ۴۰٪ بدون تکرار مراحل موفق

در run `fa-acoustic-20261204T161903-f621b3`، بیشترین کالیبراسیون ۲۹٫۳۶٪ بود؛
فاصلهٔ هدف ۴۰٪ برابر ۱۰٫۶۴ واحد درصد است و از حد ۸ بیشتر است. اعتبارسنجی
مستقل در این حالت اجرا نشده و تولید چهار ساعت شروع نشده است. سه پروفایل
اضافی دامنهٔ بررسی را تا boost=100 و عمق بیشتر، از جمله فقط انتقال‌های
هم‌پوشان، گسترش می‌دهند. این تنظیم‌ها طبیعی‌بودن مکالمه یا موفقیت تجربی را
تضمین نمی‌کنند؛ منبع اصلی و معیار اندازه‌گیری واژه‌ای تغییر نمی‌کند.

پس از commit/push اصلاح و واردکردن SHA جدید، فقط سلول ۱ را اجرا کنید. سپس
سلول اختیاری بازیابی بلافاصله پس از آن را با `REUSE_FAILED_CALIBRATION=true`
اجرا کنید. ابزار `inherit-calibration` تنها افزودن پروفایل‌ها را مجاز می‌داند؛
تغییر source views، preprocessing، seed، معیار قبولی یا runtime باعث رد می‌شود.
پنج gate والد و approval متناظر، سورس config در commit والد، هش فایل‌ها و
رسید هر نمونهٔ کالیبراسیون بررسی می‌شوند. audit نسخهٔ جدید دوباره اجرا می‌شود؛
دریافت، هم‌ترازی، smoke و inference قبلی با برچسب ارث‌بری بازاستفاده می‌شوند.

سلول‌های ۲ تا ۵ را اجرا نکنید. سلول ۶ را برای ساخت سورس Icefall در مسیر run
جدید و بررسی cache مدل اجرا کنید؛ رسید موجود باعث می‌شود decode تکرار نشود.
سلول ۷ و سپس ثبت تأیید را برای هش پنج gate جدید اجرا کنید؛ approval والد
به‌عنوان مدرک نگه داشته می‌شود و به‌جای approval run جدید استفاده نمی‌شود.
فقط کالیبراسیون را اجرا کنید. ۹ پروفایل قبلی از رسیدهای تأییدشده خوانده و
نسبت‌هایشان دوباره جمع‌بندی می‌شوند؛ تنها ۶ نمونهٔ پروفایل‌های اضافه تولید
می‌شود و در صورت پوشش اهداف، چهار نمونهٔ اعتبارسنجی مستقل ساخته می‌شود.

فایل‌های والد دست‌نخورده می‌مانند. برخی مانیفست‌ها هنوز مسیر مطلق منبع والد
را دارند و اصل آن فایل‌ها هنگام مصرف با hash بررسی می‌شود؛ والد را جابه‌جا
یا حذف نکنید. این مسیر بازیابی به یک نشست موجود و سالم نیاز دارد و restart
از بستهٔ کوچک ZIP نیست. بازیابی و پروفایل‌های اضافه هنوز نیازمند اجرای Kaggle
هستند؛ اجرای عادی بدون بازیابی، هر ۱۲ پروفایل را از ابتدا کالیبره می‌کند.

## اصلاح نابرابری طول نوبت‌ها پس از بررسی متادیتا

بررسی `calibration-metadata-1796405020777240733` نشان داد دو تکرار قوی به‌ترتیب
۳۷٫۳۸٪ و ۲۱٫۴۰٪ هم‌پوشانی واژه دارند؛ ۲۹٪ سقف عمومی نیست. در دومی زمان واژه‌های
دو گوینده ۴۹ و ۲۲٫۰۶ ثانیه است. [گزارش تشخیص](experiments/persian_acoustic_calibration_diagnosis_2026-12-04.md)
جزئیات و محدودیت‌ها را ثبت می‌کند.

نسخهٔ فعلی برای تولید از قطعات روی مرز واژه با طول هدف ۱٫۵ ثانیه استفاده می‌کند.
هر واژهٔ منبع دقیقاً در یک قطعهٔ pool می‌ماند؛ متن مرجع و زمان واژه‌های همان قطعه
ذخیره می‌شوند. کلمهٔ طولانی برای رعایت سقف قطع نمی‌شود. فایل منبع و هم‌ترازی اصلی
تغییر نمی‌کند. این تقسیم توزیع طول نوبت‌ها را تغییر می‌دهد؛ ادعای مکالمهٔ طبیعی نیست.

برای ادامه در نشست موجود، پس از commit/push و سلول ۱ با SHA جدید، سلول بازیابی
فعلی را فعال کنید. این بار از `inherit-prepared` و والد
`fa-acoustic-20261204T171732-b59eb1` استفاده می‌کند. فقط دریافت و هم‌ترازی با
بررسی هش‌ها و ثبات تابع‌های آماده‌سازی بازاستفاده می‌شوند. سلول‌های ۲ تا ۴ را
رد کنید و سلول‌های ۵، ۶ و ۷ را اجرا کنید. نمونهٔ جدید و متن/صوت مرجعش را بررسی
کنید، سپس تأیید run جدید و فقط کالیبراسیون را اجرا کنید. چون ورودی عوض شده،
هر ۱۲ پروفایل دوباره تولید می‌شوند؛ نتایج قبلی به قطعات جدید منتقل نمی‌شوند.
تولید چهار ساعت تا پوشش اهداف و اعتبارسنجی مستقل متوقف می‌ماند.

برای دیدن دو جریان متن مدل، `branches[*].text` را در
`inference/meeting-0000.json` بخوانید. هر شاخه می‌تواند نوبت‌های گویندگان
مختلف را در طول جلسه بگیرد. FastMSS فایل‌های `speaker_N.wav` را به‌عنوان
منبع مرجع میکس تولید می‌کند. پس از تولید، گزارش inference هر میکس در
`full-inference/meeting-*.json` ذخیره می‌شود. معیار این فاز امکان‌سنجی ورودی
و سلامت عددی مسیر رونویسی است.

## بازیابی تولید پس از عبور قله از دامنهٔ مجاز

در run `fa-acoustic-20261204T174956-722294`، کالیبراسیون و اعتبارسنجی موفق شدند
و ۴۲ میکس کامل ساخته شد. در `meeting-0042` قلهٔ میکس خام ۰٫۵۶۹۸۸۵۲۵۴ بود،
اما پس از هدف‌گذاری ‎−۲۳ LUFS به ۱٫۰۳۴۰۲۶۰۲۷ رسید (یک نمونه با قدرمطلق ≥۱،
بدون مقدار نامتناهی). این با خروجی خام سالم و overflow حاصل از gain سازگار است؛
WAV میانی FLOAT است و عبور از ۱ به‌تنهایی اثبات clipping برگشت‌ناپذیر نیست.

اصلاح، قلهٔ میکس و هر دو مرجع را پس از gain هدف بررسی می‌کند. فقط در صورت
overflow، gain همه به یک نسبت کم می‌شود تا بیشترین قله ۰٫۹۹ شود. برای نمونهٔ
گزارش‌شده، اگر مرجع محدودکننده‌تر نباشد، کاهش حدود ۰٫۳۸ dB کافی است. در این
موارد ‎−۲۳ LUFS هدف است، نه مقدار دقیق تضمین‌شده؛ `normalization.json` gain و
قله‌های هدف و افت dB و تخمین loudness را ثبت می‌کند. معیار عدم clipping حفظ
می‌شود؛ PCM خام اشباع‌شده یا مرجع ساکت پذیرفته نمی‌شود.

برای ادامه در همان نشست:

1. تغییرات را commit/push کنید؛ نوت‌بوک جدید و SHA جدید را در سلول ۱ اجرا کنید.
2. سلول بازیابی بلافاصله بعد از آن را با `RECOVER_PREVIOUS_RUN=true` اجرا کنید.
   این نسخه `inherit-production` و والد بالا را استفاده می‌کند. ابزار plan،
   seed/profile و هش هر میکس کامل را بررسی می‌کند و باید حفظ ۴۲ میکس را گزارش دهد.
3. سلول‌های ۲ تا ۵ و سلول کالیبراسیون را اجرا نکنید. سلول‌های ۶ و ۷ را اجرا
   کنید؛ ۶ فقط سورس جدید را آماده و decode موفق قبلی را بازاستفاده می‌کند.
4. سلول ثبت تأیید run فعلی را فعال و سپس فقط سلول تولید `RUN_FULL_PILOT=true`
   را اجرا کنید. میکس‌های قبلی با پیام `reused` حفظ و تولید از meeting-0042 با
   همان seed و تنظیمات هم‌پوشانی ادامه می‌یابد.

سیاست جدید فقط fallback دامنه است؛ تولید زمان‌بندی، source views، seed،
پروفایل‌های کالیبراسیون و معیار قبولی ثابت می‌مانند. تطبیق AST بخش زمان‌بندی
نسخهٔ قبلی/جدید و توابع آماده‌سازی قبل از ارث‌بری بررسی می‌شود. هیچ approval
قدیمی بازنویسی نمی‌شود؛ run جدید به هش گزارش خودش متصل می‌شود. تلاش ناقص والد
دست‌نخورده باقی می‌ماند. برخی مانیفست‌ها به فایل‌های مطلق والد اشاره دارند؛
والد را حذف/جابه‌جا نکنید. کپی فایل‌ها به فضای آزاد کافی نیاز دارد.

بازیابی و سیاست gain جدید فقط بررسی ایستا شده‌اند و نیازمند اجرای واقعی Kaggle
هستند؛ نتیجهٔ تجربی موفق برای ادامهٔ تولید هنوز گزارش نشده است.
