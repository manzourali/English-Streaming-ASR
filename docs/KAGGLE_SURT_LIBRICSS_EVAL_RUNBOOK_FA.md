# راهنمای مستقل Kaggle: English LibriCSS evaluation

**وضعیت در ۲۰۲۶-۱۲-۰۳: هدف فنی محدود این فاز پذیرفته شد.** اجرای
`en-libricss-20261202T211112-b06011` شامل ۲۸ decode موفق و صفر شکست بود؛ در تمام ۲۴
نمونهٔ هم‌پوشان دو شاخهٔ متنی غیرخالی تولید شد. کاربر صوت/متن را بازبینی و این دامنه
را صریحاً تأیید کرد. ORC-WER کل ۲۱٫۱۹٪ و هم‌پوشان‌ها ۲۳٫۹۷٪ است.
[گزارش پذیرش و حدود شواهد](experiments/surt_libricss_eval_review_2026-12-03.md).
این راهنما برای بازتولید تازه است؛ برای نهایی‌کردن همین هدف نیازی به اجرای مجدد نیست.

این فاز برای ارزیابی انگلیسی checkpoint رسمی **SURT Base آزمون 1A** است؛ ادامهٔ مرحلهٔ ۳
فارسی، آموزش یا بستن gate مرحلهٔ ۲ نیست. اجرا، تست، دریافت و پردازش صوت و بارگذاری وزن
فقط در Kaggle انجام می‌شوند. هیچ مرحلهٔ پذیرفته‌شدهٔ قبلی دوباره اجرا نمی‌شود.

[بازبینی سورس/پروتکل](experiments/surt_libricss_eval_preparation_2026-12-02.md) و
[قرارداد ورودی و مانع دریافت محدود](SURT_LIBRICSS_EVAL_INPUT_CONTRACT_FA.md) را بخوانید.
روش اصلی از قبل فریز است: SDM کانال صفر، loudness=-23 LUFS، Base انگلیسی بدون adaptation،
whole-file B=1/FP32 با chunk=32 و left chunks=4، modified_beam_search با beam=4.
این اجرا packet-by-packet زنده، diarization یا بازتولید عدد مقاله نیست.

## پیش‌نیازهای بازتولید در attempt تازه

کاربر ابتدا تغییرات را commit و push می‌کند. SHA نهایی اکنون قابل پیش‌بینی نیست.
در ابتدای سلول ۱، مقدار `PROJECT_COMMIT` را با **SHA کامل ۴۰حرفی همان commit push‌شده**
جایگزین کنید؛ برای هش کامیت هیچ فایل یا ورودی اضافی لازم نیست. سلول همان SHA را اعتبارسنجی،
fetch و checkout می‌کند و در run ثبت می‌کند. تا پیش از واردکردن هش واقعی، سلول آمادهٔ
اجرا نیست و با پیام روشن متوقف می‌شود.

همچنین این ورودی‌ها باید واقعاً موجود باشند:

- ورودی آپلودشدهٔ LibriCSS در `/kaggle/input/datasets/alimanzour77/libricss-files`.
  سلول **۳ج** پوشهٔ استخراج‌شده یا ZIP موجود را آماده و provenance/checksum را خودکار
  تولید می‌کند. دریافت corpus از اینترنت انجام نمی‌شود.
- سه asset رسمی انگلیسی با hashهای 1A: در session تازه سلول **۳ب** آن‌ها را مستقیم دریافت
  می‌کند؛ cache معتبر قبلی نیز بازاستفاده می‌شود. اجرای هیچ سلول از فاز 1A لازم نیست.
- GPU تکی؛ همان محیط Python 3.12.10 و freeze قبلی. session تازه محیط را از pinها می‌سازد.

سقف شبکهٔ **داده** صفر است؛ دانلود وزن/tokenizer در سلول ۳ب حساب جدا دارد: سقف تجمعی
۲۵۶MiB برای رزرو payload و ۶۰۰ثانیه برای هر اجرا، در `model-download.json`. سقف‌های
source=4GiB، metadata=16MiB، disk فاز=4GiB،
inventory=600s، inference=1800s و حداکثر ۲۸ crop/۱۶۸۰ثانیه در config صریح‌اند. download
code/dependency از این حساب صفر شبکهٔ داده جداست. corpus کامل ۶٬۴۰۷٬۲۹۷٬۶۳۷ بایت ZIP
مشاهده‌شده دارد و فضای استخراج کامل احراز نشده؛ خارج از پیش‌فرض است.

در session تازه می‌توان **یک** آرشیو restart خصوصی این فاز و archive-index اصلی آن را
نیز متصل کرد. سلول ۱ archive را فقط پس از تطبیق hash، پیش از ساخت ledger attempt تازه،
بازیابی می‌کند. input مربوط به restart دیگری متصل نکنید. اگر تنها آرشیو listening دارید،
برای شنیدن کافی است، اما environment/وزن/ledger را بازیابی نمی‌کند.

هر block یک سلول مستقل است و با `%%bash` شروع می‌شود. هیچ state شلی از سلول قبلی لازم
نیست. log کامل خصوصی در `runs/<RUN_ID>/logs/` ذخیره می‌شود؛ خروجی notebook خلاصهٔ واقعی
تعداد/خطا/مسیر است. Run ID خودکار و یکتا ساخته می‌شود. شکست با ID تازه دنبال می‌شود؛
output/cache/ledger قبلی پاک نمی‌شوند. `active-run.txt` فقط اشاره‌گر attempt جاری است.

## سلول ۱ — checkout SHA دقیق، بازیابی اختیاری و attempt مستقل

این سلول فقط code و metadata کوچک می‌گیرد. مسیر project/Icefall قبلی را تغییر نمی‌دهد.
اگر checkout اختصاصی قبلی ویرایش محلی دارد، توقف می‌کند.

```bash
%%bash
set -euo pipefail
PROJECT_COMMIT=""  # فقط هش کامل کامیت push‌شده را اینجا قرار دهید.
export EVAL=/kaggle/working/surt-libricss-eval
export PROJECT="$EVAL/project"
mkdir -p "$EVAL"
BOOT_LOG="$EVAL/bootstrap-$(date -u +%Y%m%dT%H%M%S)-$$.log"
printf 'Preparing exact source; full private log: %s\n' "$BOOT_LOG"
set +e
(
set -euo pipefail
if [[ ! "$PROJECT_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  printf 'Set PROJECT_COMMIT at the top of this cell to the full 40-character lowercase pushed commit SHA.\n' >&2
  exit 1
fi
REMOTE=https://github.com/manzourali/English-Streaming-ASR.git
if [ -d "$PROJECT/.git" ]; then
  test "$(git -C "$PROJECT" remote get-url origin)" = "$REMOTE"
  test -z "$(git -C "$PROJECT" status --porcelain)"
else
  test ! -e "$PROJECT"
  git clone --filter=blob:none --no-checkout "$REMOTE" "$PROJECT"
fi
git -C "$PROJECT" fetch --no-tags origin "$PROJECT_COMMIT"
git -C "$PROJECT" checkout --no-overwrite-ignore --detach "$PROJECT_COMMIT"
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$PROJECT_COMMIT"
test -f "$PROJECT/scripts/surt_libricss_eval/pipeline.py"
# Restore at most one explicitly attached PRIVATE restart/index pair. No deletion.
python3 - <<'PY'
from pathlib import Path
import json,subprocess,sys,os
root=Path('/kaggle/input'); pairs=[]
for index in root.rglob('*archive-index-*.json'):
    obj=json.loads(index.read_text())
    for name,meta in obj['files'].items():
        if '-restart-PRIVATE-' in Path(name).name:
            for archive in root.rglob(Path(name).name):
                pairs.append((archive,meta['sha256']))
if len(pairs)>1:
    raise SystemExit('Multiple private restarts attached; retain only the intended input')
if pairs:
    archive,digest=pairs[0]
    subprocess.run([sys.executable,os.environ['PROJECT']+'/scripts/surt_libricss_eval/pipeline.py',
                    'restore',str(archive),'--sha256',digest],check=True)
else:
    print('No prior restart attached; preserving any existing cache/ledger')
PY
RUN_ID="en-libricss-$(date -u +%Y%m%dT%H%M%S)-$(python3 -c 'import secrets; print(secrets.token_hex(3))')"
export RUN="$EVAL/runs/$RUN_ID"
python3 "$PROJECT/scripts/surt_libricss_eval/pipeline.py" init "$RUN"
printf '%s\n' "$RUN" > "$EVAL/active-run.txt"
printf 'Pinned project SHA: %s; fresh run: %s\n' "$PROJECT_COMMIT" "$RUN"
) > "$BOOT_LOG" 2>&1
STATUS=$?
set -e
tail -n 10 "$BOOT_LOG"
if [ "$STATUS" -eq 0 ]; then
  RUN="$(cat "$EVAL/active-run.txt")"
  cp "$BOOT_LOG" "$RUN/logs/$(basename "$BOOT_LOG")"
fi
exit "$STATUS"
```

## سلول ۲ — محیط همان pinهای پذیرفته‌شده

در session موفق قبلی محیط دوباره نصب نمی‌شود. در session تازه uv=0.8.22 و همان Python و
requirements 1A استفاده می‌شوند. فقط `pyloudnorm==0.1.1` برای loudness رسمی SDM و
`future==1.0.0` موردنیاز آن افزوده شده‌اند؛ SHA wheelها در requirements-extra ثبت است.
numpy/scipy فعلی نیازهای آن را تأمین می‌کنند. نصب extra با `--no-deps --require-hashes`
از ارتقای Torch/CUDA جلوگیری می‌کند؛ `pip check` و audit قبل و بعد لازم‌اند.
در drift، pin را تغییر ندهید؛ log را حفظ و محیط درست را بازیابی کنید.

```bash
%%bash
set -euo pipefail
export EVAL=/kaggle/working/surt-libricss-eval
export PROJECT="$EVAL/project"
export RUN="$(cat "$EVAL/active-run.txt")"
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 02-environment bash <<'SH'
set -euo pipefail
export UV_LINK_MODE=copy
unset UV_SYSTEM_PYTHON
if [ ! -x /kaggle/working/surt-venv-py312/bin/python ]; then
  mkdir -p "$EVAL/uv-bin"
  curl -LsSf https://astral.sh/uv/0.8.22/install.sh | env UV_INSTALL_DIR="$EVAL/uv-bin" UV_NO_MODIFY_PATH=1 sh
  "$EVAL/uv-bin/uv" venv --seed --python 3.12.10 /kaggle/working/surt-venv-py312
  source /kaggle/working/surt-venv-py312/bin/activate
  python -m pip install -r "$PROJECT/configs/surt_base/requirements-kaggle.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -f https://k2-fsa.github.io/k2/cuda.html \
    -f https://csukuangfj.github.io/kaldifeat/cuda.html
fi
source /kaggle/working/surt-venv-py312/bin/activate
python "$PROJECT/scripts/surt_base/dependencies.py" --report "$RUN/logs/dependencies-before-$(date -u +%s)-$$.json"
python -m pip check
if ! python - <<'PY'
import importlib.metadata as m
assert m.version('pyloudnorm')=='0.1.1' and m.version('future')=='1.0.0'
PY
then
  python -m pip install --no-deps --require-hashes --only-binary=:all: \
    --constraint "$PROJECT/configs/surt_base/requirements-kaggle.txt" \
    -r "$PROJECT/configs/surt_libricss_eval/requirements-extra.txt"
fi
python -m pip check
python "$PROJECT/scripts/surt_base/dependencies.py" --report "$RUN/logs/dependencies-after-$(date -u +%s)-$$.json"
python -m pip list --format=json > "$RUN/logs/environment-packages-$(date -u +%s)-$$.json"
printf 'Pinned 1A environment validated; SDM loudness dependencies installed without dependency upgrades.\n'
SH
```

اگر wheelhouse خصوصیِ قبلی دارید، می‌توانید نصب محیط مفقود را با `--no-index
--find-links` از همان wheelhouse دارای SHA256SUMS انجام دهید؛ نسخه‌ها و audit ثابت بمانند.
archive کوچک restart این فاز venv را شامل نمی‌شود؛ restore محیط یعنی بازسازی freeze، نه
فرض وجود محیط Kaggle پیشین.

## سلول ۳ — checkout اختصاصی recipe و تأیید source

این مرحله وزن/داده نمی‌گیرد و وزن cache‌شدهٔ 1A را تغییر نمی‌دهد. checkout قدیمی
`$EVAL/icefall` فقط برای خواندن objectهای Git استفاده می‌شود؛ فایل‌های خراب/تغییریافتهٔ
worktree قدیمی کپی یا reset نمی‌شوند. هر run یک checkout تازه در
`$EVAL/source-trees/<RUN_ID>/icefall` دارد که از commit ثابت ساخته می‌شود. Git در فرمان
checkout، symlink و executable bit را صریحاً بازسازی می‌کند؛ global config تغییر نمی‌کند.
حجم فایل‌های tracked قبل از ساخت بررسی می‌شود؛ در revision پین‌شده حدود ۳۱MiB است.
فقط patch sampler پذیرفته‌شده اعمال می‌شود و pretrained.py دست‌نخورده می‌ماند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 03-source bash <<'SH'
set -euo pipefail
REV=f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1
if [ ! -d "$ICEFALL_SEED/.git" ]; then
  test ! -e "$ICEFALL_SEED"
  git clone --filter=blob:none --no-checkout https://github.com/k2-fsa/icefall.git "$ICEFALL_SEED"
  git -C "$ICEFALL_SEED" fetch --no-tags origin "$REV"
  git -C "$ICEFALL_SEED" -c core.symlinks=true -c core.filemode=true checkout --detach "$REV"
fi
python "$PROJECT/scripts/surt_libricss_eval/source_checkout.py" "$ICEFALL_SEED" "$ICEFALL" "$RUN"
python "$PROJECT/scripts/surt_libricss_eval/source.py" "$ICEFALL" "$RUN"
SH
```

### بازیابی شکست 203858-0fa879

خطای سلول ۳ در این run نشان داد نمایش ۱۴۳۶ symlink به محتوای واقعیِ موردانتظار Git
نمی‌رسد؛ اختلاف صرف permission نیست. منشأ دقیق این تغییر filesystem از لاگ معلوم نیست.
حذف guard یا پذیرفتن فایل‌های link-text راه درست نیست؛ کد decoder ممکن است قابل import
نباشد. سلول ۳ جدید از objectهای همان SHA checkout تازه می‌سازد و مسیرهای قبلی را حفظ
می‌کند. فایل `source-checkout.json` مسیر دقیق checkout جدید را ثبت می‌کند و env همهٔ
مراحل بعدی را به همان مسیر می‌برد.

در همین session: فقط سلول **۱۰** run فعلی را آرشیو کنید. سپس اصلاحات را push، SHA جدید
را در سلول **۱** وارد و اجرا کنید؛ بعد **۳، ۳ج، ۴، ۵، ۶، ۷، ۸، ۹، ۱۰**. ۲ و ۳ب در
صورت موفقیت قبلی نیاز به تکرار ندارند. dataset و cache مدل دست‌نخورده‌اند. لازم نیست
پوشهٔ Icefall قدیمی، markerها یا ledger را دستی پاک یا جابه‌جا کنید.

## سلول ۳ب — دریافت مستقیم وزن و tokenizer رسمی در session تازه

در notebook تازه Internet را در تنظیمات Kaggle فعال کنید و سلول‌های ۱، ۲ و ۳ همین
راهنما را اجرا کنید؛ سپس این سلول را اجرا کنید. تنها تنظیم دستی کد، SHA کامیت در سلول ۱
است. نیازی به اجرای ران‌بوک 1A، نصب dependency تازه یا انتخاب checkpoint نیست.

این مرحله فقط سه فایل زیر را از revision ثابت رسمی دریافت می‌کند؛ مدل load نمی‌شود:

```text
/kaggle/working/surt-libricss-eval/cache/model/exp/surt_base/pretrained.pt
/kaggle/working/surt-libricss-eval/cache/model/data/lang_bpe_500/bpe.model
/kaggle/working/surt-libricss-eval/cache/model/data/lang_bpe_500/tokens.txt
```

حجم مجموع فایل‌ها **۱۰۷٬۱۹۴٬۷۰۹ بایت، حدود ۱۰۲٫۲۳MiB** است. هر فایل فقط پس از تطبیق
اندازه و SHA256 پین‌شده نام نهایی می‌گیرد. فایل معتبر موجود دوباره دریافت نمی‌شود؛ فایل
موجود با hash متفاوت overwrite نمی‌شود. سقف دیسک فاز و فضای آزاد هم پیش از دریافت بررسی
می‌شوند. این سلول LibriCSS، دادهٔ LibriSpeech یا وزن فارسی را دریافت نمی‌کند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 03b-official-model bash <<'SH'
set -euo pipefail
if python "$PROJECT/scripts/surt_libricss_eval/inputs.py" assets "$RUN"; then
  printf 'Existing official Base assets verified; download skipped.\n'
else
  printf 'Preparing bounded download of the three pinned official English assets.\n'
  timeout --signal=TERM --kill-after=15s 630s \
    python "$PROJECT/scripts/surt_libricss_eval/download_model.py" "$RUN"
  python "$PROJECT/scripts/surt_libricss_eval/inputs.py" assets "$RUN"
fi
SH
```

فایل `cache/weight-download-ledger.jsonl` **پیش از هر request** کل اندازهٔ مورد انتظار
به‌اضافهٔ یک بایت را رزرو می‌کند؛ شکست یا قطع kernel این رزرو را پس نمی‌گیرد. مجموع رزرو
در تمام تلاش‌ها حداکثر ۲۵۶MiB است؛ این حساب محافظه‌کارانهٔ payload است و سربار HTTP/TLS
را اندازه نمی‌گیرد. retry و Range resume خودکار وجود ندارد. ledger، marker و partialهای
ناموفق را پاک نکنید؛ در سقف/خطا سلول ۱۰ را اجرا و restart خصوصی را حفظ کنید. URL موقت،
cookie و header ذخیره یا چاپ نمی‌شوند. دانلود موفقِ سه فایل و مسیر دقیقشان در log و
`model-download-*.json` ثبت می‌شود. ثبت discovery اولیهٔ ناموفق فقط سابقه است و پس از
موفقیت دریافت، اجرای سلول ۴ را متوقف نمی‌کند.

در پایان این سلول باید پیام `Official Base/tokenizer hashes verified` ببینید. سپس سلول
**۳ج** را برای آماده‌سازی دادهٔ آپلودشده و بعد سلول ۴ را اجرا کنید.

## سلول ۳ج — آماده‌سازی دادهٔ آپلودشدهٔ شما، بدون JSON دستی

مسیر ورودی شما از قبل در `configs/surt_libricss_eval/data-input.json` ثبت شده است:

```text
/kaggle/input/datasets/alimanzour77/libricss-files
```

فقط اتصال همین Dataset به notebook لازم است. سلول، پوشهٔ `for_release` را حتی در صورت
وجود پوشه‌های میانی پیدا می‌کند. اگر Kaggle هنوز `for_release.zip` را به‌صورت فایل نگه
داشته باشد، همان ZIP از mount خوانده می‌شود؛ هیچ دانلود دیگری لازم نیست.

ابتدا تمام transcriptهای موجود session1–9 در سقف metadata بررسی می‌شوند و ۲۸ بازهٔ
هدف با همان seed/قواعد انتخاب قبلی، پیش از مشاهدهٔ خروجی مدل، برنامه‌ریزی می‌شوند.
سپس فقط recordingهای موردنیاز hash و header-check می‌شوند. در حالت استخراج‌شده، rawها
مستقیماً از mount خوانده می‌شوند و کپی نمی‌شوند؛ در حالت ZIP فقط همان recordingها به
`/kaggle/working/surt-libricss-eval/data-cache/<RUN_ID>/` استخراج می‌شوند. کل corpus
استخراج یا کپی نمی‌شود. سقف بایت منبع ۴GiB و سقف دیسک فاز ۴GiB حفظ شده‌اند؛ پیش از
استخراج اندازهٔ اعضای لازم و حاشیهٔ خروجی بررسی می‌شود. در صورت تجاوز، برنامه با گزارش
متوقف می‌شود و نمونه یا سقف را خودکار تغییر نمی‌دهد.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 03c-uploaded-data \
  timeout --signal=TERM --kill-after=15s 930s \
  python "$PROJECT/scripts/surt_libricss_eval/prepare_data.py" "$RUN" \
    --input /kaggle/input/datasets/alimanzour77/libricss-files
```

پیام پایان باید تعداد transcriptها، تعداد نمونهٔ برنامه‌ریزی‌شده، تعداد recordingها،
اندازهٔ منابع و مسیر source آماده را نشان دهد. خروجی‌های زیر بدون ورود دستی ساخته می‌شوند:

- `preparation-plan.json`: دامنهٔ بررسی و حجم واقعی منابع انتخاب‌شده؛
- `preselection.json`: شناسه/offset/duration نمونه‌ها پیش از خواندن صوت؛
- `prepared-provenance.json`: checksum و مشخصات واقعی فایل‌ها، با منشأ اعلام‌شدهٔ کاربر؛
- `prepared-input.json`: اتصال source و hash metadata برای سلول ۴.

وجود فایل با نام رسمی یا تطبیق hash محاسبه‌شده، اصالت مستقل corpus را اثبات نمی‌کند؛
این محدودیت ثبت می‌شود. بررسی شرایط بازنشر unknown باقی می‌ماند و تأیید ساختگی برای آن
نوشته نمی‌شود؛ خروجی‌ها برای ارزیابی خصوصی‌اند. نام فایل، متن و sourceها وارد review
عمومی نمی‌شوند. سلول ۶ باید دقیقاً همان برنامهٔ metadata را بازتولید کند؛ در اختلاف
متوقف می‌شود، نه اینکه نمونهٔ دیگری جایگزین کند.

## ترتیب اجرا پس از این اصلاح

ابتدا تغییرات را push کنید و SHA جدید را در سلول ۱ بگذارید تا attempt تازه با snapshot
درست ساخته شود. در **همین session دارای محیط و وزن معتبر**، سلول‌های **۱، ۳، ۳ج، ۴، ۵، ۶،
۷، ۸، ۹ و ۱۰** را اجرا کنید. لازم نیست ۲ یا ۳ب را دوباره اجرا کنید اگر در همین session
قبلاً موفق بوده‌اند؛ cache وزن و محیط باقی می‌مانند. سلول ۳ فقط hashهای source موجود را
برای run جدید ثبت می‌کند و اگر checkout موجود است دوباره clone نمی‌کند. سلول ۳ج به
کد، snapshot جدید و محیط قبلی نیاز دارد و recipe را تغییر نمی‌دهد.

در **session کاملاً تازه** ترتیب کامل این است: **۱، ۲، ۳، ۳ب، ۳ج، ۴، ۵، ۶، ۷، ۸، ۹، ۱۰**.
اجرای هیچ سلولی از 1A یا فاز فارسی لازم نیست. در شکست ۳ج، فقط سلول ۱۰ را برای حفظ شواهد
اجرا کنید. rawهای `data-cache` در restart کپی نمی‌شوند؛ برای انتخاب تازه همان Dataset را
دوباره متصل کنید. صوت‌های منتخب مرحلهٔ ۷ در listening/restart باقی می‌مانند.

## سلول ۴ — ورودی خصوصی واقعی و assetهای رسمی موجود

اگر سلول ۳ج موفق بوده، سلول ۴ `prepared-input.json` را به‌طور مستقیم می‌خواند و
نیازی به وجود `provenance.json` داخل Dataset آپلودشده نیست.

پیام `Official Base/tokenizer hashes verified` یعنی بخش مدل آماده است. اگر خط بعدی
`BLOCKED_DATA` باشد، مشکل مربوط به صوت و مرجع LibriCSS است. در session تازه‌ای که فقط
سلول‌های همین راهنما را اجرا کرده، دادهٔ LibriCSS خودکار موجود نمی‌شود: سلول ۳ب فقط مدل
را می‌گیرد. فازهای 1A و ۲ نیز این corpus را فراهم نمی‌کنند.

discovery اکنون علت را دقیق جدا می‌کند:

- `LIBRICSS_AUDIO_NOT_FOUND`: هیچ `raw_recording.wav` زیر `/kaggle/input` دیده نشده؛
  ورودی خصوصی حاوی دادهٔ واقعی را متصل کنید.
- `LIBRICSS_PROVENANCE_MISSING`: فایل با نام ضبط پیدا شده، اما provenance موجود نیست؛
  منشأ واقعی و قرارداد ورودی باید تکمیل شود. ساخت JSON بدون خود داده کافی نیست.
- `LIBRICSS_LAYOUT_OR_PROVENANCE_INVALID`: مشکل دقیق JSON یا محل `for_release` در
  گزارش ثبت می‌شود؛ ساختار ورودی را مطابق قرارداد اصلاح کنید.
- `MULTIPLE_LIBRICSS_INPUTS`: بیش از یک root معتبر متصل است؛ مسیرها چاپ می‌شوند و
  باید فقط ورودی موردنظر باقی بماند.

اگر خود داده را ندارید، اجرای مجدد سلول‌ها آن را فراهم نمی‌کند. مسیر دریافت محدود
رسمی احراز نشده و تنها ZIP کاملِ مشاهده‌شده حدود ۶٫۴۱GB است؛ دریافت و استخراج کامل
همچنان خارج از مجوز این ران‌بوک است. در این وضعیت تا تأمین منبع واقعی متوقف شوید،
شواهد را با سلول ۱۰ نگه دارید و سلول‌های extraction/inference را اجرا نکنید.

Discovery فقط ورودی mountشده و cache موجود را می‌خواند. دقیقاً یک root دادهٔ معتبر باید
متصل باشد. در نبود آن `data-blocker.json` ایجاد می‌شود؛ در نبود وزن درست
`asset-blocker.json` می‌ماند. دانلود کامل یا جایگزینی خودکار نداریم. پس از این شکست،
سلول آرشیو همچنان قابل اجراست؛ برای تلاش بعد ID تازه و ورودی صحیح لازم است.

تکرار discovery، blocker قبلی را حفظ و نتیجهٔ هر بررسی را در
`asset-blocker-attempt-*.json` یا `data-blocker-attempt-*.json` ثبت می‌کند. گزارش وزن مشخص
می‌کند کدام فایل در هر مسیر بررسی‌شده مفقود یا دارای hash متفاوت است. وجود blocker قبلی
به‌تنهایی دیگر خطای `FileExistsError` ایجاد نمی‌کند. وزن و tokenizer انگلیسی باید هر سه
در ساختار قرارداد کنار هم باشند؛ وجود وزن فارسی یا فایل review کافی نیست.

برای اجرای گرفتار این خطا، ابتدا با سلول ۱۰ همان run را آرشیو کنید؛ فایل blocker،
partialها و ledger را حذف نکنید. پس از push اصلاح، SHA تازه را در سلول ۱ قرار دهید و با
Run ID تازه ادامه دهید تا snapshot/hash سورس با کد اجراشده منطبق بماند. محیط موجود و
checkout اختصاصی Icefall بازاستفاده می‌شوند. تا selection فریز نشده، فقط آرشیو لازم است؛
scoring در این نقطه قابل اجرا نیست.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 04-inputs bash <<'SH'
set -euo pipefail
python "$PROJECT/scripts/surt_libricss_eval/inputs.py" assets "$RUN"
python "$PROJECT/scripts/surt_libricss_eval/inputs.py" data "$RUN"
SH
```

## سلول ۵ — تست‌های قرارداد و scorer؛ فقط Kaggle

این fixtureها شواهد کیفیت recognition نیستند. تست جابه‌جایی شاخه، خروجی خالی، ترتیب و
مرز utterance، بیش از دو گوینده، تفاوت PI/ORC، micro-average، عدم قطع جمله و وجود WAV در
listening و نبود متن خصوصی در review اجرا می‌شود. هیچ مرحلهٔ آموزشی تست نمی‌شود.
در شکست این سلول inference را اجرا نکنید؛ آرشیو بگیرید. `tests-passed.json` فقط پس از
exit=0 ایجاد می‌شود؛ شروع inference وجود آن و تطبیق hash تست‌ها را می‌خواهد.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 05-tests bash <<'SH'
set -euo pipefail
python -m unittest discover -s "$PROJECT/tests" -p test_surt_libricss_eval.py -v
python - <<'PY'
import os
from pathlib import Path
from eval_common import write,sha256
run=Path(os.environ['RUN']); project=Path(os.environ['PROJECT'])
write(run/'tests-passed.json',dict(status='passed', execution='Kaggle only',
      test_source_sha256=sha256(project/'tests/test_surt_libricss_eval.py'),
      fixtures_are_asr_quality_evidence=False))
print('Scoring/selection/packaging contract tests passed; not ASR quality evidence:',run/'tests-passed.json')
PY
SH
```

## سلول ۶ — inventory، انتخاب و فریز پیش از inference

کل transcriptهای recordingهای موجود استفاده می‌شوند. seed ثابت است؛ شروط هر بازه،
دو گویندهٔ متمایز در کل بازه، مدت ۱۰–۶۰ثانیه و جملات کامل‌اند. حداقل سه session ترجیح
دارد؛ کمبود آن در گزارش limitation است. هدف ۲۸ نمونه است؛ تعداد کمتر با علت ثبت می‌شود.
پس از decode هیچ نمونه‌ای جایگزین نمی‌شود. نسبت رسمی شرط و overlap مرجع crop جدا هستند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 06-selection bash <<'SH'
set -euo pipefail
timeout 660s python - <<'PY'
import json,os,subprocess,sys
from pathlib import Path
run=Path(os.environ['RUN'])
binding=json.loads((run/'data-input.json').read_text())
cmd=[sys.executable,os.environ['PROJECT']+'/scripts/surt_libricss_eval/selection.py',str(run),binding['path']]
for key,flag in [('provenance_file','--provenance'),('plan_file','--plan')]:
    if binding.get(key):
        cmd += [flag,binding[key]]
subprocess.run(cmd,check=True)
PY
SH
```

`selection-seal.json` hash config، manifest، inventory، selection report و provenance را
ثبت می‌کند. سورس snapshot/hashها هم بررسی می‌شوند. نمونه‌های آسان یا موفق پس از decode
جایگزین نمی‌شوند. کمبودِ recording متصل‌شده، نمونه‌گیری را availability-biased می‌کند.

## سلول ۷ — extraction دقیق SDM و مرجع کامل

کانال صفر raw ضبط خوانده می‌شود و loudness رسمی با Lhotse به −23 LUFS می‌رود. input.wav
به‌صورت FLOAT ذخیره می‌شود تا clipping/quantization اضافه نشود؛ همین فایل مجدداً برای
inference خوانده و hash آن بررسی می‌شود. سایر کانال‌ها میانگین گرفته نمی‌شوند.
متن خام و normalized هر جمله، زمان مرجع، گوینده، source hash و offset حفظ می‌شوند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 07-extraction \
  timeout 900s python "$PROJECT/scripts/surt_libricss_eval/pipeline.py" extract "$RUN"
```

شکست extraction در پوشهٔ همان نمونه می‌ماند؛ مرجع حذف نمی‌شود. input.wav فاقد extraction
موفق به‌عنوان صوت معتبر در index معرفی نمی‌شود. کنترل duplicate PCM دقیق است؛ عدم تکرار
بازکدگذاری‌شده یا شباهت معنایی صوت اثبات نشده است.

## سلول ۸ — inference واقعی strict، warmup و منابع

**تنها بلوک اجرای این مرحله همین بلوک زیر است.** آن را پس از موفقیت سلول ۷ اجرا کنید.
بلوک‌های تشخیصی در ضمیمهٔ انتهای راهنما هستند و مدل را اجرا نمی‌کنند.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 08-inference bash <<'SH'
set -euo pipefail
ASSETS="$(python -c 'import os,json; print(json.load(open(os.environ["RUN"]+"/assets.json"))["path"])')"
timeout --signal=TERM --kill-after=30s 2100s \
  python "$PROJECT/scripts/surt_libricss_eval/inference.py" "$RUN" "$ICEFALL" "$ASSETS"
SH
```

یک warmup برای هر نمونه و سپس اندازه‌گیری با CUDA sync قبل/بعد، feature/decode seconds،
RTF و peak allocated/reserved VRAM ثبت می‌شود. RTF decoding زمان load/IO/warmup نیست؛
wall کل run جداست. timeout بیرونی حفاظت نهایی در hang کرنل است؛ حدود داخلی به‌صورت best
effort بین فراخوانی‌ها اعمال می‌شوند. OOM/timeout/decode failure/متن خالی گزارش می‌شوند.
پس از خطا، **سلول ۹ و ۱۰ را اجرا کنید**؛ آنها مدل را دوباره load نمی‌کنند.

`branch_0.txt` و `branch_1.txt` متن خام دو خروجی‌اند؛ نامشان speaker_1/2 نیست.
`predictions.json` token ID، branch و emission index/time اسمی upstream را دارد.
این زمان مرز کلمه نیست؛ oracle scorer و زمان مرجع در فایل‌های جدا و با برچسب جدا هستند.
هیچ خروجی waveform جداسازی‌شده‌ای تولید نمی‌شود.

پایان موفق باید پیام `Inference: N completed, M failed` و فایل
`inference-completed.json` ایجاد کند؛ شمار failed را بررسی کنید. عبارت `Completed`
سلول به‌تنهایی کافی نیست، چون شکست تک‌نمونه‌ها ممکن است در گزارش ثبت و سپس runner
پایان یافته باشد. `Started: False` در ابزار تشخیصی یعنی هنوز inference آغاز نشده است؛
نشانهٔ موفقیت یا الزاماً قطع‌شدن مدل نیست.

## سلول ۹ — scoring، CSV، گزارش فارسی و index شنیداری

**شکست پیش از سلول ۶:** هیچ selection فریز نشده و امتیاز WER معنی ندارد. برای حفظ
شواهد فقط سلول **۱۰** کافی است. سلول ۹ اکنون در نبود `selection-seal.json` با پیام
`Scoring SKIPPED` و بدون ساخت عدد یا فایل metrics پایان می‌یابد؛ نبود انتخاب، FileNotFoundError
نخواهد داد. **شکست پس از فریز انتخاب، مانند load مدل در سلول ۸:** ابتدا ۹ و سپس ۱۰ را
اجرا کنید تا تمام referenceها با وضعیت failure در مخرج بمانند.

حتی اگر load مدل یا اجرای یک نمونه شکست خورد، این سلول را اجرا کنید. نبود prediction
با status=failed و دو branch خالی امتیاز می‌گیرد؛ شکست بی‌صدا از denominator حذف نمی‌شود.
اگر انتخاب فریز نشده باشد، scoring معنایی ندارد و متوقف می‌شود؛ آرشیو همچنان ممکن است.

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 09-score-report \
  timeout 600s python "$PROJECT/scripts/surt_libricss_eval/pipeline.py" score "$RUN"
```

ORC اصلی با MeetEval=0.4.3 و همان interface لیست utteranceهای زمان‌مرتب recipe است.
PI هر گوینده را زمان‌مرتب concatenate و روی permutation دو branch کمینه می‌کند؛ برای
بیش از/کمتر از دو speaker مقدار N/A دارد. هر دو مرجع/hypothesis از normalization v1
یکسان عبور می‌کنند. تجمیع از مجموع errors/words، و خلاصهٔ overlap، controls و هر شرط
جداست. تمام نمونه‌ها در HTML هستند؛ oracle assignment خروجی diarization مدل نیست.

برای نمایش در notebook، در یک سلول نمایشی Python اختیاری از `IPython.display.IFrame`
با مسیر واقعی index چاپ‌شده استفاده کنید؛ اگر Kaggle پخش relative WAV در iframe را
محدود کرد، بستهٔ listening را خصوصی دریافت و index.html کنار samples/ را باز کنید.
هیچ لینک بیرونی، کتابخانهٔ CDN یا سرویس انتشار لازم نیست.

## سلول ۱۰ — review، listening و restart حتی پس از شکست

این سلول فقط Python استاندارد می‌خواهد و در شکست ساخت محیط هم قابل اجراست. آرشیوهای
تکراری نام یکتا دارند. فایل موجود overwrite نمی‌شود. اگر asset هنوز پیدا/تأیید نشده،
restart همان شواهد/ledger را نگه می‌دارد و صریحاً `restart_has_model=false` می‌نویسد.
در کمبود فضای دیسک archive با مانع صریح متوقف می‌شود؛ cache یا ledger را پاک نکنید.

```bash
%%bash
set -euo pipefail
export EVAL=/kaggle/working/surt-libricss-eval
export PROJECT="$EVAL/project"
export RUN="$(cat "$EVAL/active-run.txt")"
bash "$PROJECT/scripts/surt_libricss_eval/cell.sh" 10-archive bash <<'SH'
set -euo pipefail
ASSET_ARGS=()
if [ -f "$RUN/assets.json" ]; then
  ASSETS="$(python3 -c 'import os,json; print(json.load(open(os.environ["RUN"]+"/assets.json"))["path"])')"
  ASSET_ARGS=(--assets "$ASSETS")
fi
timeout 660s python3 "$PROJECT/scripts/surt_libricss_eval/pipeline.py" archive "$RUN" "${ASSET_ARGS[@]}"
SH
```

مسیر تمام خروجی‌ها و سه آرشیو در پایان چاپ می‌شوند:

| خروجی | محتوا و کاربرد |
| --- | --- |
| `runs/<ID>/manifest.json`, `config.json`, `selection-seal.json` | انتخاب immutable پیش از inference، seed و hashها؛ manifest خصوصی است |
| `samples/<sample>/input.wav` | همان SDM/loudness-normalized واقعی خوانده‌شده توسط مدل |
| `reference.json`, `reference.txt` | تمام جملات، raw/normalized، زمان مرجع و speaker |
| `branch_0.txt`, `branch_1.txt`, `predictions.json` | خروجی خام دو شاخه، emission با منشأ و status؛ fallback شکست با برچسب |
| `samples/<sample>/scores.json` | S/D/I/words، ORC اصلی و PI، انتساب oracle با برچسب |
| `index.html` | پخش WAV، مرجع، هر دو شاخه و امتیاز **تمام** نمونه‌ها |
| `results.csv`, `summary.json`, `report.fa.md` | micro-WER، شروط و کنترل‌ها، failures و محدودیت‌ها |
| `archives/*-review-*.tar.gz` | allowlist کوچکِ config/source و آمار؛ بدون صوت/وزن/manifest/متن خصوصی/log خصوصی |
| `archives/*-listening-PRIVATE-*.tar.gz` | index، صوت‌های واقعاً موجود و همهٔ متن‌ها/امتیازهای منتخب؛ خصوصی |
| `archives/*-restart-PRIVATE-*.tar.gz` | همان run و cache/ledger و در صورت دسترسی assetهای رسمی؛ خصوصی |
| `archives/*-archive-index-*.json` | SHA/اندازهٔ هر آرشیو، تعداد WAV، وضعیت وزن و دستور بازیابی |

آرشیو، وجود تمام input.wavهای موجود در listening را کنترل می‌کند. در شکست استخراج،
فایل صوتی قابل‌اعتماد وعده داده نمی‌شود؛ علت و مرجع آن نمونه می‌ماند. review را جای
listening یا restart معرفی نکنید. اگر Kaggle extraction خصوصی را محدود می‌کند، با
dataset خصوصیِ دارای شرایط معتبر بازیابی کنید؛ داده و وزن به Git اضافه نمی‌شوند.

## تفسیر نتیجه و تصمیم بعدی

موفقیت فنی یعنی قراردادها و تمام مراحل مشخصاً موفق بوده‌اند؛ `scoring_status=completed` فقط
تمام‌شدن امتیازدهی است و حتی با شکست همهٔ decodeها ممکن است؛ `technical_pipeline` جداگانه
تکمیل مراحل فنی یا ناقص/مسدودبودن آن‌ها را نشان می‌دهد و پذیرش خودکار نیست. کیفیت recognition به
امتیازها و شنیدن واقعی هر دو گفتار نیاز دارد. ستون‌های ORC/PI هم‌معنی نیستند و تفاوتشان
می‌تواند ناشی از جابه‌جایی گوینده بین branchها باشد. ۲۸ نمونه برای تأیید/رد کلی مقاله
کافی نیست؛ adaptation/segmentation/زیرمجموعهٔ متفاوت اجازهٔ ادعای بازتولید اعداد را نمی‌دهد.

در کیفیت ضعیف، به ترتیب checkpoint/tokenizer، SDM/loudness، feature contract، alignment
مرجع، context/beam و scorer را با artifactها بررسی کنید. بدون تغییر انتخاب براساس test،
محدودیت را گزارش کنید. تشخیص شنیداری «هر دو گفتار دیده شده‌اند» ابتدا UNREVIEWED است؛
runner آن را از وجود دو branch نتیجه نمی‌گیرد. هیچ نتیجهٔ این فاز gate مرحلهٔ ۲ فارسی
را نمی‌بندد یا اجازهٔ آموزش/مرحلهٔ ۳/FastMSS نمی‌دهد.


## ضمیمهٔ اختیاری — تشخیص شکست؛ این بلوک‌ها inference نیستند

این ضمیمه فقط هنگام بررسی خطا استفاده می‌شود. در اجرای عادی، بلوک اصلی سلول ۸ را
اجرا کنید. برای شکست قبل از فریز نمونه‌ها، فقط سلول ۱۰ لازم است؛ بعد از فریز، ۹ و ۱۰.

سلول ۸ برای هر Run ID فقط یک inference attempt ثبت می‌کند. کلیک مجدد:

- اگر قبلاً شکست خورده باشد، همان **علت شکست اولیه** و مسیر `inference-failure.json`
  نمایش داده می‌شود و مدل دوباره load نمی‌شود؛
- اگر تمام شده باشد، شمار موفق/ناموفق قبلی نمایش داده می‌شود و decode تکرار نمی‌شود؛
- اگر فقط marker شروع وجود داشته باشد، اجرای هم‌زمان/قطع‌شده گزارش می‌شود؛ اجرای دوم
  آغاز نمی‌شود.

فایل `inference-started.json` را حذف نکنید. وجود آن به معنی موفقیت یا رسیدن به مدل
نیست. خطای قدیمی `FileExistsError` در همین فایل، خطای **تکرار سلول** بود و نمی‌گفت
اجرای اول چرا شکست خورده است. ابتدا این سلول خواندنی را در همان session اجرا کنید؛
به تغییر SHA، نصب یا بارگذاری مدل نیاز ندارد:

```bash
%%bash
set -euo pipefail
RUN="$(cat /kaggle/working/surt-libricss-eval/active-run.txt)"
python3 - "$RUN" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1])
print('Run:',run)
failure=run/'inference-failure.json'
completed=run/'inference-completed.json'
if failure.is_file():
    data=json.loads(failure.read_text())
    print('Original failure type:',data.get('error_type'))
    print('Original failure reason:',data.get('reason'))
    print('Evidence:',failure)
elif completed.is_file():
    print('Existing result:',completed.read_text().strip())
else:
    started=(run/'inference-started.json').exists()
    print('Started:',started)
    print('No terminal report: inspect the inference log (running/interrupted).' if started else 'Inference has not started: run the actual cell 8 block.')
    print('Logs:',run/'logs')
PY
```

علت اولیه باید بررسی شود؛ ساخت run تازه به‌تنهایی خطای مدل/محیط را رفع نمی‌کند. پس از
رفع آن، نتیجهٔ قبلی با ۹/۱۰ حفظ و attempt تازه ساخته شود. صرفاً برای نمایش این تشخیص
لازم نیست مراحل داده را تکرار کنید. با تغییر کد، snapshot/hash اجرای قبلی را بازنویسی
نکنید؛ تلاش واقعی بعدی باید از SHA جدید و Run ID جدید باشد.

Hash سه asset انگلیسی، نسخهٔ محیط و سورس واقعی نصب‌شده، معماری، هویت tokenها و کل
missing/unexpected/shape keys قبل از decode بررسی می‌شوند. checkpoint واقعی strict=True
load می‌شود؛ FP32 و TF32 غیرفعال است. تغییر checkpoint یا decoder، config/نام/pin مستقل
و تصمیم پیش از test می‌خواهد؛ انتخاب بهترین روش پس از مشاهدهٔ نتیجه مجاز نیست.

کنترل مشترک source در سلول‌های ۳ و ۸ اجرا می‌شود و گزارش یکتای
`icefall-worktree-audit-*.json` می‌سازد. SHA کامیت، فهرست دقیق فایل‌های tracked تغییرکرده،
mode اصلی/فعلی، فایل‌های untracked مسدودشده و hashهای نامنطبق در آن هستند. تنها تغییر
**محتوای کد** مجاز، patch دقیق sampler است. تفاوت executable bit یا تبدیل symlink
پین‌شده به کپی فقط وقتی پذیرفته می‌شود که بایت مؤثر فایل با blob همان HEAD پین‌شده
مطابق باشد. مقصد symlinkها در خود Git resolve می‌شود؛ برای لینکِ پوشه، تمام فایل‌های
موردانتظار بررسی می‌شوند و فایل اضافه پذیرفته نمی‌شود. به محض اختلاف واقعی کد، مسیر
خارج checkout، لینک تازه/نامعتبر یا فایل اجرایی untracked اجرا مسدود می‌شود. هیچ
`core.filemode=false`، تغییر global Git، chmod، reset یا بازنویسی سورس برای عبور از gate
انجام نمی‌شود. این سازگاری با نمایش filesystem، آزادکردن تغییرات کد نیست. گزارش‌های
غیرقابل‌اجرای `.log/.json/.csv/.txt` تا مجموع ۱۶MiB با hash ثبت می‌شوند و علت رد source
نیستند؛ محتویات آن‌ها وارد مدل نمی‌شوند. هیچ فایل یا تغییری خودکار حذف/reset نمی‌شود.

اگر اجرای قبلی در بررسی source متوقف شد، ابتدا همین سلول خواندنی را در همان session
اجرا کنید تا بدون بارگذاری مدل، نام فایل‌های واقعی مشخص شود. این سلول تغییری در کد یا
snapshot اجرای قبلی نمی‌دهد:

```bash
%%bash
set -euo pipefail
source /kaggle/working/surt-libricss-eval/project/scripts/surt_libricss_eval/env.sh
REPORT="$RUN/logs/icefall-mode-summary-$(date -u +%s)-$$.log"
git -C "$ICEFALL" diff --summary HEAD > "$REPORT"
printf 'Full Git representation summary: %s\n' "$REPORT"
sed -n '1,12p' "$REPORT"
```

برای شکست سلول ۳ فقط سلول ۱۰؛ برای شکست سلول ۸ پس از فریز نمونه‌ها، سلول‌های ۹ و ۱۰
را اجرا کنید. پس از push اصلاح و
قرار دادن SHA تازه در سلول ۱، در همین session دارای محیط و مدل آماده، ترتیب
**۱، ۳، ۳ج، ۴، ۵، ۶، ۷، ۸، ۹، ۱۰** است. ۲ و ۳ب لازم نیست تکرار شوند. سلول ۳ اکنون
هر تغییر واقعی source را قبل از آماده‌سازی مجدد داده نشان می‌دهد. اگر آنجا اختلاف **محتوای** فایل Python
یا مسیر ناشناخته‌ای گزارش شد، همان مسیرها باید بررسی شوند؛ با حذف فایل‌ها، دستکاری
hash یا `git reset --hard` کنترل را دور نزنید. cache، ledger و outputهای قبلی حفظ شوند.

### سابقهٔ بررسی خطای اجرای 195014-52daae

این بخش سابقهٔ بازیابی پیش از اجرای موفق است؛ برای run پذیرفته‌شده، دستور شروع مجدد نیست.

فایل `outputs/temp/inference-failure.json` ارائه‌شدهٔ کاربر نشان داد guard روی ۲۳۹۱ مسیر
tracked متوقف شده است: ۱۴۳۶ symlink مطابق نوع ثبت‌شده در Git پین‌شده، ۹۵۴ فایل با
mode اصلی 100755، و فایل sampler با mode اصلی 100644. متن خطا از untracked یا اختلاف
hash فایل‌های پین‌شده شکایت نکرده بود. این الگو با تغییر representation/permission
سازگار است؛ فایل خطا به‌تنهایی علت اعمال آن تغییرات را ثابت نمی‌کند. guard جدید محتوای
بایت‌ها را در Kaggle بررسی می‌کند تا این فرض واقعاً تأیید یا رد شود؛ فقط تشخیص permission
از روی نام فایل‌ها مبنای پذیرش نیست. `FileExistsError` بعدی، خطای تکرار attempt بود.

تمام تغییرات فعلیِ audit و جلوگیری از تکرار inference را **در یک commit** push کنید.
ابتدا اجرای قدیمی را با ۹/۱۰ حفظ کنید. در همان session آماده، با SHA جدید از سلول ۱
یک run تازه بسازید، سپس **۳، ۳ج، ۴، ۵، ۶، ۷، ۸، ۹، ۱۰**. ۲ و ۳ب لازم نیست تکرار شوند.
در صورت موفقیت سلول ۳، پیام `Icefall source verified by pinned content` می‌آید. اگر هنوز
مسدود شد، پیام کوتاه حداکثر چند مسیر واقعاً نامنطبق را نشان می‌دهد و جزئیات کامل در JSON
همان audit باقی می‌ماند؛ اصل خطا با فهرست هزاران نام پوشانده نمی‌شود. این اصلاح تضمین
موفقیت مراحل بعدی مدل نیست؛ هیچ مدل یا تستی محلی اجرا نشده است.


نظر بازبینی اجرای موفق 211112 در گزارش پذیرش ۲۰۲۶-۱۲-۰۳ ثبت شده است. مقدارهای
`completed_requires_review` و `UNREVIEWED` در summary/report خودکار، snapshot قبل از
نظر شنیداری کاربرند؛ برای ثبت پذیرش، آن فایل‌های خام را ویرایش یا آزمایش را تکرار نکنید.
