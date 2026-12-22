# SURT 2.0 فارسی | اجرای آموزش تک‌گویندهٔ CV27 در Kaggle

[Notebook 18](../notebooks/18_persian_surt_cv27_phase1_kaggle.ipynb) · [تنظیمات پین‌شده](../configs/surt_cv27_phase1/phase1.json)

**وضعیت ۲۰۲۶-۱۲-۲۲** — چهار دور [آموزش گسترش‌یافتهٔ سلول ۳۵](#cv27-expanded) روی ۳۹٬۸۹۶ کلیپ تکمیل شدند. گام ۱۰۰٬۳۶۲ با WER ۵۵٫۵۴٪ بهترین نتیجهٔ مشاهده‌شده در Dev بزرگ و گام ۱۰۹٬۸۸۱ با WER ۴۴٫۵۸٪ بهترین نتیجهٔ validation کوچک است. به تصمیم کاربر و استاد راهنما، آموزش فعلی متوقف شده و Continual Fine-tuning دوزبانه از وزن رسمی انگلیسی مسیر تأییدشدهٔ بعدی است. [راهنمای فعال CFT](PERSIAN_SURT_CONTINUAL_FINETUNING_FA.md) گام‌ها و منابع دادهٔ منتخب را مشخص می‌کند. [نتایج همهٔ آزمایش‌ها و فهرست checkpointها](experiments/surt_cv27_phase1_status_2026-12-22.md) · [بازبینی دستی سلول ۳۶](#cv27-manual-review) · [فازهای پژوهش](../phases.md).

امکان‌سنجی اولیه به تصمیم کاربر با نظر استاد راهنما خاتمه یافته است. بخش‌های شروع Notebook 18 و دریافت receiptهای gate در این راهنما دستور بازتولید تاریخی نسخه‌های اولیهٔ پیاده‌سازی‌اند. مسیر فعال از checkpointها و configهای آموزش موجود استفاده می‌کند. شرایط فنی receipt در کد نسخه‌های قبلی و محدودیت‌های دادهٔ ثبت‌شده برای تفسیر همان اجرا معتبرند.

## مدل و ممیزی انتقال

مقاله بازشناس را نخست با گفتار تک‌گویندهٔ LibriSpeech آموزش داد و سپس وزن آن را وارد SURT کرد. این فاز همان وظیفهٔ تک‌گوینده را برای فارسی اجرا می‌کند و بازشناس را با وزن‌های SURT Base منتشرشده، یعنی وزن‌هایی که مرحلهٔ آموزش انگلیسی روی مخلوط‌ها را هم پشت سر گذاشته‌اند، مقداردهی می‌کند. ورودی ویژگی تمیز مستقیماً وارد encoder می‌شود. [مقاله، بخش‌های IV و VI-D](https://arxiv.org/abs/2306.10559)

- در Icefall پین‌شده، SURT و دستور تک‌گویندهٔ streaming از یک سورس Zipformer استفاده می‌کنند. بدنهٔ AST سه کارخانهٔ encoder، decoder و joiner در دو recipe یکسان است. پیش‌فرض encoder تک‌گوینده ۳۸۴ بعد با لایه‌های `2,4,3,2,4` و feedforwardهای `1024,1024,2048,2048,1024` است. اجرای این فاز از کارخانه‌ها با آرگومان‌های Base استفاده می‌کند: ۲۵۶ بعد، `2,2,2,2,2` لایه، feedforwardهای ۷۶۸، attention بعد ۱۹۲ با ۸ head، downsampling داخلی `1,2,4,8,2`، subsampling خروجی ۴، decoder و joiner بعد ۵۱۲ و context پیش‌بینی ۲. تنظیمات encoder شامل chunk دیکود ۳۲ فریم ورودی و ۴ chunk چپ است. [recipe تک‌گوینده](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/librispeech/ASR/pruned_transducer_stateless7_streaming/train.py) · [recipe SURT](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/libricss/SURT/dprnn_zipformer/train.py)
- مسیر صوت: MP3 رسمی با libsndfile، میانگین کانال و resample چندفازی به ۱۶ kHz، float32 بدون ضریب ۳۲۷۶۸. Kaldifeat فیلترهای log-Mel هشتادبعدی، پنجرهٔ ۲۵ ms، گام ۱۰ ms، dither صفر، `snip_edges=false` و `high_freq=-400`؛ padding ویژگی `log(1e-10)`. I/O ویژگی روی CPU و forward/backward روی یک GPU FP32 بدون TF32. [frontend رسمی Base](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/libricss/SURT/dprnn_zipformer/pretrained.py)
- کلاس `Transducer` تک‌گوینده ساده و pruned RNN-T را از k2 محاسبه می‌کند. `prune_range=5`، `lm_scale=0.25` و `am_scale=0`. در این اجرای محدود، ترکیب ثابت `0.5 × simple + pruned` است. AdamW تازه با LR ثابت `1e-4`، weight decay برابر `0.01` و gradient clipping برابر ۵ انتخاب شده است. این انتخاب‌ها جای برنامهٔ warmup ضرایب loss و ScaledAdam/Eden و augmentation recipe اصلی را در این اجرای محدود می‌گیرند. CTC و lossهای چندگوینده در این کلاس وجود ندارند. [سورس loss تک‌گوینده](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/librispeech/ASR/pruned_transducer_stateless7/model.py)
- فایل `exp/surt_base/pretrained.pt` از revision مدل `5413ea7aac8d667d36127260ce5fa54253d74270` با هش [پین Base](../configs/surt_base/pins.json) کنترل می‌شود. ممیزی Kaggle کل checkpoint را با شکل، dtype، کلیدها و بارگذاری strict مدل کامل تطبیق می‌دهد. سپس کلیدهای بازشناس را یک‌به‌یک با مدل تک‌گوینده مقایسه می‌کند. هر اختلاف ساختاری اجرا را با `architecture-contract.json` متوقف می‌کند و باید پیش از تغییر سیاست بازبینی شود.
- هش فارسی `bpe.model` برابر `fa7d926a4cedcb84ce1fc1eecdeb9d108ada7144880b7a9a57ac0b3365f26fd2` و `tokens.txt` برابر `4ea8b93caa043eb15508ba3d2322c8a5a660158cf83da0550d5c5d2e4f64acea` است. کل جدول ۵۰۰ شناسه با ModelProto بررسی شد. blank=0 و sos/eos=1 از نوع user-defined و unk=2 از نوع unknown است. RNN-T طبق recipe از blank برای آغاز context و padding هدف استفاده می‌کند. شناسهٔ ۱ در هدف عادی وارد نمی‌شود. #0 و #1 در جدول انگلیسی شناسه‌های disambiguation خارج از مدل ۵۰۰ قطعه‌ای‌اند. [پین توکنایزر](../configs/surt_tokenizer_swap/phase2.json)
- تطبیق قطعه و نوع چهار سطر برای هر تانسور وابسته به واژگان می‌دهد: `0→0`، `1→1`، `2→2` و مرز کلمهٔ `▁` از `34→444`. ۴۹۶ سطر دیگر مقداردهی تازه دارند. هفت تانسور شامل embedding، وزن و bias خروجی joiner و وزن و bias هر دو projection سادهٔ AM/LM است. `transfer.json` عدد عناصر منتقل‌شده و تازه را برای هر پارامتر، نگاشت کامل و نتیجهٔ reload ذخیره می‌کند.
- handoff با نام `persian-recognizer.pt` شامل `model` با پیشوندهای `encoder.`، `decoder.`، `joiner.`، `simple_am_proj.` و `simple_lm_proj.`، SHA checkpoint آموزشی منتخب، آرگومان‌ها، revision و هش BPE است. `export.json` تانسورها و تعداد عناصر و strict reload فایل سریال‌شده را ثبت می‌کند. در ممیزی مقصد، همین وزن‌ها با state کامل یک SURT Base تازه با قرارداد BPE فارسی ترکیب و strict load می‌شوند. سه گروه `mask_encoder.`، `joint_encoder_layer.` و `ctc_output.` فقط در مقصد کامل‌اند و برای آموزش مرحلهٔ بعد تصمیم مستقل می‌خواهند.

## داده و قالب gate تاریخی نوت‌بوک ۱۸

MDC نسخهٔ `cv-corpus-27.0-2026-09-11`، locale فارسی `fa` و dataset ID `cmu5xazgy00finq074vaqo1b3` را ارائه می‌کند. آرشیو رسمی کامل ۱۱٬۲۳۶٬۶۶۰٬۹۵۶ بایت است. Notebook 18 آن را از خروجی متصل‌شدهٔ نوت‌بوک cv27-download می‌خواند. کل آرشیو و `train.tsv` در برابر پین توکنایزر کنترل می‌شوند. TSV رسمی آموزش ۳۰٬۴۱۱ ردیف دارد. [دیتاشیت فارسی](https://mozilladatacollective.com/datasets/cmu5xazgy00finq074vaqo1b3) · [API دانلود](https://mozilladatacollective.com/api-reference/docs) · [پین آرشیو و train.tsv](../tokenizer_pipeline/configs/tokenizer_config.yaml)

در checkout بررسی‌شده BPE فارسی و انگلیسی حاضرند. در مسیر تازه، خروجی نسخهٔ ذخیره‌شدهٔ `cv27-download` را با Add Input اضافه کنید. اولین سلول کد فایل کامل را زیر `/kaggle/input/notebooks/alimanzour77/cv27-download` پیدا می‌کند و `ARCHIVE_INPUT` را تنظیم می‌کند. اگر ورودی Base خصوصی سالم دارید `BASE_INPUT` را وارد کنید. نوت‌بوک هر دو فایل را با هش کنترل می‌کند. بسته‌های خصوصی اجرای قبلی شامل سه ledger پین‌شدهٔ mini و سایر مواجهه‌ها، و شواهد cross-release و صوتی همچنان ورودی‌های بازبینی هستند.

| محدودیت داده در بررسی اولیه | شاهد مورد نیاز برای freeze همان نسخه |
| --- | --- |
| سلامت MP3 | اختلاف reported/decoded برای ۶۴ کلیپ اجرای پایلوت و موارد flag‌شدهٔ CV27 را با اندازهٔ منبع، صحت archive/member و decode مستقل تا EOF مقایسه کنید. مشخص کنید اختلاف کدام ردیف به header، padding یا خرابی برمی‌گردد و ردیف‌های مردود را ثبت کنید. |
| تداوم شناسهٔ CV22/CV27 | مستند قرارداد شناسهٔ ناشناس یا شواهد مستقل برای تعیین هم‌ارزی و حذف موارد نامطمئن از held-out. هر alias مرتبط CV27 را به ledger خصوصی مواجهه اضافه کنید. |
| کامل‌بودن مواجهه | سه فایل پین‌شدهٔ mini و همهٔ ledgerهای آموزش، تصمیم کیفیت، صوت/inspection و attemptهای مرتبط را با هش ثبت کنید. دریافت metadata صرف برای access سابقهٔ منشأ است. exposureهایی با شناسهٔ ناتمام باید در بازبینی تعیین تکلیف شوند. |
| تکرار بازکدگذاری یا برش | روی train/dev/test نامزد و صوت مواجهه‌های مرتبط، گزارش fingerprint صوتی مقاوم به تغییر codec و مقایسه با جابه‌جایی زمانی تهیه کنید. روش، آستانه، محدودهٔ بررسی، پوشش صوت قبلی و نتیجهٔ بررسی موارد مرزی را ثبت کنید. خروجی قابل مصرف freeze شناسه‌های ردیف‌های حذف‌شدنی است. هش دقیق فایل و موج در کد کنترل می‌شود و شواهد fingerprint باید جداگانه تهیه و بازبینی شود. |
| حساب تاریخی انتقال | ledgerها و رسیدهای قدیمی را بازیابی کنید. اگر ناقص ماند، حداقل ۲۶۸٬۱۷۳٬۳۱۳ بایت رزرو ثبت‌شده و محدودیت حسابرسی را با تأیید بازبین حفظ کنید. دریافت جدید شمار بایت و هش مستقل دارد. |

[بازبینی پایلوت و پنج مانع](experiments/surt_pilot_2_review_2026-12-02.md) · [پین ledgerهای mini](../configs/surt_pilot/exposure-inventory-v1.json)

سلول آماده‌سازی یک بار TSVهای رسمی و یک بار کلیپ‌های متناظر را از آرشیو می‌خواند. manifest خصوصی `candidates.jsonl` متن اصلی/نرمال، شناسه و هش‌ها، برچسب BPE، طول اعلامی decoder، تعداد نمونهٔ decode، مدت و دلیل حذف را ثبت می‌کند. نرمال‌سازی همان تبدیل Yeh/Kaf، NFC و فاصلهٔ tokenizer build است. ZWNJ، علائم و متن mixed-script مجاز مطابق ساخت BPE حفظ می‌شوند. صوت، گوینده، متن و دنبالهٔ هدف نامعتبر حذف می‌شوند. محدودیت هر کلیپ ۰٫۵ تا ۲۵ ثانیه و ۲۵۶ قطعهٔ BPE است. تکرار یک متن با صوت و گویندهٔ مستقل مجاز است. تعداد unk و شمار کل برچسب‌ها برای هر split گزارش می‌شوند. [پیاده‌سازی نرمال‌سازی](../tokenizer_pipeline/scripts/normalize_transcripts.py)

تمرین روی ردیف‌های واجد شرایط train است. هیچ ردیفی از dev/test به train جابه‌جا نمی‌شود. پس از حذف موارد بازبینی‌شده و برخوردهای exact، اولویت مالکیت شناسه و هش train سپس dev سپس test است. exposure شناخته‌شده از dev/test حذف می‌شود. validation از اولین حداکثر ۲۵۶ ردیف dev واجد شرایط به ترتیب هش seed و clip نام تشکیل می‌شود. test رسمی واجد شرایط کامل فریز و برای ارزیابی نهایی نگه داشته می‌شود. گزارش `frozen.json` اندازه و مدت اندازه‌گیری‌شده، پوشش unk و SHA هر manifest را ثبت می‌کند.

### قالب تصمیم خصوصی gate

`GATE_JSON` باید کنار فایل‌های شاهد قرار بگیرد. `candidates_sha256` به فایل همان attempt اشاره می‌کند. شناسهٔ ردیف، نام split داخلی و شمارهٔ ردیف دادهٔ TSV از ۱ است، مانند `validation:217`.

```json
{
  "decision": "APPROVED",
  "reviewer": "<reviewer>",
  "candidates_sha256": "<sha256>",
  "items": {
    "mp3_integrity": {
      "status": "resolved", "decision_note": "<integrity conclusion>",
      "evidence_file": "mp3-audit.json", "evidence_sha256": "<sha256>"
    },
    "cross_release_speakers": {
      "status": "resolved", "decision_note": "<speaker continuity/alias conclusion>",
      "evidence_file": "speaker-review.json", "evidence_sha256": "<sha256>"
    },
    "prior_exposure": {
      "status": "resolved", "decision_note": "<exposure inventory conclusion>",
      "evidence_file": "exposure-review.json", "evidence_sha256": "<sha256>",
      "ledgers": {
        "exposure-ledger.json": "<pinned SHA-256>",
        "inspection-ledger.json": "<pinned SHA-256>",
        "selection.json": "<pinned SHA-256>",
        "additional-exposures.json": "<SHA-256 if applicable>"
      }
    },
    "reencoded_trimmed_duplicates": {
      "status": "resolved", "decision_note": "<fingerprint review conclusion>",
      "evidence_file": "duplicate-audit.json", "evidence_sha256": "<sha256>"
    },
    "historical_transfer": {
      "status": "accepted_lower_bound", "decision_note": "<historical accounting limitation>",
      "evidence_file": "transfers.json", "evidence_sha256": "<sha256>",
      "documented_lower_bound_bytes": 268173313
    }
  }
}
```

`mp3-audit.json` باید `candidates_sha256` و `exclude_rows` داشته باشد. `duplicate-audit.json` همین دو فیلد به‌علاوهٔ `scope: ["train", "validation", "test", "prior_exposure"]`، `method` و `exposure_ledgers` برابر با map ردیف بالا را لازم دارد. نتیجهٔ فهرست خالیِ حذف فقط با شواهد پوشش کافی معتبر است. ledger تکمیلی یک لیست رکورد JSON با یک یا چند کلید `speaker_hash`، `source_id`، `source_id_sha256`، `original_sha256`، `waveform_sha256` است. scheme گوینده `SHA256(UTF8("cv-client:" + client_id.strip()))` است. برای ledgerهای قدیمی سه هش پین‌شده اجباری است. محتوای خصوصی را در Git یا بستهٔ مرور قرار ندهید.

## اجرای فنی یک گام با prepare موجود

دامنهٔ تأییدشدهٔ این مسیر یک به‌روزرسانی optimizer از warm start و بررسی فنی validation است. زیرمجموعهٔ رسمی train برای update و validation ثابت برای مقایسهٔ گام صفر و یک به کار می‌روند. `freeze` ابتدا سه ledger mini را با پین پروژه می‌سنجد، برخوردهای دقیقِ شناخته‌شدهٔ گوینده، شناسهٔ کلیپ و هش صوت را در dev و test حذف می‌کند و جدایی splitهای رسمی را بررسی می‌کند. رسید `frozen.json` با `TECHNICAL_ONE_STEP` و `quality_gate=OPEN` محدودیت پوشش تاریخچه، تداوم شناسه، نزدیک‌تکرارها و بررسی مستقل سلامت MP3 را ثبت می‌کند. این رسید برای اجرای دقیقاً یک گام بدون resume معتبر است. ارزیابی نهایی test و export عادی به gate کامل وابسته‌اند.

در سشن فعلی، `PREPARE_ATTEMPT` را روی شناسهٔ prepare موفق بگذارید. نوت‌بوک `prepare/candidates.jsonl` و سه ledger پین‌شده در `gate/` را از آن تلاش می‌خواند. یک `ATTEMPT_OVERRIDE` تازه تعیین کنید تا تمام خروجی‌های جدید در مسیر جداگانه نوشته شوند. مثال برای prepare فعلی:

```python
PROJECT_SHA = "<full pushed SHA containing the technical gate>"
ATTEMPT_OVERRIDE = "cv27-p1-technical-step1"
PREPARE_ATTEMPT = "cv27-p1-tsv-retry-01"
TECHNICAL_ONE_STEP = True
GATE_JSON = ""
RESUME_PT = ""
STOP_STEP = 1
ALLOW_SETUP = True
ALLOW_AUDIT = True
ALLOW_FREEZE = True
ALLOW_FIT = True
```

`AUDIT_DIR` را روی پیش‌فرض تلاش تازه نگه دارید. سلول تنظیمات را اجرا کنید. سپس سلول ۱ برای checkout SHA جدید، سلول ۲ برای رسید ممیزی همان SHA، بخش دوم ۴ برای freeze فنی و سلول ۶ برای update را به‌ترتیب اجرا کنید. محیط، checkpoint انگلیسی موجود و cache کلیپ‌ها در همان سشن بازاستفاده می‌شوند. سلول‌های ۳ و prepare در این مسیر از قبل انجام شده‌اند. بعد از اجرای موفق، `freeze/frozen.json`، `fit/fit.json`، `fit/checkpoint-000001.json` و `fit/step-000001.pt` را در خروجی خصوصی نگه دارید.

## یک epoch و خروجی آزمایشی وزن بازشناس

این مسیر همهٔ کلیپ‌های واجد شرایط `train` را یک بار، با ترتیب قطعی seed و batch حداکثر چهار کلیپ، به بازشناس می‌دهد. اولین epoch از warm start ممیزی‌شدهٔ انگلیسی‌به‌فارسی آغاز می‌شود. checkpoint فنی یک‌گام به‌عنوان شاهد جداگانه حفظ می‌شود. تعداد update از manifest فریز‌شده محاسبه می‌شود. با ۳۰٬۴۱۱ کلیپ تعداد گام‌ها ۷٬۶۰۳ است و حذف‌های `freeze` می‌توانند تعداد واقعی را کاهش دهند.

تداخل‌های دقیق سه ledger پین‌شدهٔ mini از dev و test حذف و جدایی splitهای رسمی دوباره بررسی می‌شود. ارزیابی انتخاب وزن فقط روی validation ثابت انجام می‌شود. رسید `CV27_FIRST_EPOCH` با `quality_gate=OPEN` محدودیت پوشش تاریخچه را ثبت می‌کند. مسیر `final-test` همچنان به gate کامل وابسته است.

در نسخهٔ تازهٔ Notebook 18، سلول تعیین آرشیو و سلول تنظیمات را اجرا کنید. برای استفاده از خروجی نسخهٔ ذخیره‌شده در سشن تازه، آن را با Add Input متصل کنید و `SAVED_PHASE_DIR` را روی مسیر پوشهٔ `surt-cv27-phase1` **داخل همان ورودی** بگذارید. در سشن فعلی این مقدار خالی می‌ماند. تنظیمات نمونه:

```python
PROJECT_SHA = "<full pushed SHA containing first-epoch support>"
ATTEMPT_OVERRIDE = "cv27-p1-first-epoch-01"
PREPARE_ATTEMPT = "cv27-p1-tsv-retry-01"
ONE_EPOCH = True
TECHNICAL_ONE_STEP = False
GATE_JSON = ""
RESUME_PT = ""
ALLOW_SETUP = True
ALLOW_AUDIT = True
ALLOW_FREEZE = True
ALLOW_FIT = True
ALLOW_BUNDLE = True
```

1. سلول **۱** سورس SHA جدید و محیط پین‌شده را آماده می‌کند. سلول **۲** ممیزی متناظر با SHA جدید را با وزن انگلیسی cache‌شده می‌سازد. `AUDIT_DIR` روی پیش‌فرض تلاش تازه بماند.
2. بخش **دوم ۴** از همان `prepare` و ledgerهای قبلی می‌خواند و manifestهای این epoch را می‌سازد. نسخهٔ ذخیره‌شده می‌تواند cache کامل MP3 را برای خواندن فراهم کند. اگر cache موجود یا کامل نیست، `USE_SAVED_CLIPS = False` و `ALLOW_RESTORE = True` بگذارید و پس از freeze فقط سلول `restore-clips` بخش ۵ را اجرا کنید تا کلیپ‌های train و validation از آرشیو پین‌شده به cache کاری بازیابی شوند.
3. سلول **۶** یک epoch اجرا می‌کند. مهلت داخلی چهار ساعت برای این مسیر برداشته شده است. در هر ۱۰۰ گام میانگین زمان batch شامل آماده‌سازی ویژگی، forward، backward و optimizer گزارش می‌شود. در گام ۰، گام ۱۰۰، هر ۵۰۰ گام و پایان epoch، validation ثابت و checkpoint کامل همراه با strict reload ثبت می‌شوند. مهلت جداگانهٔ هر validation ۳۰ دقیقه است. محدودیت‌های سشن Kaggle همچنان اعمال می‌شوند.
4. پس از ثبت `first_epoch_complete: true` در `fit/fit.json`، سلول **۷** را اجرا کنید. `bundle/persian-recognizer.pt` وزن منتخب validation با برچسب آزمایشی و `quality_gate=OPEN` است. `bundle/PRIVATE-recovery.tar.gz` شامل آخرین checkpoint کامل، optimizer، وزن منتخب و manifestهاست. `bundle/review.tar.gz` و `bundle/export.json` شواهد ارزیابی و سازگاری انتقال را دارند. خروجی را در نسخهٔ خصوصی ذخیره کنید و نتیجهٔ validation را پیش از تصمیم دربارهٔ epoch بعد بازبینی کنید.

اگر سشن پیش از پایان epoch قطع شد، آخرین `step-*.pt` دارای `checkpoint-*.json` با strict reload موفق را نگه دارید. اگر خروجی ذخیره‌شده read-only است، پوشه‌های `runs/<attempt>/` مربوط به freeze، audit و همهٔ فراخوان‌های fit در این epoch را با حفظ مسیر نسبی به `/kaggle/working/surt-cv27-phase1/runs/` برگردانید. روی همان SHA و `ONE_EPOCH = True` بمانید، برای fit یک `ATTEMPT_OVERRIDE` تازه بگذارید و `AUDIT_DIR`، `FROZEN_DIR` و `RESUME_PT` را به خروجی‌های معتبر epoch اشاره دهید. سلول ۶ همان ترتیب کلیپ و cursor optimizer را ادامه می‌دهد.

## epoch دوم کنترل‌شده

این مسیر از checkpoint `step-007603.pt` اجرای `cv27-p1-first-epoch-01` با SHA پین‌شده در `configs/surt_cv27_phase1/epoch2.json` شروع می‌کند. وزن‌ها، AdamW و وضعیت RNG از همان فایل بازیابی می‌شوند. کد اجرا از SHA پوش‌شدهٔ جدید است و سازگاری ورودی‌ها با اجرای قبلی از طریق SHA checkpoint، freeze، توکنایزر، تنظیمات، Icefall و warm start کنترل می‌شود.

نوت‌بوک ۱۸ جدید را در همان سشن یا یک سشن خصوصی تازه با GPU استفاده کنید. خروجی `cv27-download` را متصل کنید و سلول پیدا کردن آرشیو را اجرا کنید. در سلول تنظیمات این مقادیر را وارد کنید:

```python
PROJECT_SHA = "<full pushed SHA containing the second-epoch support>"
ATTEMPT_OVERRIDE = "cv27-p1-second-epoch-01"
SECOND_EPOCH = True
ONE_EPOCH = False
TECHNICAL_ONE_STEP = False
GATE_JSON = ""
RESUME_PT = ""  # Default resolves to the pinned step-007603.pt
ALLOW_SETUP = True
ALLOW_FIT = True
ALLOW_BUNDLE = True
```

۱. سلول تنظیمات و بخش **۱** را اجرا کنید. مسیرهای `AUDIT_DIR` و `FROZEN_DIR` از اجرای epoch اول گرفته می‌شوند. در سشن فعلی با فایل‌ها و cache موجود، مستقیم به بخش **۶** بروید.

۲. در سشن تازه، بستهٔ خصوصی epoch اول را با Add Input متصل کنید. مسیر فایل `PRIVATE-recovery.tar.gz` را در `RECOVERY` بگذارید، `ALLOW_RESTORE = True` را فعال و سلول تنظیمات را دوباره اجرا کنید. بعد از بخش **۱**، سلول اول بخش **۵** فایل‌ها را در مسیرهای اصلی بازیابی می‌کند. اگر نسخهٔ خصوصی متصل cache دارد، `SAVED_PHASE_DIR` را روی پوشهٔ متصل `surt-cv27-phase1` بگذارید. اگر cache ندارید، `USE_SAVED_CLIPS = False` و سلول دوم بخش **۵** را اجرا کنید تا فقط کلیپ‌های train و validation از آرشیوِ متصل بازیابی شوند. بخش‌های **۲ تا ۴** برای این مسیر لازم نیستند.

۳. بخش **۶** پیش از update اول، گام ۷٬۶۰۳ را روی همان ۲۵۶ کلیپ ثابت validation دوباره ارزیابی می‌کند. validation در گام‌های ۷٬۷۰۳، ۸٬۱۰۳، ۹٬۱۰۳، ۱۰٬۶۰۳، ۱۲٬۱۰۳، ۱۳٬۶۰۳، ۱۵٬۱۰۳ و ۱۵٬۲۰۶ تکرار می‌شود. `fit.json` تعداد متن‌های خالی، توکن‌های خروجی، WER و CER همراه شمار خطا و مرجع، loss، و شاهد بازیابی optimizer را ثبت می‌کند. پایان موفق با `second_epoch_complete: true`، `second_epoch_train_utterances: 30411` و `durable_optimizer_step: 15206` مشخص می‌شود.

نوار بخش **۶** با هر گزارش ۱۰۰ گامی تازه می‌شود. درصد از شروع همان epoch محاسبه می‌شود و زمان باقی‌مانده فقط batchهای آموزش را در نظر می‌گیرد. بعد از ۱۰۰٪، پیام اجرای validation و ذخیرهٔ checkpoint نهایی تا اعلام وضعیت خروج نشان داده می‌شود. نوار در خود سلول ساخته می‌شود و متن اصلی لاگ از مسیر `08-fit.*.log` قابل دریافت است. برای resume با checkpoint موجود، SHA همان اجرا را در تنظیمات نگه دارید.

۴. بخش **۷** گزارش و بستهٔ بازیابی خصوصی می‌سازد. `persian-recognizer.pt` با کمترین WER، سپس CER، از بین checkpointهای آموزش‌دیدهٔ هر دو epoch انتخاب می‌شود. `second_epoch_selected` بهترین گام خود epoch دوم را جداگانه ثبت می‌کند. آخرین checkpoint کامل و optimizer در `PRIVATE-recovery.tar.gz` هستند. برای بازبینی `fit.json` و `export.json` کافی‌اند. مسیر epoch دوم فقط روی validation امتیاز می‌دهد و test در خروجی بازیابی این مسیر هم وارد نمی‌شود.

اگر بخش **۶** قطع شد، `step-*.pt` دارای `checkpoint-*.json` با strict reload موفق و پوشه‌های مرتبط fit را در مسیر نسبی اصلی نگه دارید. با همان SHA و `SECOND_EPOCH = True`، یک `ATTEMPT_OVERRIDE` تازه بگذارید و `RESUME_PT` را روی آخرین checkpoint معتبر epoch دوم تنظیم کنید. هدف همچنان گام ۱۵٬۲۰۶ است.

## ممیزی decoder بعد از یک epoch

برای اجرای `cv27-p1-first-epoch-01`، سلول بخش ۸ نوت‌بوک ۱۸ را پس از بخش ۷ در همان سشن اجرا کنید. در نشست تازه، بخش ۱ را با SHA اصلی آموزش `98499e3fd28ba0a0635a1e316059db998e5eff7b` اجرا کنید. `EPOCH_ROOT` در سلول ممیزی باید مسیر اجرای بازیابی‌شده با پوشه‌های `fit/`، `freeze/` و `audit/` باشد. سلول مسیر کلیپ‌ها را از `CLIPS` تنظیمات می‌گیرد. cache نسخهٔ خصوصی یا کلیپ‌های بازیابی‌شدهٔ validation از همان آرشیو متصل کافی‌اند.

سلول checkpointهای گام صفر، منتخب و آخر را با هش و شناسهٔ اجرای آموزشی کنترل می‌کند. greedy با تنظیمات اصلی روی همان ۲۵۶ کلیپ ثابت اجرا می‌شود. گزارش، خروجی بدون توکن را از متن خالی پس از نرمال‌سازی جدا می‌کند و انتخاب‌های خام blank و unk در فریم‌های greedy، شمار توکن‌ها، و حذف، درج و جایگزینی در سطح واژه و نویسه را ثبت می‌کند. `greedy_matches_fit` تطابق شمار خطاها و اندازهٔ مخرج با گزارش آموزش را نشان می‌دهد. اگر حداقل نیمی از متن‌های یکی از checkpointهای آموزش‌دیده خالی باشد، greedy و modified beam search با پهنای ۴ روی زیرمجموعهٔ مشترک ۳۲ کلیپی مقایسه می‌شوند. مقایسهٔ beam فقط با greedy همان زیرمجموعه معتبر است. این ممیزی فقط inference روی validation انجام می‌دهد.

هر بار پوشه‌ای تازه زیر `/kaggle/working/surt-cv27-phase1/decoder-audits/` ساخته می‌شود. برای بازبینی، `decoder-audit.json` کافی است. فایل‌های `PRIVATE-*.jsonl` شناسه‌های قابل تبدیل به متن دارند و خصوصی می‌مانند. بودجهٔ داخلی حلقه‌های inference برابر ۱۵ دقیقه است.

### مقایسهٔ کلیپ‌های دیده‌شده و validation

در ممیزی `cv27-p1-first-epoch-01.4ALqdk`، گام آخر برای ۲۵۵ از ۲۵۶ کلیپ validation متن خالی داد. برای بررسی رفتار بازشناس روی کلیپ‌هایی که در epoch دیده است، در سلول بخش ۸ مقدار `AUDIT_MODE=train_compare` را بگذارید و فقط همان سلول را اجرا کنید. در همان سشن، مسیر پیش‌فرض `EPOCH_ROOT` و cache موجود کافی‌اند. در نشست تازه از checkout پین‌شده، پوشهٔ اجرای بازیابی‌شده و cache هر دو split استفاده کنید. در صورت نبود cache، مسیر بازیابی بخش ۵ با آرشیو متصل، کلیپ‌های train و validation را بازیابی می‌کند.

این حالت با همان greedy و BPE فارسی، گام صفر و آخر را روی ۳۲ کلیپ ثابت train و همان ۳۲ کلیپ انتخاب‌شدهٔ validation در ممیزی قبلی ارزیابی می‌کند. چهار خط خروجی، تعداد متن‌های خالی، شمار توکن، WER و CER را نشان می‌دهند. فایل `train-validation-audit.json` فقط آمار کلی، هش‌ها و اندیس نمونه‌ها را دارد. این مقایسه تشخیصی است. گزارش آن تعیین می‌کند بررسی بعدی روی یادگیری کلیپ‌های train متمرکز شود یا روی اختلاف رفتار train و validation.

### آزمایش یادگیری روی هشت کلیپ train

در ممیزی `cv27-p1-first-epoch-01.train_compare.jXV9Ye`، checkpoint گام ۷۶۰۳ روی هر ۳۲ کلیپ نمونهٔ train و هر ۳۲ کلیپ نمونهٔ validation متن خالی داشت. در train تمام ۲٬۷۷۷ انتخاب فریم greedy و در validation تمام ۳٬۷۵۹ انتخاب blank بودند. برای بررسی یادگیری روی یک مجموعهٔ کوچک، اجرای مجاز بعدی سلول بخش ۸ با `AUDIT_MODE=small_fit` است.

این حالت از checkpoint گام صفر، همان BPE و loss، همان تنظیمات AdamW و یک optimizer تازه استفاده می‌کند. هشت کلیپ ثابت از manifest فریز‌شدهٔ train با seed اصلی انتخاب می‌شوند. طول آن‌ها ۲ تا ۶ ثانیه و تعداد برچسب‌های BPE آن‌ها ۶ تا ۴۸ است و unk ندارند. آموزش روی همین هشت کلیپ برای حداکثر ۵۰۰ update در batchهای چهار‌کلیپی انجام می‌شود. در گام‌های ۰، ۲۵، ۱۰۰، ۲۵۰ و ۵۰۰، loss آموزش و WER، CER و تعداد خروجی خالی روی همان کلیپ‌ها ثبت می‌شود. گزارش `small-fit-probe.json` تشخیصی است. خروجی وزنی برای انتقال یا ادامهٔ epoch تولید نمی‌شود.

### بررسی غلبهٔ blank پس از epoch دوم

در پایان `cv27-p1-second-epoch-01`، گام ۱۵٬۲۰۶ برای هر ۲۵۶ کلیپ validation متن خالی داد. گام منتخب ۱۳٬۶۰۳ متن خالی روی ۲۵۰ کلیپ و WER برابر ۱۰۰٪ داشت. برای تشخیص، سلول بخش ۸ را در حالت `AUDIT_MODE=blank_penalty` اجرا کنید. در همان سشن epoch دوم کافی است همان سلول را اجرا کنید. در سشن تازه، بخش ۱ باید checkout اجرای epoch دوم با SHA `62ea30a99e621c26b2f73b275207b2b8705ceead` را آماده کند. `EPOCH_ROOT` پوشهٔ اجرای اول شامل audit و freeze و وزن گام ۷٬۶۰۳ است. `EPOCH2_ROOT` پوشهٔ اجرای دوم شامل گزارش fit و checkpointهای منتخب و آخر است.

این حالت inference را روی همان ۳۲ کلیپ نمونهٔ validation قبلی و سه checkpoint انجام می‌دهد. greedy پین‌شده امتیاز blank را به اندازه‌های ثابت ۰، ۰٫۵، ۱، ۲، ۴ و ۸ کم می‌کند. مقدار صفر کنترل است. برای مسیر بدون جریمه، شمار فریم‌هایی که فاصلهٔ امتیاز blank از بهترین قطعهٔ متنی از هر آستانه بیشتر است ثبت می‌شود. در همهٔ حالت‌ها تعداد متن خالی، توکن، تطابق کامل و شمار خطاهای WER/CER گزارش می‌شود. فایل `blank-penalty-audit.json` آمار کلی را دارد. این مقایسه فقط برای تشخیص روی validation است.

## مقایسهٔ مقداردهی اولیهٔ blank

در ممیزی `cv27-p1-second-epoch-01.blank_penalty.Spq4Ig` کم‌کردن امتیاز blank تعداد خروجی‌های خالی را کاهش داد، اما روی ۳۲ کلیپ نمونه هیچ حالت WER زیر ۱۰۰٪ نداشت. بخش ۹ نوت‌بوک، اثر سطر blank منتقل‌شده در مرحلهٔ آموزش را جداگانه بررسی می‌کند.

1. در سشن GPU موجود از سلول آمادهٔ کپی استفاده کنید. این نسخه اسکریپت و تنظیمات probe را در خود سلول دارد و از checkout پین‌شدهٔ `62ea30a99e621c26b2f73b275207b2b8705ceead` برای منطق آموزش استفاده می‌کند. نسخهٔ داخل نوت‌بوک این دو فایل را از checkout جداگانهٔ کد probe می‌خواند. برای ساخت آن checkout، ابتدا SHA کامل کامیت حاوی دو فایل probe را در تنظیمات وارد کنید و سپس بخش ۱ را اجرا کنید. warm start و freeze اجرای اول و cache اصلی train و validation لازم‌اند. برای سشن تازه از بازیابی بخش ۵ استفاده کنید.
2. اجرای A وزن اولیهٔ ممیزی‌شده را بارگذاری می‌کند. اجرای B از همان وزن شروع می‌کند و فقط سطر blank در وزن و bias خروجی joiner و projectionهای سادهٔ AM/LM را از مدل تازه می‌گیرد. ثابت ماندنِ سایر سطرها و تانسورها قبل از آموزش کنترل می‌شود. وزن‌های encoder و predictor در شروع یکسان‌اند و در هر دو اجرا طبق تنظیمات اصلی آموزش می‌بینند.
3. هر اجرا optimizer تازه و همان seed، ترتیب batch، loss و نرخ یادگیری را دارد. سقف هر اجرا ۲٬۰۰۰ گام و بودجهٔ داخلی مجموع ۴۰ دقیقه است. ارزیابی گام‌های ۰، ۵۰۰، ۱٬۰۰۰ و ۲٬۰۰۰ از همان ۲۵۶ کلیپ ثابت validation استفاده می‌کند. گزارش‌ها زیر `/kaggle/working/surt-cv27-phase1/vocab-probes/` ذخیره می‌شوند. `blank-init-ab.json` فقط پس از تکمیل هر دو اجرا و مقایسهٔ هش توالی batchها نوشته می‌شود. این آزمون خروجی وزن تحویلی تولید نمی‌کند.
4. کاهش متن خالی همراه با کاهش خطای رونویسی در گام‌های یکسان، شاهدی برای اثر این مقداردهی اولیه است. اگر فقط تعداد توکن بالا رفت یا الگو ناپایدار بود، نتیجهٔ این مقایسه برای انتخاب وزن کافی نیست. مقداردهی مجدد کامل predictor یا تغییر warmup را در اجرای مستقل بررسی کنید.

## مقایسهٔ warmup ضرایب loss

در اجرای `blank-init-ab.0sz9zm`، تغییر سطر blank در گام ۲٬۰۰۰ فقط سه خروجی خالی کمتر و دو خطای نویسه کمتر داشت. WER هر دو اجرا ۱۰۰٪ بود. برای آزمودن نقش warmup، سلول مستقل `18_cv27_loss_warmup_ab_cell.txt` را در همان سشن GPU اجرا کنید. کد و پیکربندی سلول در `scripts/surt_cv27_phase1/loss_warmup_probe.py` و `configs/surt_cv27_phase1/loss_warmup_probe.json` هستند. سلول از checkout موجود با SHA `62ea30a99e621c26b2f73b275207b2b8705ceead`، warm start و freeze اجرای اول و cache قبلی استفاده می‌کند.

- **A:** ضرایب آموزش ثابت‌اند. وزن `simple` برابر ۰٫۵ و وزن `pruned` برابر ۱ است.
- **B:** همان وزن اولیهٔ A، با ضرایب خطی recipe پین‌شده در ۲٬۰۰۰ گام اول. وزن `simple` از ۱ به ۰٫۵ می‌رسد و وزن `pruned` از ۰٫۱ به ۱. سپس هر دو ضریب ثابت می‌شوند.

هر اجرا ۲٬۵۰۰ گام و ۱۰٬۰۰۰ کلیپ train دارد. هر دو از optimizer تازه با همان نرخ یادگیری، seed و ترتیب batch استفاده می‌کنند. در گام‌های ۰، ۱۰۰، ۵۰۰، ۱٬۰۰۰، ۲٬۰۰۰ و ۲٬۵۰۰، همان ۲۵۶ کلیپ ثابت validation با decoder و ضرایب loss ارزیابی ثابت امتیاز می‌گیرند. معیار مقایسه تعداد متن خالی، WER و CER است. lossهای آموزشِ وزن‌دار بین دو حالت در دورهٔ warmup مستقیماً قابل مقایسه نیستند. خروجی نهایی `loss-warmup-ab.json` پس از تکمیل هر دو اجرا و کنترل هش ترتیب batchها، زیر `/kaggle/working/surt-cv27-phase1/loss-probes/` نوشته می‌شود. سقف داخلی زمان مجموع دو اجرا ۴۰ دقیقه است. این آزمون برای تشخیص است و وزن تحویلی تولید نمی‌کند.

## مقایسهٔ warmup نرخ یادگیری

در اجرای `loss-warmup-ab.4KyZOx`، تغییر تدریجی ضرایب loss از گام ۱۰۰ تا ۲٬۵۰۰ اثری روی خروجی خالی، WER یا CER نداشت. آزمایش بعدی فقط نرخ یادگیری را تغییر می‌دهد. سلول مستقل `18_cv27_lr_warmup_ab_cell.txt` را در همان سشن GPU اجرا کنید. کد و پیکربندی آن در `scripts/surt_cv27_phase1/lr_warmup_probe.py` و `configs/surt_cv27_phase1/lr_warmup_probe.json` هستند و داخل سلول هم تعبیه شده‌اند. سلول از checkout موجود با SHA `62ea30a99e621c26b2f73b275207b2b8705ceead`، warm start و freeze اجرای اول و cache قبلی استفاده می‌کند.

- **A:** نرخ ثابت `1e-4` از اولین update.
- **B:** نرخ `1e-5` در اولین update و افزایش خطی تا `1e-4` در گام ۵۰۰. نرخ سپس ثابت می‌ماند.

هر اجرا ۲٬۵۰۰ گام دارد و از همان وزن اولیه، ضرایب ثابت loss، AdamW تازه، seed و ترتیب batch استفاده می‌کند. در گام‌های ۰، ۲۵، ۵۰، ۱۰۰، ۵۰۰، ۱٬۰۰۰ و ۲٬۵۰۰، همان ۲۵۶ کلیپ ثابت validation با decoder و scorer یکسان بررسی می‌شوند. در خروجی هر ارزیابی، نرخ یادگیری، تعداد متن خالی و WER/CER ثبت می‌شوند. گزارش `lr-warmup-ab.json` پس از تکمیل هر دو اجرا و کنترل هش ترتیب batchها، زیر `/kaggle/working/surt-cv27-phase1/lr-probes/` نوشته می‌شود. سقف داخلی زمان مجموع اجراها ۴۰ دقیقه است. اگر افت خروجی فقط دیرتر رخ دهد، این آزمایش بهبود پایدار رونویسی را نشان نمی‌دهد.

## ممیزی BPE و طول خروجی encoder

در اجرای `lr-warmup-ab.HnCayT`، warmup نرخ یادگیری افت خروجی را به تأخیر انداخت. هر دو اجرا از گام ۱۰۰ تا ۲٬۵۰۰ روی همان ۲۵۶ کلیپ validation متن خالی و WER/CER صددرصد داشتند. برای بررسی مسیر مرجع و فریم، سلول مستقل `18_cv27_bpe_frame_audit_cell.txt` را در همان سشن GPU اجرا کنید. کد و پیکربندی آن در `scripts/surt_cv27_phase1/bpe_frame_audit.py` و `configs/surt_cv27_phase1/bpe_frame_audit.json` هستند و داخل سلول هم تعبیه شده‌اند.

1. در تمام ردیف‌های train و validation فریز‌شده، هش توکنایزر کنترل می‌شود و متن اصلی دقیقاً با همان نرمال‌سازی و BPE زمان آماده‌سازی دوباره encode می‌شود. گزارش، اختلاف شناسه‌ها و مرجع، شناسه‌های نامعتبر یا رزروشده، نرخ unk و اختلاف متن پس از decode در ردیف‌های بدون unk را می‌شمارد.
2. برای همان ۲۵۶ کلیپ validation و ۱۲۸ کلیپ train، ابتدا فریم‌های واقعی log-Mel و سپس فریم‌های واقعی encoder قبل از padding اندازه‌گیری می‌شوند. نمونهٔ train شامل ۶۴ کلیپ انتخاب‌شده با seed و ۶۴ کلیپ با بیشترین تراکم تخمینی توکن است. برای train، مسیر batch و محاسبهٔ دو loss با گرادیان غیرفعال بررسی می‌شود. مقایسهٔ طول خروجی با فرمول subsampling سورس پین‌شده، خروجی غیرمتناهی، خطاهای batch و نسبت تعداد قطعهٔ BPE به فریم را گزارش می‌کنیم. عبور از ظرفیت یک توکن در فریم فقط محدودیت greedy فعلی است.
3. فایل `bpe-frame-audit.json` آمار کلی را دارد و زیر `/kaggle/working/surt-cv27-phase1/bpe-frame-audits/` ذخیره می‌شود. فایل‌های `PRIVATE-*.jsonl` برای تطبیق دستی، متن مرجع و شناسه‌های توکن یا جزئیات خطا را نگه می‌دارند. این ممیزی از همان warm start استفاده می‌کند و مرحلهٔ optimizer ندارد. test محفوظ می‌ماند.

## امتیاز توکن بعدی با پیشوند مرجع

در ممیزی `bpe-frame-audit.MVoEMs`، برچسب‌های هر ۳۰٬۴۱۱ کلیپ train و ۲۵۶ کلیپ validation با encode مجدد برابر بودند. در ۱۲۸ نمونهٔ train و همۀ ۲۵۶ نمونهٔ validation، فرمول طول encoder و ظرفیت فعلی greedy سازگار بودند. این ممیزی سازگاری ورودی و طول را پوشش داد. برای بررسی امتیاز توکن صحیح در خروجی مدل، سلول مستقل `18_cv27_reference_prefix_audit_cell.txt` را در همان سشن GPU اجرا کنید. کد و سیاست در `scripts/surt_cv27_phase1/reference_prefix_audit.py` و `configs/surt_cv27_phase1/reference_prefix_audit.json` هستند و داخل سلول هم تعبیه شده‌اند.

سلول checkpointهای گام صفر، پایان epoch اول، منتخب epoch دوم و پایان epoch دوم را از مسیرهای قبلی می‌خواند. همان ۳۲ کلیپ نمونهٔ validation انتخاب می‌شوند و اگر مرجع کلیپی unk یا شناسهٔ غیرمتنی داشته باشد، آن کلیپ از هر چهار مقایسه حذف و شمارش می‌شود. در امتیازدهی مرجع، predictor توکن‌های درست قبلی را می‌بیند و یک هم‌ترازی Viterbi با حداکثر یک توکن مرجع در هر فریم، فریم مربوط به هر توکن را انتخاب می‌کند. در فریم‌های انتخاب‌شده، رتبهٔ توکن صحیح میان قطعه‌های متنی و برتری امتیاز آن بر blank اندازه‌گیری می‌شود. این هم‌ترازی مرجع‌محور یک ممیزی تشخیصی است. greedy عادی جداگانه روی همان کلیپ‌ها اجرا می‌شود.

اگر توکن درست بین گزینه‌های متنی رتبهٔ خوبی دارد ولی بیشتر اوقات به blank می‌بازد، غلبهٔ blank حتی پس از دادن پیشوند درست پابرجاست. اگر رتبهٔ توکن درست میان گزینه‌های متنی هم پایین باشد، مسیر پیش‌بینی توکن فارسی به بررسی بیشتری نیاز دارد. افزایش رتبهٔ مرجع با بهبود نداشتن greedy، توجه را به نحوهٔ صدور توکن و اثر پیشوند تولیدشده معطوف می‌کند. خروجی `reference-prefix-audit.json` فقط آمار کلی دارد. فایل‌های `PRIVATE-reference-prefix-*.jsonl` متن مرجع و رونویسی greedy را برای مرور دستی نگه می‌دارند. این سلول optimizer ندارد و test محفوظ می‌ماند.

## مقایسهٔ مقداردهی اولیهٔ Predictor روی هشت کلیپ

در سشن فعال GPU، سلول مستقل `18_cv27_predictor_init_ab_cell.txt` را با مسیر رسید همان هشت کلیپ تأییدشده اجرا کنید. سلول کد و policy را همراه خود دارد و از checkout پین‌شدهٔ `62ea30a99e621c26b2f73b275207b2b8705ceead` استفاده می‌کند. مسیر رسید در متغیر `RECEIPT` است و محتوایش باید با هش ثبت‌شده در policy منطبق باشد.

هر دو شاخه از warm start گام صفر شروع می‌کنند. شاخهٔ A از Predictor فعلی استفاده می‌کند. در شاخهٔ B، embedding و کانولوشن Predictor با سازندهٔ Icefall مقداردهی اولیه می‌شوند. سلول برابری سایر تانسورهای اولیه را با warm start بررسی می‌کند. هر شاخه ۲٬۰۰۰ گام با سقف ۱۶ ثانیه صوت در هر batch و مهلت ۳۰ دقیقه دارد. کنترل ترتیب batch و نرخ یادگیری در هر نقطهٔ ارزیابی انجام می‌شود.

برای مرور، فایل `predictor-init-ab.json` را از مسیری که سلول چاپ می‌کند بردارید. گزارش تعداد جمله‌های دقیق، متن‌های خالی، WER و CER و شمارهٔ بهترین گام هر شاخه را دارد. پوشه‌های `A` و `B` شامل وزن بهترین گام و checkpoint پایانی با state آموزش هستند. هر دو بارگذاری strict مدل دارند. فایل‌های `PRIVATE-*` در محیط خصوصی نگهداری می‌شوند. معیار عبور، تطابق دقیق هر هشت جمله با greedy در یکی از نقاط گزارش است. تصمیم اجرای محدود روی train و validation ثابت پس از مرور نتیجه گرفته می‌شود.

اگر A کامل شده و B در بررسی عددی متوقف شده است، در `REUSE_A` مسیر پوشهٔ اجرای قبلی را بگذارید. سلول policy، محیط، هش ورودی‌ها و checkpointهای A را بررسی می‌کند و B را از گام صفر شروع می‌کند. برای اجرای هر دو شاخه، `REUSE_A=""` بگذارید. در توقف عددی، گزارش `predictor-init-ab.json` با وضعیت `incomplete` و جزئیات گام و گرادیان نوشته می‌شود و کد خروج سلول ۲ است.

در اجرای `ab.cNGCIz`، گزارش B توقف پیش از update گام ۸ را با گرادیان‌های NaN در Predictor، Encoder و projectionهای loss ساده ثبت کرد. سلول مستقل `18_cv27_predictor_scale_ac_cell.txt` گزینهٔ C را با همان seed و همان recipe اجرا می‌کند. سازندهٔ Icefall جهت تصادفی وزن‌های Predictor را می‌سازد و RMS هر ردیف embedding و هر کانال خروجی کانولوشن با warm start هم‌مقیاس می‌شود. `predictor-scale-ac.json` نتیجهٔ مقایسه با A را ثبت می‌کند. گزارش شکست B در همان پوشهٔ اجرای B باقی می‌ماند.

سلول مستقل `18_cv27_predictor_c_resume_cell.txt` اجرای C را از checkpoint کامل `ac.OdikDQ/C/PRIVATE-step-002000.pt` تا گام ۳٬۰۰۰ ادامه می‌دهد. بازیابی ScaledAdam، Eden، RNG پایتون و Torch، ترتیب batch و بازسازی شمارندهٔ Zipformer پیش از ادامه بررسی می‌شوند. greedy در گام ۲٬۰۰۰ دوباره اجرا می‌شود و سپس در گام‌های ۲٬۲۵۰، ۲٬۵۰۰، ۲٬۷۵۰ و ۳٬۰۰۰ امتیاز می‌گیرد. برای مرور فقط `predictor-c-resume.json` را بردارید. بهترین وزن با احتساب baseline گام ۲٬۰۰۰ انتخاب و جداگانه ذخیره می‌شود.

سلول مستقل `18_cv27_predictor_c_decoder_audit_cell.txt` از وزن گام ۳٬۰۰۰ در `c-resume.IkSUKE` برای مقایسهٔ greedy و modified beam search با پهنای ۴ استفاده می‌کند. ابتدا تطابق شمار خطاها و توکن‌های greedy با گزارش ذخیره‌شده بررسی می‌شود. در `predictor-c-decoder-audit.json` شمار خطا و مرجع، جمله‌های دقیق و شمارهٔ موارد بهبودیافته یا بدترشده ثبت می‌شوند. مرجع و رونویسی هر دو روش در `PRIVATE-decoder-comparison.jsonl` برای مرور در محیط خصوصی نگه داشته می‌شوند.

## پایلوت مقداردهی C روی ۴٬۰۰۰ کلیپ train

کنترل هشت کلیپی در گام ۳٬۰۰۰ به ۶ جملهٔ دقیق رسید. با تأیید کاربر، معیار تصمیم این پایلوت کیفیت روی validation فریزشده است. سلول مستقل `18_cv27_predictor_c_pilot_cell.txt` با checkout موجود، cache خصوصی، و پوشه‌های `audit` و `freeze` اجرای `cv27-p1-first-epoch-01` کار می‌کند. از warm start فارسی با مقداردهی هم‌مقیاس C و optimizer تازه شروع می‌شود.

سلول از میان کلیپ‌های train با مدت حداکثر ۱۶ ثانیه، ابتدا با ترتیب هش پین‌شده از هر گوینده یک کلیپ انتخاب می‌کند و سپس مجموعه را به ۴٬۰۰۰ می‌رساند. هر دور همهٔ این کلیپ‌ها را یک بار می‌بیند. بودجه سه دور و ۴۵ دقیقه برای یک فراخوان است. greedy و loss ثابت روی همان ۲۵۶ کلیپ validation، پیش از update اول و بعد از هر دور کامل، با شمار خطا و مرجع ثبت می‌شوند. وزن با کمترین WER، سپس CER، سپس شمار خروجی خالی و گام زودتر انتخاب می‌شود. کاهش شمار خطای کلمه و نویسه نسبت به گام صفر، WER کمتر از ۱۰۰٪ و وجود خروجی غیرخالی به‌عنوان شاهد قابل مرور ثبت می‌شوند. تصمیم پذیرش کیفیت به بازبینی گزارش و محدودیت‌های داده وابسته است.

پس از اجرا فقط `predictor-c-pilot.json` را برای مرور بفرستید. `PRIVATE-recovery.tar.gz` شامل آخرین checkpoint کامل، checkpoint منتخب، توکنایزر، manifest زیرمجموعه و validation و ارجاع‌های ورودی است. برای ادامهٔ همین پایلوت در سشن فعال، `RESUME_DIR` را روی پوشهٔ اجرای قبلی بگذارید. در سشن تازه، محیط پین‌شده و پوشه‌های اصلی audit و freeze و cache خصوصی را وصل یا بازیابی کنید، بستهٔ خصوصی را در مسیر تازه باز کنید و `RESUME_DIR` را به آن پوشه بدهید. ادامه از آخرین دور کامل آغاز می‌شود. هر بار خروجی در پوشهٔ تازه نوشته می‌شود.

اجرای `pilot.mMqiYD` پس از ۴۲ update در backward گام ۴۳ متوقف شد. Encoder گرادیان‌های NaN داشت و گرادیان‌های وزن و بایاس `simple_am_proj` شامل Inf بودند. برای تکرار کنترل‌شده از گام صفر، سلول `18_cv27_predictor_c_pilot_lr_retry_cell.txt` نرخ پایهٔ ScaledAdam را از `0.05` به `0.005` کاهش می‌دهد و هش زیرمجموعهٔ قبلی را بررسی می‌کند. در توقف عددی دوباره، بازهٔ مقادیر خروجی projectionهای loss ساده، گرادیان آن خروجی‌ها و طول‌های batch در گزارش ثبت می‌شوند. برای بازیابی checkpoint همین نسخه، `RESUME_DIR` را در سلول تکرار با نرخ پایین تنظیم کنید تا تنظیم optimizer حفظ شود.

تکرار `pilot-lr005.WlQKIj` در ۴٬۴۱۲ گام و پس از سه دور کامل شد. روی validation، در دو دور اول هر ۲۵۶ خروجی خالی بود. خروجی دور سوم برای هر کلیپ دقیقاً یک توکن داشت و WER برابر ۱٬۵۵۷/۱٬۵۷۷ و CER برابر ۵٬۸۷۸/۶٬۲۷۱ بود. فایل `PRIVATE-recovery.tar.gz` این اجرا را در نسخهٔ خصوصی ذخیره کنید و cache صوت یا ورودی خصوصی آرشیو CV27 را برای سشن بعد در دسترس نگه دارید.

سلول `18_cv27_pilot_output_audit_cell.txt` checkpoint گام ۴٬۴۱۲ را روی همان ۲۵۶ کلیپ validation و یک نمونهٔ ثابت ۱۲۸ کلیپی از train می‌سنجد. در سشن تازه خروجی خصوصی پایلوت و آرشیو CV27 را با Add Input متصل کنید. در تنظیمات نوت‌بوک ۱۸ مقدار `PROJECT_SHA` را `62ea30a99e621c26b2f73b275207b2b8705ceead` و `ALLOW_SETUP` را `True` بگذارید و بخش ۱ را اجرا کنید. در سلول ممیزی می‌توانید `PILOT_INPUT` را روی مسیر بستهٔ بازیابیِ متصل بگذارید. وقتی بستهٔ `pilot-lr005.WlQKIj` در مسیرهای ورودی یکتا باشد، سلول آن را خودکار پیدا می‌کند. اگر cache ناقص باشد، سلول فقط کلیپ‌های لازم را از آرشیو متصل در مسیر کاری همان اجرا بازیابی می‌کند. گزارش `predictor-c-pilot-output-audit.json` طول و تنوع خروجی، سهم رایج‌ترین خروجی و WER/CER هر split را ثبت می‌کند.

## بررسی خروجی ثابت و آزمایش مستقل CTC

در ممیزی گام ۴٬۴۱۲، هر ۱۲۸ کلیپ نمونهٔ train و هر ۲۵۶ کلیپ validation با greedy به یک شناسهٔ یکسان رسیدند. هیچ جمله‌ای دقیق نبود. خطای validation برابر ۱٬۵۵۷ از ۱٬۵۷۷ واژه و ۵٬۸۷۸ از ۶٬۲۷۱ نویسه بود. گزارش `predictor-c-pilot-output-audit.json` با SHA-256 برابر `e6103c68bf6567c3e9eda9dda3f78f1ec08a92bb103749d2801a215ef9e7b403` شمار خطاهای قبلی را بازتولید کرد. در [greedy پین‌شده](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/librispeech/ASR/pruned_transducer_stateless2/beam_search.py#L592-L658) سقف یک نماد برای هر فریم است و حلقه پس از صدور نماد ادامه دارد.

[مقاله، بخش‌های V-C و VI-C](https://arxiv.org/pdf/2306.10559) پیش‌آموزش تک‌گویندهٔ Transducer روی LibriSpeech و نقش کمکی CTC در SURT را شرح می‌دهد. [آموزش تک‌گویندهٔ Icefall](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/librispeech/ASR/pruned_transducer_stateless7_streaming/train.py#L684-L718) دو loss ساده و pruned دارد. در [مدل کامل](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/libricss/SURT/dprnn_zipformer/model.py#L87-L116) خروجی CTC بعد از لایهٔ مشترک اختیاری محاسبه می‌شود. در این کنترل تشخیصی، همان سازندهٔ Base سر CTC تازه با dropout برابر ۰٫۱ و نگاشت ۲۵۶ به ۵۰۰ می‌سازد. آن را مستقیم به Encoder تک‌گوینده وصل می‌کنیم. تنها همین دو بخش با [CTC پایتورچ](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html) آموزش می‌بینند. هدف این تغییر تشخیص امکان یادگیری از صوت بدون Predictor و Joiner است. این مرحله تکرار عینی آزمایش مقاله محسوب نمی‌شود.

در [دستور رسمی پیش‌آموزش Base](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/libricss/SURT/README.md) ابعاد بازشناس با تنظیمات این پروژه منطبق‌اند. دستور اصلی ۱۰ دور، چهار GPU، FP16، `--max-duration 800` و MUSAN دارد. پایلوت فارسی روی یک GPU با FP32، حداکثر ۱۶ ثانیه و بدون augmentation اجرا شد. وزن تک‌گویندهٔ پیش از آموزش مخلوط‌ها با نام [exp/zipformer_base.pt](https://huggingface.co/desh2608/icefall-surt-libricss-dprnn-zipformer/tree/5413ea7aac8d667d36127260ce5fa54253d74270/exp) در فهرست همان revision موجود است. در این کنترل برای مقایسه با پایلوت، Encoder از همان `exp/surt_base/pretrained.pt` پس از آموزش روی مخلوط‌ها می‌آید. فقط فهرست فایل‌های مدل بررسی شد. بررسی مستقل هش، کلیدها و سازگاری وزن تک‌گوینده پیش از هر مقایسه با آن لازم است.

### اجرای مستقل در Kaggle

۱. در سشن ممیزی موفق، سلول `outputs/18_cv27_ctc_control_cell.txt` را در یک Code cell تازه بگذارید. برای تولید دوبارهٔ متن سلول از سورس، دستور زیر فقط فایل‌ها را در قالب سلول قرار می‌دهد.

```bash
python3 scripts/surt_cv27_phase1/make_ctc_cell.py > outputs/18_cv27_ctc_control_cell.txt
```

۲. در سشن تازه، آرشیو خصوصی CV27، خروجی پایلوت و وزن اولیه را با Add Input متصل کنید. روی GPU، سلول یافتن آرشیو، تنظیمات با `PROJECT_SHA="62ea30a99e621c26b2f73b275207b2b8705ceead"` و `ALLOW_SETUP=True`، و سپس بخش ۱ را اجرا کنید. در صورت وجود cache خصوصی، `SAVED_PHASE_DIR` را به ریشهٔ ذخیره‌شدهٔ `surt-cv27-phase1` بدهید. سلول مستقل می‌تواند کلیپ‌های مفقود را از آرشیو متصل بازیابی کند. اجرای دوبارهٔ بخش‌های ۲ تا ۸ یا تغییر SHA لازم نیست.

۳. در حالت معمول هر سه متغیر ابتدای سلول را خالی بگذارید. در صورت یافتن چند نسخه از پایلوت، `PILOT_INPUT` را به فایل `pilot-lr005.WlQKIj/PRIVATE-recovery.tar.gz` بدهید. این بستهٔ پایلوت شامل وزن اولیه نیست. در صورت نیاز `START_INPUT` را به `runs/cv27-p1-first-epoch-01/audit/warm-start.pt`، فایل `bundle/PRIVATE-recovery.tar.gz` همان epoch اول، یا `cache/english-surt-base.pt` اصلی بدهید. تمام تانسورهای Encoder در warm start مستقیماً از همین Base آمده‌اند. سلول فقط منبع دارای هش معتبر را می‌پذیرد و منشأ انتخاب‌شده را ثبت می‌کند. هیچ وزن یا پیکره‌ای دانلود نمی‌شود.

۴. در یک اجرای تازه ابتدا روی validation مسیر greedy پایلوت قبلی ثبت می‌شود. هر تصمیم Joiner با شناسه و زمان‌های greedy تطبیق داده می‌شود. سپس آموزش CTC از Encoder اولیه، با سر تازه، همان BPE، ScaledAdam با نرخ پایهٔ `0.005` و Eden، seed برابر `20261209`، FP32 و سقف ۱۶ ثانیه صوت در هر batch آغاز می‌شود. سه دور روی همان ۴٬۰۰۰ کلیپ train برنامه‌ریزی شده است. گام‌ها و هش ترتیب batchها در پایان هر دور با پایلوت کنترل می‌شوند. سقف محاسبه ۴۵ دقیقه پس از آماده‌سازی ورودی‌هاست. پیش از ذخیرهٔ checkpoint باید دست‌کم ۲ GiB فضای آزاد باشد. test خوانده یا امتیازدهی نمی‌شود. محدودیت‌های سابقهٔ داده و وضعیت OPEN پابرجاست.

۵. برای مرور فقط `ctc-control.json` را از پوشهٔ یکتای `ctc-controls/control.*` بردارید. مسیر و کد خروج در پایان چاپ می‌شود. `PRIVATE-validation-pass-03.jsonl` نمونه‌های مرجع و فرضیه را برای بررسی خصوصی دارد. `PRIVATE-ctc-recovery.tar.gz` شامل بهترین و آخرین checkpoint کامل، optimizer، scheduler، توکنایزر، manifestها و سورس است. `PRIVATE-encoder.pt` فقط وزن Encoder منتخب با کمترین WER، سپس CER، خروجی خالی و گام زودتر را دارد. انتخاب بهترین گام خودبه‌خود به معنی تأیید کیفیت نیست. برای ادامهٔ اجرای نیمه‌کاره پس از دست‌کم یک دور کامل، `RESUME_DIR` را به پوشهٔ قبلی یا پوشهٔ بازشدهٔ بستهٔ خصوصی CTC بدهید. پایلوت اصلی و صوت همچنان باید در دسترس باشند. هر دور با seed مختص همان دور از مرز checkpoint کامل آغاز می‌شود.

در اجرای `control.YaSgGw` مقایسهٔ خروجی زمان‌دار پیش از اولین update متوقف شد. [نسخهٔ پین‌شدهٔ greedy](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/librispeech/ASR/pruned_transducer_stateless2/beam_search.py#L650-L656) حتی برای یک صوت، توکن‌ها و زمان‌ها را داخل یک فهرست بیرونی برمی‌گرداند. سلول اصلاح‌شده پس از کنترل اندازهٔ batch، `hyps[0]` و `timestamps[0]` را با تصمیم‌های Joiner مقایسه می‌کند. در همان سشن کافی است متن کامل سلول مستقل را جایگزین کنید و با `RESUME_DIR=""` اجرا کنید. خروجی قبلی حفظ می‌شود.

### خواندن شواهد

در گام صفر و انتهای هر دور، نمونهٔ ثابت ۱۲۸ تایی از train و همان ۲۵۶ کلیپ validation مستقل از هم امتیاز می‌گیرند. برای هر جفت با مدت نزدیک، مجموع loss دو اتصال درست را با مجموع loss پس از تعویض دو مرجع مقایسه می‌کنیم. جفت دارای برچسب یکسان یا طول غیرقابل هم‌ترازی از همین مقایسه کنار می‌رود. هیچ برچسب جابه‌جاشده‌ای وارد آموزش نمی‌شود. در `pruned_rnnt_reference_pairs` و `ctc_reference_pairs`، `correct_lower` تعداد جفت‌هایی است که مدل مرجع درست را ترجیح داده است. مقدار مطلق loss بین دو روش قابل قیاس نیست. `greedy_character_error_advantage` مثبت یعنی متن‌های واقعیِ خروجی با مرجع درست خطای نویسهٔ کمتری دارند. این مقایسه تشخیصی است و طول صوت یا متن هنوز می‌تواند اثر بگذارد.

برای پیشنهاد انتقال Encoder به اجرای جدید RNN-T، به تنوع خروجی، ترجیح مرجع درست و کاهش خطای واژه و نویسه روی validation در مقایسه با گام صفر و خروجی ثابت قبلی توجه کنید. بهبود محدود به train یا افت loss با خروجی ثابت، برای انتقال کافی نیست. شکست این بودجهٔ محدود به‌تنهایی ناتوانی Encoder را اثبات نمی‌کند. پیش از آموزش بیشتر، نتیجه و نمونه‌های خصوصی بازبینی شوند.

### مقایسه با Encoder تک‌گوینده

[بازبینی اجرای control.0fTova](experiments/surt_cv27_ctc_control_2026-12-17.md) کاهش خطای نویسه و ترجیح مرجع درست در ۱۲۰ جفت از ۱۲۸ جفت validation را نشان می‌دهد. خطای واژه هنوز ۹۷٫۹۱٪ است. برای جداکردن اثر نقطهٔ شروع، این بار تنها Encoder را از [وزن رسمی LibriSpeech](https://huggingface.co/desh2608/icefall-surt-libricss-dprnn-zipformer/blob/5413ea7aac8d667d36127260ce5fa54253d74270/exp/zipformer_base.pt) می‌گیریم. [رسپی Icefall](https://github.com/k2-fsa/icefall/blob/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/libricss/SURT/README.md) این وزن را پیش از آموزش مخلوط‌ها می‌سازد. این مقایسه به خودی خود اثر تغییر وزن بر RNN-T را اندازه نمی‌گیرد.

۱. نسخهٔ خصوصی خروجی قبلی را حفظ کنید. در همان سشن GPU، متن `outputs/18_cv27_ctc_zipformer_cell.txt` را در یک سلول جدید بگذارید. برای تولید متن از سورس، فرمان محلی `python3 scripts/surt_cv27_phase1/make_ctc_cell.py --zipformer > outputs/18_cv27_ctc_zipformer_cell.txt` در ریشهٔ مخزن کافی است. در سشن تازه، ورودی CV27 و خروجی پایلوت `pilot-lr005.WlQKIj` را متصل کنید و مانند کنترل قبلی سلول آرشیو، تنظیمات و بخش ۱ را با همان SHA اجرا کنید.

۲. در اجرای اول `PILOT_INPUT=""`، `ZIPFORMER_INPUT=""` و `RESUME_DIR=""` باقی بمانند. اگر پایلوت خودکار پیدا نشد، مسیر `pilot-lr005.WlQKIj/PRIVATE-recovery.tar.gz` را به `PILOT_INPUT` بدهید. سلول manifestهای قبلی را می‌خواند. در نبود cache یا ورودی متصل، اینترنت Kaggle برای دریافت ۳۳۱٬۶۲۰٬۸۹۱ بایت وزن عمومی لازم است. می‌توان مسیر فایل از قبل متصل‌شده را مستقیماً به `ZIPFORMER_INPUT` داد. دریافت مجدد پیکره انجام نمی‌شود.

۳. [پین وزن و اعداد اجرای مرجع](../configs/surt_cv27_phase1/ctc_zipformer.json) از فهرست LFS همان revision و گزارش دریافتی تهیه شده‌اند. SHA-256 مورد انتظار `4ed42fcc452e23d0ebbf0592de511dadac56283e5dd7eb247d9e662e0943b2d7` است. فقط `model.encoder.*` از دیکشنری `model` با تطبیق دقیق ۴۵۵ تانسور منتقل می‌شود. در صورت یکدست بودن پیشوند DDP، `module.` حذف می‌شود. در صورت اختلاف شکل، نوع یا کلید، فایل `zipformer-import.json` را با لاگ بررسی کنید. وزن جایگزین خودکار وجود ندارد.

۴. سر CTC تازه، BPE فارسی و الگوریتم امتیازدهی حفظ می‌شوند. آموزش از گام صفر است. سه دور، سقف محاسباتی ۴۵ دقیقه پس از آماده‌سازی، seed، ترتیب batch، نرخ یادگیری و داده با کنترل قبلی یکسان‌اند. ممیزی مسیر RNN-T قبلی تکرار نمی‌شود. نتیجه در `ctc-controls/zipformer.*/ctc-zipformer.json` است. مقایسه در گام‌های متناظر و میان دو checkpoint منتخب ثبت می‌شود. در فیلدهای `*_reduction` مقدار مثبت یعنی خطا یا تکرار کمتر از مرجع. خروجی‌های `PRIVATE-*` و نسخهٔ قبلی را خصوصی نگه دارید. برای ادامهٔ تلاش نیمه‌کاره، فقط از `RESUME_DIR` متعلق به همین اجرای Zipformer پس از یک دور کامل استفاده کنید.

### ادامهٔ CTC با وزن منتخب تا پایان دور ششم

در بازبینی ۲۰۲۶-۱۲-۱۷، اجرای `zipformer.mo8xkW` از `exp/zipformer_base.pt` هر ۴۵۵ تانسور Encoder را مطابق قرارداد بارگذاری کرد. هر دو اجرای CTC روی ۴٬۰۰۰ کلیپ و با seed، ترتیب batch، نرخ‌های پایان دور، نرم‌افزار، توکنایزر و validation یکسان پیش رفتند. هر دو گام ۴٬۴۱۲ را انتخاب کردند. امتیازها بر پایهٔ greedy و نرمال‌سازی فارسی روی ۲۵۶ کلیپ ثابت هستند.

| نقطهٔ شروع | خطای واژه از ۱٬۵۷۷ | خطای نویسه از ۶٬۲۷۱ | متن متفاوت | چندتوکنی | ترجیح جفت درست از ۱۲۸ |
|---|---:|---:|---:|---:|---:|
| `control.0fTova` از SURT Base | ۱٬۵۴۴ (۹۷٫۹۱٪) | ۵٬۳۷۴ (۸۵٫۷۰٪) | ۴۲ | ۲۱۱ | ۱۲۰ |
| `zipformer.mo8xkW` از LibriSpeech | ۱٬۵۵۲ (۹۸٫۴۱٪) | ۵٬۴۹۷ (۸۷٫۶۶٪) | ۱۹ | ۱۷۰ | ۱۰۶ |

هیچ‌کدام جملهٔ کاملاً صحیح نداشتند. پرتکرارترین متن در اجرای جدید ۸۶ بار و در اجرای قبلی ۸۹ بار دیده شد. شواهد در این بودجه به نفع [کنترل قبلی](experiments/surt_cv27_ctc_control_2026-12-17.md) است. یک seed و سه دور، برتری کلی هیچ مبدأ وزنی را اثبات نمی‌کند. هش گزارش `ctc-zipformer.json` برابر `c6523b88d201b9ddee1bd96a8c5387890f4241ef1cc7fae37407f3ebc651fb40` است. test در هیچ‌کدام امتیاز نگرفته است.

۱. در سشن GPU موجود سلول مستقل `outputs/18_cv27_ctc_continue_cell.txt` را با `CONTROL_INPUT=""` و `RESUME_DIR=""` اجرا کنید. برای تولید متن از سورس، فرمان محلی `python3 scripts/surt_cv27_phase1/make_ctc_cell.py --continue-ctc > outputs/18_cv27_ctc_continue_cell.txt` در ریشهٔ مخزن کافی است.

۲. در سشن تازه، خروجی خصوصی حاوی `control.0fTova/PRIVATE-ctc-recovery.tar.gz` و آرشیو CV27 را وصل کنید. پس از سلول یافتن آرشیو و تنظیمات با SHA قبلی `62ea30a99e621c26b2f73b275207b2b8705ceead` و `ALLOW_SETUP=True`، بخش ۱ و سلول مستقل را اجرا کنید. در صورت ابهام مسیر کامل بستهٔ مذکور را به `CONTROL_INPUT` بدهید. این بسته شامل manifestها و checkpoint کامل گام ۴٬۴۱۲ است. به بستهٔ RNN-T، دریافت وزن جدید یا استخراج کل پیکره نیاز نیست.

۳. [پین ادامه](../configs/surt_cv27_phase1/ctc_continue.json) گزارش و checkpoint منتخب را کنترل می‌کند. ابتدا وزن Encoder، سر CTC، ScaledAdam، Eden و شمارندهٔ Zipformer بازیابی می‌شوند. شمار خطاهای validation باید پیش از گام ۴٬۴۱۳ بازتولید شود. هر دور با seed مخصوص خودش آغاز می‌شود. در دورهای ۴ تا ۶ همان ۴٬۰۰۰ کلیپ در هر دور یک بار وارد آموزش می‌شوند. سقف محاسبه ۴۵ دقیقه و حداقل فضای آزاد هنگام ذخیره ۲ GiB است. در صورت وقفه پس از دور ۴ یا ۵ مسیر پوشهٔ اجرای ادامه یا بستهٔ بازشدهٔ آن را به `RESUME_DIR` بدهید. بستهٔ اصلی دور سوم همچنان باید در دسترس باشد.

۴. فقط `ctc-continue.json` را از `ctc-controls/continue.*` برای مرور بردارید. checkpoint گام ۴٬۴۱۲ هم در انتخاب بهترین گام باقی می‌ماند. نسخهٔ خصوصی خروجی، `PRIVATE-ctc-recovery.tar.gz` و `PRIVATE-encoder.pt` را حفظ کنید. تصمیم ادامه روی زیرمجموعهٔ بزرگ‌تر یا بازگشت به RNN-T به روند خطای واژه، نویسه و تنوع خروجی روی validation بستگی دارد. test محفوظ و پذیرش کیفیت باز است.

### یک دور CTC روی کل train

طبق [نتیجهٔ دور ششم](experiments/surt_cv27_ctc_pass6_2026-12-17.md)، نقطهٔ شروع منتخب `continue.NHiJzT` در گام ۸٬۸۳۹ است. این اجرای پیشنهادی فقط یک دور روی ۳۰٬۴۱۱ کلیپ واجد شرایط CV27.0 فارسی، حدود ۳۲٫۲۵ ساعت، خواهد بود. شش دور قبلی فقط زیرمجموعهٔ ۴٬۰۰۰ تایی را پوشش دادند. اجرای این سلول توسط کاربر با همین دامنه انجام می‌شود. هیچ آموزش چندگوینده یا استفاده از test در آن وجود ندارد. محدودیت‌های داده و وضعیت OPEN ثبت می‌شوند.

۱. در سشن GPU موجود، فایل `outputs/18_cv27_ctc_full_train_cell.txt` را کامل در یک سلول خالی کپی کنید. برای تولید مجدد از سورس، فرمان محلی `python3 scripts/surt_cv27_phase1/make_ctc_cell.py --full-train > outputs/18_cv27_ctc_full_train_cell.txt` را در ریشهٔ مخزن به کار ببرید. در سشن تازه، آرشیو CV27، خروجی خصوصی دور ششم و فهرست کامل train دور اول را متصل کنید. سلول پیدا کردن آرشیو و تنظیمات با `PROJECT_SHA="62ea30a99e621c26b2f73b275207b2b8705ceead"` و `ALLOW_SETUP=True`، سپس بخش ۱ و سلول مستقل کافی است.

۲. بار اول `CONTROL_INPUT`، `TRAIN_INPUT` و `RESUME_DIR` خالی باشند. اگر جست‌وجو کافی نبود، مورد اول را روی `ctc-controls/continue.NHiJzT/PRIVATE-ctc-recovery.tar.gz` و دومی را روی `runs/cv27-p1-first-epoch-01/freeze/train.jsonl` یا `runs/cv27-p1-first-epoch-01/bundle/PRIVATE-recovery.tar.gz` تنظیم کنید. از مسیر مطلق فایل در سشن استفاده کنید. فقط عضو train از بستهٔ قدیمی خوانده می‌شود. [پین‌ها](../configs/surt_cv27_phase1/ctc_full_train.json) با گزارش، وزن کامل، manifest اصلی و رسید freeze بررسی می‌شوند. در صورت نبودن cache، فقط کلیپ‌های لازم از آرشیو متصل بازیابی می‌شوند. دانلود مجدد انجام نمی‌شود.

۳. پیش از گام ۸٬۸۴۰ نتیجهٔ ۹۱٫۵۷٪ WER و ۴۷٫۵۷٪ CER روی همان ۲۵۶ کلیپ باید بازتولید شود. مدل، ScaledAdam و Eden با همان تنظیمات ادامه می‌یابند. یک ترتیب کامل batch با seed پایهٔ `20261209`، شمارهٔ دور صفرمبنا ۶ و حداکثر ۱۶ ثانیه در هر batch ساخته می‌شود. ترتیب فقط یک بار به چهار بازهٔ متوالی تقسیم می‌شود. برای بازیابی در مرز هر بازه seed همان بازه در plan ثبت می‌شود. شمارندهٔ epoch در سراسر این چهار بازه یکی است. سقف محاسبه ۹۰ دقیقه پس از آماده‌سازی است. هنگام ذخیرهٔ هر checkpoint باید حداقل ۲ GiB آزاد باشد. برای چهار وزن کامل و بستهٔ بازیابی، بهتر است پس از آماده‌سازی صوت حدود ۴ GiB آزاد داشته باشید.

۴. در هر مرز، پوشش و ترتیب کنترل می‌شود و validation و نمونهٔ قبلی ۱۲۸ تایی از train دوباره امتیاز می‌گیرند. تفکیک خطاهای واژه و نویسه از همان خروجی‌های خصوصی استخراج می‌شود. گام شروع و چهار نقطهٔ جدید در انتخاب بر پایهٔ خطای واژه، سپس خطای نویسه، تعداد خالی و گام زودتر شرکت می‌کنند. در صورت قطع اجرا پس از ذخیرهٔ `progress-01.json` یا بالاتر، با همان ورودی‌ها `RESUME_DIR` را به پوشهٔ مطلق `full-train.*` قبلی یا پوشهٔ بازشدهٔ بستهٔ آن بدهید. تنها بازهٔ ناتمام از مرز قبلی تکرار می‌شود.

۵. برای مرور فقط `ctc-controls/full-train.*/ctc-full-train.json` را بردارید. مقدار `full_epoch_complete=true` و شمار ۳۰٬۴۱۱ در `full_train_clips` اتمام دور را نشان می‌دهند. نسخهٔ خصوصی خروجی، `PRIVATE-ctc-recovery.tar.gz`، `PRIVATE-encoder.pt` و ورودی‌های قبلی را حفظ کنید. برای بررسی دستی خصوصی از `PRIVATE-validation-interval-04.jsonl` استفاده کنید. معیارها را با گام شروع مقایسه کنید و پیش از ادامهٔ آموزش نتیجه را مرور کنید.

### بازیابی در نوت‌بوک ۲۰

[بازبینی اجرای ناقص](experiments/surt_cv27_ctc_full_partial_2026-12-17.md) گام ۱۴٬۴۳۳ را برای ادامه مشخص می‌کند. در خروجی خصوصی نوت‌بوک قبلی حتماً فایل زیر را حفظ کنید.

```text
/kaggle/working/surt-cv27-phase1/ctc-controls/full-train.PEFlWe/PRIVATE-ctc-recovery.tar.gz
```

۱. [نوت‌بوک ۲۰](../notebooks/20_persian_surt_cv27_ctc_resume_kaggle.ipynb) را در یک سشن تازهٔ خصوصی Kaggle با GPU و اینترنت فعال وارد کنید. خروجی قبلی حاوی همین بسته و خروجی `cv27-download` را به صورت Input فقط‌خواندنی متصل کنید. اگر فقط فایل بسته را دارید، آن را با همین نام به صورت ورودی خصوصی اضافه کنید. نیازی به نسخهٔ جداگانهٔ دور ششم یا manifest اولیه نیست.

۲. سلول‌های ۱ تا ۳ فایل‌ها را می‌یابند، SHA پین‌شدهٔ `62ea30a99e621c26b2f73b275207b2b8705ceead` را تنظیم می‌کنند و محیط نوت‌بوک ۱۸ را می‌سازند. [نسخهٔ مستقل بخش ۱](../scripts/surt_cv27_phase1/locate_ctc_inputs.py) را می‌توان مستقیم در کرنل اصلی جایگزین کرد. این سلول وارد محیط آموزش نمی‌شود و وزن را فقط برای محاسبهٔ SHA-256 می‌خواند.

اگر بسته در Input دیده نمی‌شود، ابتدا با تنظیمات پیش‌فرض اجرا کنید. سلول مقدار قبلی `RECOVERY_OVERRIDE` را حفظ می‌کند و وجود مسیر دستی را نشان می‌دهد. مسیر دستی می‌تواند فایل فشرده یا پوشهٔ اجرای اصلی باشد. در صورت دسترسی به پوشهٔ حاوی checkpoint، گزارش‌ها و manifestهای بازشده، هفت فایل پس از تطبیق هش در یک مسیر خصوصی تازه بسته‌بندی می‌شوند. در غیر این صورت سلول با [KaggleHub](https://github.com/Kaggle/kagglehub#download-notebook-outputs) فایل مشخص‌شده را از آخرین خروجی قابل دسترس درخواست می‌کند. با `USE_KAGGLEHUB = False` این درخواست غیرفعال می‌شود.

در صورت نیاز به نسخهٔ خاص، از [صفحهٔ نسخهٔ ذخیره‌شده](https://www.kaggle.com/code/alimanzour77/notebook18/output?scriptVersionId=384297648) عدد کنار Version را در `NOTEBOOK18_VERSION` بگذارید. قالب شناسهٔ KaggleHub برابر `alimanzour77/notebook18/versions/N` است. عدد پارامتر `scriptVersionId` در URL را در این متغیر نگذارید. اگر اتصال آن نسخه در دسترس نبود، فایل `PRIVATE-ctc-recovery.tar.gz` را مستقیماً از همان پوشه در Output دریافت کنید و به‌تنهایی به‌عنوان ورودی خصوصی اضافه کنید. مشاهدهٔ پیام `Verified recovery | step 14433 | 7 SHA-256 matches` پیش از اجرای بخش ۲ لازم است. تغییر مسیر یا انتخاب نسخه، مرحلهٔ آموزش را اجرا نمی‌کند.

برای استفادهٔ جداگانه پس از راه‌اندازی محیط نوت‌بوک ۱۸، همان سلول آموزش را با فرمان زیر تولید کنید.

```bash
python3 scripts/surt_cv27_phase1/make_ctc_cell.py --recover-full > outputs/20_cv27_ctc_resume_cell.txt
```

۳. در اولین اجرای بخش ۴، `RECOVERY_INPUT` و `RESUME_DIR` خالی بمانند. [پین بازیابی](../configs/surt_cv27_phase1/ctc_recover.json) گزارش و وزن ذخیره‌شده را به اجرای قبلی محدود می‌کند. کد تعبیه‌شده فقط فایل‌های لازم را از بسته برمی‌دارد. مسیر بازیابی، هش‌های قبلی، سازگاری محیط، طرح batchها، وضعیت ScaledAdam و Eden و بازتولید validation گام ۱۴٬۴۳۳ را پیش از شروع کنترل می‌کند. فایل‌های صوتی فقط برای بازه‌های باقیمانده، نمونهٔ ثابت ۱۲۸ تایی و validation بازیابی می‌شوند. در صورت نبود cache از آرشیو متصل استفاده می‌شود. فضای لازم برای checkpointهای باقیمانده، بستهٔ نهایی، خروجی Encoder و ذخیرهٔ ۲ GiB پیش و پس از بازیابی صوت کنترل می‌شود.

۴. دو بازهٔ ۷٬۶۱۴ و ۷٬۵۳۸ کلیپی از گام ۱۴٬۴۳۴ تا ۲۰٬۰۲۷ ادامه می‌یابند. در صورت قطع مجدد پس از ذخیرهٔ بازهٔ سوم، همان ورودی‌های اولیه و مسیر مطلق پوشهٔ جدید `resume-full.*` شامل `progress-03.json` و وزن‌های آن را در `RESUME_DIR` به کار ببرید. مدت محاسبه در هر سشن حداکثر ۹۰ دقیقه پس از آماده‌سازی است.

۵. سلول ۵ پایان دور، گام ۲۰٬۰۲۷ و وجود بسته را بررسی می‌کند. از `ctc-controls/resume-full.*/` فقط `ctc-full-train.json` را برای مرور ارسال کنید. خروجی‌های `PRIVATE-*` و هر دو نسخهٔ قبلی و جدید را خصوصی نگه دارید. این اجرا test را امتیازدهی نمی‌کند و انتقال به RNN-T را آغاز نمی‌کند.

### انتقال Encoder فارسی در نوت‌بوک ۲۱

[گزارش تکمیل دور کامل CTC](experiments/surt_cv27_ctc_full_2026-12-18.md) گام ۱۷٬۲۳۰ را با کمترین خطای واژه انتخاب کرده است. گام ۲۰٬۰۲۷ آخرین وزن قابل‌بازیابی است. نسخهٔ نوت‌بوک ۲۰ را همراه فایل‌های خروجی به‌صورت خصوصی حفظ کنید. ورودی این مرحله بستهٔ زیر است.

```text
/kaggle/working/surt-cv27-phase1/ctc-controls/resume-full.lMgIBj/PRIVATE-ctc-recovery.tar.gz
```

۱. برای سشن تازه، [نوت‌بوک ۲۱](../notebooks/21_persian_surt_cv27_rnnt_transfer_kaggle.ipynb) را به صورت خصوصی با GPU و اینترنت باز کنید. خروجی نوت‌بوک ۲۰ و `cv27-download` را به‌عنوان Input بدهید. سلول ۱ شش فایل لازم را در بسته یا پوشهٔ بازشده از روی SHA-256 پیدا می‌کند. اگر نسخهٔ اشتباه mount شده، مسیر مطلق بستهٔ درست را در `CTC_OVERRIDE` بدهید یا `NOTEBOOK20_HANDLE` را طبق [KaggleHub](https://github.com/Kaggle/kagglehub#download-notebook-output) با نام واقعی و شمارهٔ نسخه مانند `owner/slug/versions/N` تنظیم کنید. شمارهٔ کنار Version مورد نیاز است. شناسهٔ scriptVersionId مربوط به نوت‌بوک ۱۸ کاربرد ندارد. منتظر `Verified CTC 17230 | 6 SHA-256 matches` بمانید. سلول‌های ۲ و ۳ را به‌ترتیب بدون تغییر SHA اجرا کنید.

۲. در سشن فعال نوت‌بوک ۲۰ پس از تکمیل دور می‌توانید به‌جای سشن تازه فقط محتوای `outputs/21_cv27_rnnt_transfer_cell.txt` را در یک سلول خالی اجرا کنید. این فایل همان سلول ۴ است. برای تولید دوباره از ریشهٔ مخزن از `python3 -B scripts/surt_cv27_phase1/make_rnnt_cell.py --sync-notebook > outputs/21_cv27_rnnt_transfer_cell.txt` استفاده کنید. سورس آزمایش و [پین‌ها](../configs/surt_cv27_phase1/rnnt_transfer.json) داخل سلول هستند. پروژه روی `62ea30a99e621c26b2f73b275207b2b8705ceead` و Icefall روی `f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1` باقی می‌مانند.

۳. اجرای دستی سلول ۴ آموزش محدود را آغاز می‌کند. بار اول `CTC_INPUT` و `RESUME_DIR` خالی بمانند. اگر cache کافی نباشد فقط صوت‌های لازم از آرشیو متصل استخراج می‌شوند. پس از آماده‌سازی حداقل ۲ GiB فضای آزاد لازم است. سقف محاسبه ۹۰ دقیقه پس از آماده‌سازی صوت است. بازتولید `CTC 17230 reproduced` با ۱٬۱۷۱ خطای واژه و ۲٬۰۵۷ خطای نویسه باید پیش از اولین update انجام شود. در صورت اختلاف، وزن جایگزین انتخاب نمی‌شود.

۴. Encoder در حالت eval و خارج از optimizer می‌ماند. مقدار همهٔ تانسورهای آن با خروجی CTC تطبیق داده می‌شود. کل Predictor، Joiner و دو projection کمکی با کارخانهٔ پین‌شده از ابتدا مقداردهی می‌شوند. سر CTC و وضعیت optimizer قبلی منتقل نمی‌شوند. BPE فارسی ۵۰۰تایی و validation ثابت‌اند. از FP32، ScaledAdam با نرخ پایهٔ `0.005` و clipping برابر ۲، Eden با `lr_batches=5000`، `lr_epochs=3.5` و `warmup_batches=500`، افزایش تدریجی ضرایب loss در ۲٬۰۰۰ گام، seed پایهٔ `20261209` و batch حداکثر ۱۶ ثانیه استفاده می‌شود. در هریک از سه دور، پوشش همان ۴٬۰۰۰ کلیپ و هش دقیق ترتیب batchهای پایلوت قبلی کنترل می‌شود. گام صفر، ۱٬۴۷۵، ۲٬۹۴۳ و ۴٬۴۱۲ با greedy و حداکثر یک توکن در هر فریم روی ۲۵۶ کلیپ validation مقایسه می‌شوند. وزن منتخب از سه گام آموزش‌دیده بر اساس خطای واژه، نویسه، شمار متن خالی و سپس گام زودتر تعیین می‌شود.

۵. پس از قطع اجرا از آخرین دور کامل با `RESUME_DIR` برابر مسیر مطلق پوشهٔ قبلی `transfer.*` یا بستهٔ بازشده شامل `progress-NN.json` و وزن منتخب و آخرین وزن ادامه دهید. هر دو ورودی اصلی باید در دسترس باشند. optimizer و scheduler در مرز دور بازیابی می‌شوند. seed دور جدید از شمارهٔ دور به دست می‌آید. اگر قطع پیش از پایان اولین دور باشد، اجرای تازه از صفر شروع می‌شود. هر بار پوشه‌ای جدید ساخته می‌شود.

۶. سلول ۵ هش گزارش، فایل بازشناس و بستهٔ خصوصی را بررسی می‌کند. از `/kaggle/working/surt-cv27-phase1/rnnt-transfers/transfer.*/` فقط `rnnt-transfer.json` را برای مرور ارسال کنید. برای بررسی دستی خصوصی از `PRIVATE-val-XXXXXX.jsonl` استفاده کنید. بستهٔ `PRIVATE-rnnt-recovery.tar.gz` شامل وزن منتخب و آخرین وزن، وضعیت آموزش، توکنایزر، manifestها، سورس و خروجی آزمایشی `PRIVATE-persian-recognizer.pt` است. نگاشت تانسورها در `export-coverage.json` ثبت می‌شود. خروجی CTC و آرشیو اولیه نیز باید حفظ شوند. در صورت خطای بسته‌بندی، خود پوشهٔ جدید و لاگ را نگه دارید.

پیش از افزایش مقیاس، تعداد متن‌های متفاوت، خالی و تک‌توکنی و خطاهای واژه و نویسه را با گام صفر، پایلوت قبلی و CTC منتخب مقایسه کنید. در `validation_comparisons` مقدار مثبت نشان‌دهندهٔ کاهش خطاست. این مرحله از test استفاده نمی‌کند و مجوز شروع خودکار آموزش چندگوینده یا ادامهٔ کل train نیست.

### آموزش مشترک بازشناس در نوت‌بوک ۲۲

بر اساس [بازبینی نوت‌بوک ۲۱](experiments/surt_cv27_rnnt_transfer_2026-12-18.md)، گام ۴٬۴۱۲ نقطهٔ شروع و یکی از گزینه‌های انتخاب نهایی است. در این اجرای پیشنهادی Encoder فارسی از حالت ثابت خارج می‌شود. وزن‌های آموزش‌دیده و ScaledAdam و Eden بخش‌های قبلاً فعال بازیابی می‌شوند. برای Encoder که در اجرای ۲۱ optimizer فعال نداشت، ScaledAdam و Eden جداگانه با نرخ پایهٔ `0.0005` در برابر `0.005` بخش‌های دیگر در نظر گرفته شده است. این نرخ انتخاب آزمایشی است. warmup ضرایب loss از نو شروع نمی‌شود.

۱. خروجی نوت‌بوک ۲۱ را همراه فایل‌هایش خصوصی ذخیره کنید. در همان سشن پس از موفقیت نوت‌بوک ۲۱ می‌توانید فقط محتوای `outputs/22_cv27_rnnt_full_train_cell.txt` را اجرا کنید. برای تولید دوباره از ریشهٔ مخزن، فرمان `python3 -B scripts/surt_cv27_phase1/make_rnnt_full_cell.py --sync-notebook > outputs/22_cv27_rnnt_full_train_cell.txt` در دسترس است. سورس آزمایش و [پین‌ها](../configs/surt_cv27_phase1/rnnt_full_train.json) در سلول ۴ تعبیه شده‌اند.

۲. در سشن تازه، [نوت‌بوک ۲۲](../notebooks/22_persian_surt_cv27_rnnt_full_kaggle.ipynb) را خصوصی همراه GPU و اینترنت باز کنید. سه ورودی شامل `rnnt-transfers/transfer.0TwfAV/PRIVATE-rnnt-recovery.tar.gz` از نوت‌بوک ۲۱، `ctc-controls/resume-full.lMgIBj/PRIVATE-ctc-recovery.tar.gz` از نوت‌بوک ۲۰ و آرشیو `cv27-download` را متصل کنید. از دومی فقط `freeze/train.jsonl` با هش پین‌شده خوانده می‌شود. همین فایل با همان هش نیز از مسیر `TRAIN_OVERRIDE` پذیرفته می‌شود. با وزن بازشناس به‌تنهایی بازیابی optimizer ممکن نیست. سلول‌های ۱ تا ۳ را به‌ترتیب اجرا کنید. هش پروژه و Icefall همان پین‌های نوت‌بوک ۲۱ هستند.

۳. در نسخهٔ دارای نمایش زنده، ۴الف سورس و فرمان را آماده می‌کند و ۴ب یک دور آموزش را آغاز می‌کند. بار اول متغیرهای ابتدای ۴الف را خالی بگذارید. پس از آماده‌سازی صوت حداقل ۴ GiB فضای آزاد لازم است. روی T4 زمان تقریبی پس از نصب محیط ۵۰ تا ۱۲۰ دقیقه و سقف محاسبه پس از آماده‌سازی صوت سه ساعت است. زمان باقیماندهٔ گام‌ها بدون زمان validation و ذخیره هر ۲۵ گام به‌روز می‌شود. پیش از اولین update شمارش‌های گام ۴٬۴۱۲ شامل ۱٬۱۱۳ خطای واژه و ۲٬۰۹۷ خطای نویسه باید بازتولید شوند.

۴. همان ۳۰٬۴۱۱ کلیپ و ترتیب batch دور کامل CTC با حداکثر ۱۶ ثانیه در هر batch، seed پایهٔ `20261209` و شاخص sampler برابر ۶ کنترل می‌شوند. شاخص Eden بخش‌های قبلاً فعال ۳ است. در گام‌های ۴٬۹۱۲، ۷٬۲۰۹، ۱۰٬۰۰۶، ۱۲٬۸۰۳ و ۱۵٬۶۰۰ مدل روی همان ۲۵۶ کلیپ validation با greedy ارزیابی و ذخیره می‌شود. اگر دست‌کم نیمی از نمونه‌ها متن خالی، حداکثر یک توکن یا یک متن یکسان داشته باشند، اجرا پس از ذخیره برای بازبینی متوقف می‌شود. این شرط برای جلوگیری از تکرار شکست پیشین انتخاب شده است و معیار پذیرش کیفیت نیست. انتخاب بین گام پایه و گام‌های جدید به ترتیب کمترین خطای واژه، نویسه، تعداد خالی و گام زودتر است. test استفاده نمی‌شود.

۵. پس از قطع فنی، با ورودی‌های اولیه و `RESUME_DIR` برابر مسیر پوشهٔ اجرای قبلی `rnnt-full/full.*` شامل `progress-01.json` یا بالاتر و checkpointهای آن، از آخرین مرز کامل ادامه دهید. اگر فقط فایل شمارهٔ صفر وجود دارد، از والد ۴٬۴۱۲ با `RESUME_DIR` خالی شروع کنید. در صورت فعال شدن توقف کیفی، گزارش را پیش از ادامه بررسی کنید.

۶. سلول ۵ هش گزارش، بسته و وزن منتخب را بررسی می‌کند. فقط `rnnt-full-train.json` را ارسال کنید. نسخهٔ خصوصی خروجی، `PRIVATE-rnnt-full-recovery.tar.gz`، `PRIVATE-persian-recognizer.pt` و ورودی‌های قبلی را نگه دارید. متن هر ارزیابی در `PRIVATE-val-XXXXXX.jsonl` خصوصی می‌ماند. گام بعدی به بازبینی روند validation وابسته است.

### دور دوم کامل RNN-T در نوت‌بوک ۲۳

طبق [بازبینی نوت‌بوک ۲۲](experiments/surt_cv27_rnnt_full_2026-12-18.md)، گام ۱۵٬۶۰۰ هم بهترین WER و هم آخرین checkpoint کامل است. [پین‌های ادامه](../configs/surt_cv27_phase1/rnnt_epoch2.json) گزارش، checkpoint، کد والد و وضعیت آموزش را مشخص می‌کنند. برای بازگشت به بهترین CER نیز پوشهٔ والد و فایل `PRIVATE-rnnt-012803.pt` را جداگانه حفظ کنید.

۱. خروجی نوت‌بوک ۲۲ را با فایل‌ها خصوصی ذخیره کنید. اگر همان سشن هنوز فعال است، فقط محتوای `outputs/23_cv27_rnnt_epoch2_cell.txt` را در یک سلول Python جدید اجرا کنید. این فایل دو بخش ۴الف و ۴ب را با هم اجرا می‌کند. فرمان تولید مجدد از ریشهٔ مخزن `python3 -B scripts/surt_cv27_phase1/make_rnnt_full_cell.py --epoch2 --sync-notebook > outputs/23_cv27_rnnt_epoch2_cell.txt` است.

۲. در سشن تازه، [نوت‌بوک ۲۳](../notebooks/23_persian_surt_cv27_rnnt_epoch2_kaggle.ipynb) را به صورت خصوصی با GPU و اینترنت باز کنید. ورودی‌ها خروجی `cv27-download` و نسخهٔ نوت‌بوک ۲۲ حاوی `rnnt-full/full.stTbVs/PRIVATE-rnnt-full-recovery.tar.gz` هستند. این بسته شامل فهرست کامل train، validation، وزن بازشناس و وضعیت هر دو optimizer و scheduler است. در صورت ابهام مسیر مطلق بسته و آرشیو صوت را به‌ترتیب در `RNNT_OVERRIDE` و `ARCHIVE_OVERRIDE` بگذارید. سلول‌های ۱، ۲ و ۳ را به‌ترتیب اجرا کنید. SHA و محیط قبلی حفظ شده‌اند.

۳. بخش ۴الف فایل‌ها و فرمان اجرا را در پوشهٔ تازه آماده می‌کند و آموزش را آغاز نمی‌کند. بار اول متغیرهای مسیر را خالی بگذارید. بعد از `Staging exit 0`، بخش ۴ب را برای آموزش اجرا کنید. به‌جای انتظار برای خروجی Bash، خود کرنل Python لاگ پردازش فعال را می‌خواند، نمایش را هر سه ثانیه به‌روز می‌کند و حدود هر ۴۵ ثانیه پیام متنی می‌دهد. هر ۲۵ گام، برآورد زمان باقیماندهٔ updateها تازه می‌شود. validation و ذخیره‌سازی در ETA نیستند. پیام‌های نتیجهٔ validation جداگانه در خروجی باقی می‌مانند. در صورت توقف دستی، لاگ و checkpointهای پیشین حفظ می‌شوند.

۴. پیش از گام ۱۵٬۶۰۱ باید ۹۰۰ خطای واژه و ۱٬۵۷۰ خطای نویسه روی همان ۲۵۶ کلیپ بازتولید شود. ScaledAdam و Eden بازشناس در شمارندهٔ ۱۵٬۶۰۰ و Encoder در ۱۱٬۱۸۸ بازیابی می‌شوند. شاخص‌های دور Eden به‌ترتیب ۴ و ۱ و شاخص sampler برابر ۷ است. با سقف ۱۶ ثانیه در هر batch، تعداد گام دقیق بعد از چیدن ۳۰٬۴۱۱ کلیپ مشخص می‌شود. ارزیابی در ۵۰۰ گام اول و انتهای هر یک‌چهارم دور انجام می‌شود. گام پایه در انتخاب نهایی باقی می‌ماند. محدودیت داده، توقف در صورت بازگشت خروجی‌های تکراری یا کوتاه در حداقل نیمی از نمونه‌ها، سقف سه ساعت محاسبه و حداقل فضای آزاد ۴ GiB پس از آماده‌سازی تغییر نکرده‌اند. برای T4 مشابه حدود ۴۵ تا ۶۵ دقیقه پس از نصب در نظر بگیرید.

۵. پس از قطع فنی، مسیر پوشهٔ `rnnt-epoch2/epoch2.*` شامل `progress-01.json` یا بالاتر و وزن‌های آن را در `RESUME_DIR` بخش ۴الف بدهید و هر دو بخش ۴ را اجرا کنید. قبل از مرز اول از ورودی اصلی با `RESUME_DIR` خالی شروع کنید. هنگام توقف به دلیل بازگشت الگوی تک‌توکنی، قبل از ادامه گزارش را بررسی کنید.

۶. بخش ۵ را برای بررسی فایل‌ها اجرا کنید. فقط `rnnt-epoch2.json` را برای مرور ارسال کنید. نسخهٔ خصوصی خروجی، `PRIVATE-rnnt-epoch2-recovery.tar.gz`، `PRIVATE-persian-recognizer.pt` و خروجی کامل نوت‌بوک ۲۲ را نگه دارید. ادامهٔ دور سوم خودکار نیست. test محفوظ می‌ماند.

### دور سوم کامل RNN-T در نوت‌بوک ۲۴

طبق [بازبینی دور دوم](experiments/surt_cv27_rnnt_epoch2_2026-12-18.md)، گام ۲۴٬۰۰۶ با ۸۳۱ خطای واژه از ۱٬۵۷۷ واژه بهترین وزن است. آموزش از آخرین وضعیت کامل گام ۲۶٬۸۰۹ با ۸۴۶ خطای واژه ادامه می‌یابد. [پین‌های دور سوم](../configs/surt_cv27_phase1/rnnt_epoch3.json) شامل هر دو وزن است.

۱. خروجی نوت‌بوک ۲۳ را همراه فایل‌ها به صورت خصوصی ذخیره کنید. برای ادامه در همان سشن کافی است محتوای `outputs/24_cv27_rnnt_epoch3_cell.txt` را در یک سلول Python جدید اجرا کنید. فرمان تولید مجدد از ریشهٔ مخزن `python3 -B scripts/surt_cv27_phase1/make_rnnt_full_cell.py --epoch3 --sync-notebook > outputs/24_cv27_rnnt_epoch3_cell.txt` است.

۲. در سشن تازه، [نوت‌بوک ۲۴](../notebooks/24_persian_surt_cv27_rnnt_epoch3_kaggle.ipynb) را با GPU و اینترنت به صورت خصوصی باز کنید. ورودی‌ها شامل `cv27-download` و خروجی نسخهٔ نوت‌بوک ۲۳ حاوی `rnnt-epoch2/epoch2.EfS2Bn/PRIVATE-rnnt-epoch2-recovery.tar.gz` هستند. اگر چند ورودی مشابه دارید، در سلول ۱ مسیر مطلق بسته و آرشیو را در `RNNT_OVERRIDE` و `ARCHIVE_OVERRIDE` تعیین کنید. تنظیمات و SHA قبلی را حفظ کنید. سلول‌های ۱، ۲ و ۳ را به‌ترتیب اجرا کنید.

۳. بخش ۴الف را با متغیرهای مسیر خالی اجرا کنید. بعد از `Staging exit 0`، بخش ۴ب نمایش زنده و آموزش را آغاز می‌کند. ابتدا باید شمارش‌های گام ۲۴٬۰۰۶ و سپس ۲۶٬۸۰۹ بازتولید شوند. ScaledAdam و Eden بخش‌های بازشناس و Encoder به‌ترتیب با ۲۶٬۸۰۹ و ۲۲٬۳۹۷ به‌روزرسانی بازیابی می‌شوند. اولین گام جدید ۲۶٬۸۱۰ است. شاخص‌های دور Eden به‌ترتیب ۵ و ۲ و شاخص sampler برابر ۸ است. سقف مجموع صوت در batch همان ۱۶ ثانیه می‌ماند. توزیع برنامه‌ریزی‌شدهٔ تعداد کلیپ در هر batch در `planned_batches` گزارش می‌شود. پس از چیدن batchها، گام نهایی دقیق در خروجی دیده می‌شود.

۴. روی T4 مشابه پس از نصب محیط حدود ۴۵ تا ۶۵ دقیقه در نظر بگیرید. محدودیت سه ساعت محاسبه و حداقل ۴ GiB فضای آزاد پس از آماده‌سازی صوت حفظ شده‌اند. ارزیابی پس از ۵۰۰ گام و در مرز هر یک‌چهارم دور انجام می‌شود. اگر اجرا پس از ذخیرهٔ مرز اول به دلیل فنی قطع شد، با همان دو ورودی، `RESUME_DIR` را در بخش ۴الف روی مسیر پوشهٔ `rnnt-epoch3/epoch3.*` شامل `progress-01.json` یا بالاتر و checkpointها قرار بدهید. سپس ۴الف و ۴ب را تکرار کنید. قبل از مرز اول مقدار آن خالی بماند. در صورت توقف به دلیل بازگشت خروجی‌های تکراری یا کوتاه، ابتدا گزارش را بررسی کنید.

۵. بخش ۵ را برای بررسی فایل‌ها و انتخاب بر اساس کمترین تعداد خطای واژه اجرا کنید. در تساوی گام زودتر انتخاب می‌شود. CER در گزارش برای بررسی تکمیلی باقی می‌ماند. فقط `rnnt-epoch3.json` را ارسال کنید. نسخهٔ خصوصی خروجی، `PRIVATE-rnnt-epoch3-recovery.tar.gz`، `PRIVATE-persian-recognizer.pt` و خروجی ۲۳ را نگه دارید. اگر وزن ۲۴٬۰۰۶ برنده ماند، فایل منتخب به همان گام مربوط است و آخرین وضعیت آموزش جداگانه در بسته حفظ می‌شود. test محفوظ می‌ماند.

### دور چهارم مشترک RNN-T و کش Fbank در نوت‌بوک ۲۵

طبق [بازبینی دور سوم](experiments/surt_cv27_rnnt_epoch3_2026-12-18.md)، گام ۳۷٬۹۹۱ هم بهترین وزن و هم آخرین وضعیت آموزش است. [تنظیمات دور چهارم](../configs/surt_cv27_phase1/rnnt_epoch4.json) یک دور کامل با همان سقف ۱۶ ثانیه را تعریف می‌کند.

۱. خروجی خصوصی حاوی `rnnt-epoch3/epoch3.2wVmLZ/PRIVATE-rnnt-epoch3-recovery.tar.gz` را با فایل‌ها ذخیره کنید. برای سشن تازه، همین نسخه و `cv27-download` را به [نوت‌بوک ۲۵](../notebooks/25_persian_surt_cv27_rnnt_epoch4_kaggle.ipynb) اضافه کنید. در محیط خصوصی با GPU و اینترنت بخش‌های ۱، ۲ و ۳ را به‌ترتیب اجرا کنید. نیازی به تغییر SHA، ارسال کد یا دانلود مجدد داده نیست. در سشن فعال قبلی، با محیط آماده و دست‌کم ۸ GiB فضای آزاد، جایگزین این مسیر اجرای محتوای `outputs/25_cv27_rnnt_epoch4_cell.txt` در یک سلول Python است. فرمان تولید از ریشهٔ مخزن `python3 -B scripts/surt_cv27_phase1/make_rnnt_full_cell.py --epoch4 --sync-notebook > outputs/25_cv27_rnnt_epoch4_cell.txt` است.

۲. در اجرای اول چهار متغیر ابتدای ۴الف را خالی بگذارید. پس از `Staging exit 0` بخش ۴ب را اجرا کنید. برآورد اولیه روی T4 مشابه بعد از نصب ۵۰ تا ۸۰ دقیقه است. برای کش، از MP3های موجود یا خواندن ترتیبی آرشیو خصوصی استفاده می‌شود. نسخهٔ کامل دیگری از صوت در خروجی نوشته نمی‌شود. سقف محلی ۱۹٬۵۰۰٬۰۰۰٬۰۰۰ بایت همراه با فضای آزاد فایل‌سیستم کنترل می‌شود. ویژگی FP32 بدون padding برای ۳۰٬۶۶۷ کلیپ حدود ۳٫۵ GiB نیاز دارد. قبل از ساخت، فضای شاخص و فایل موقت و ۴ GiB ذخیرهٔ آموزش هم لحاظ می‌شود. در کمبود فضا به سشن تازه بروید و خروجی قدیمی را حذف نکنید.

۳. انتظار برابری دقیق ویژگی و طول روی ۶۴ کلیپ و بازتولید ۷۸۹ خطای واژه از ۱٬۵۷۷ واژه را داشته باشید. زمان خواندن محلی یک نمونه در `fbank.original_build_probe` و زمان آماده‌سازی در `fbank.preparation_seconds` ثبت می‌شود. سرعت دسترسی به ورودی متصل در سشن بعد ممکن است متفاوت باشد. زمان‌سنجی ۱۶ و ۲۴ ثانیه روی همان ۱۹۲ کلیپ train با دو ترتیب اجرا، مدل‌های جدا و بدون گام optimizer انجام می‌شود. `batch_probe.forward_backward_speedup` بالاتر از ۱ یعنی در این نمونه عبور رفت و برگشت با ۲۴ ثانیه سریع‌تر بوده است. این اندازه‌گیری زمان optimizer، کیفیت و پایداری یک دور کامل را پوشش نمی‌دهد.

۴. ScaledAdam و Eden با ۳۷٬۹۹۱ گام در بخش بازشناس و ۳۳٬۵۷۹ گام در Encoder بازیابی می‌شوند. شاخص‌های دور Eden برابر ۶ و ۳ و شاخص sampler برابر ۹ است. نخستین گام جدید ۳۷٬۹۹۲ است. ارزیابی بعد از ۵۰۰ گام و در مرز هر یک‌چهارم دور انجام می‌شود. کمترین تعداد خطای واژه و در تساوی گام زودتر برنده است. test محفوظ می‌ماند. پس از توقف فنی، `RESUME_DIR` را به پوشهٔ `epoch4.*` شامل checkpoint و `progress-01.json` یا بالاتر تنظیم کنید. قبل از اولین مرز آن را خالی بگذارید. برای استفادهٔ مجدد، `FBANK_INPUT` مسیر خود پوشهٔ `PRIVATE-fbank` و `FBANK_SHA256` مقدار `fbank.ready_sha256` از گزارش اولیه یا هش چاپ‌شدهٔ رسید است. اگر کش کامل نیست هر دو را خالی بگذارید. هر تلاش پوشهٔ جدید دارد.

۵. پس از بخش ۵ فقط `rnnt-epoch4.json` را ارسال کنید. نسخهٔ خصوصی با فایل‌ها، `PRIVATE-rnnt-epoch4-recovery.tar.gz`، `PRIVATE-persian-recognizer.pt` و پوشهٔ جداگانهٔ `PRIVATE-fbank` را نگه دارید. کش در بسته کپی نمی‌شود. اگر از ورودی متصل استفاده کردید نسخهٔ حاوی کش را هم حفظ کنید. برای اختلاط صوت در مراحل آینده فایل‌های اصلی لازم‌اند. Fbank صوت‌های تمیز را نمی‌توان با جمع ساده به Fbank مخلوط تبدیل کرد.

### دور پنجم مشترک RNN-T در نوت‌بوک ۲۶

۱. نسخهٔ نوت‌بوک ۲۵ را با فایل‌ها به صورت خصوصی ذخیره کنید. پوشهٔ `rnnt-epoch4/epoch4.c8pCp4/` باید شامل `PRIVATE-rnnt-epoch4-recovery.tar.gz` و پوشهٔ جداگانهٔ `PRIVATE-fbank` با فایل‌های `ready.json`، `index.json` و `features.f32` باشد. رونویسی‌های بهترین وزن در `PRIVATE-val-046389.jsonl` و آخرین وزن در `PRIVATE-val-049189.jsonl` کنار بسته قرار دارند. برای مرور خصوصی، `source_id` نام فایل صوت و برابری `reference` و `hypothesis` تطابق کامل متن نرمال‌شده است.

۲. در سشن تازه، فقط همین خروجی را به [نوت‌بوک ۲۶](../notebooks/26_persian_surt_cv27_rnnt_epoch5_kaggle.ipynb) اضافه کنید. GPU و اینترنت نصب محیط را فعال کنید. بخش‌های ۱، ۲ و ۳ را به‌ترتیب اجرا کنید. در صورت ابهام در کشف ورودی‌ها، `RNNT_OVERRIDE` مسیر مطلق بسته و `FBANK_OVERRIDE` مسیر پوشهٔ کش هستند. آرشیو صوتی و Secret لازم نیست. تنظیمات [دور پنجم](../configs/surt_cv27_phase1/rnnt_epoch5.json) هش رسید کش را پین می‌کند. پیش از آموزش هش کل فایل ویژگی و شاخص و سازگاری manifestها بررسی می‌شود.

۳. سه مقدار مسیر ابتدای ۴الف را خالی بگذارید. پس از `Staging exit 0`، ۴ب را اجرا کنید. در سشن فعال نوت‌بوک ۲۵ با فایل‌ها و محیط آماده، به‌جای این مراحل محتوای `outputs/26_cv27_rnnt_epoch5_cell.txt` را در یک سلول Python اجرا کنید. فرمان ساخت آن از ریشهٔ مخزن `python3 -B scripts/surt_cv27_phase1/make_rnnt_full_cell.py --epoch5 --sync-notebook > outputs/26_cv27_rnnt_epoch5_cell.txt` است. حداقل ۴ GiB فضای آزاد پس از بازیابی ورودی‌ها نیاز است. برآورد روی T4 پس از نصب ۳۰ تا ۴۵ دقیقه است.

۴. انتظار بازتولید ۷۶۰ و ۷۸۷ خطای واژه در گام‌های ۴۶٬۳۸۹ و ۴۹٬۱۸۹ را داشته باشید. طبق [بازبینی دور چهارم](experiments/surt_cv27_rnnt_epoch4_2026-12-18.md) آموزش از ۴۹٬۱۹۰ با سقف ۲۴ ثانیه آغاز می‌شود. ScaledAdam و Eden با ۴۹٬۱۸۹ و ۴۴٬۷۷۷ به‌روزرسانی برای بخش بازشناس و Encoder ادامه می‌یابند. شاخص‌های دور Eden برابر ۷ و ۴ و شاخص sampler برابر ۱۰ است. نرخ یادگیری به نسبت تغییر batch افزایش نمی‌یابد. ارزیابی پس از ۵۰۰ گام و در مرز هر یک‌چهارم دور انجام می‌شود. در توقف فنی، `RESUME_DIR` را روی پوشهٔ قبلی `epoch5.*` شامل checkpoint و `progress-01.json` یا بالاتر تنظیم و ۴الف و ۴ب را تکرار کنید. قبل از مرز اول مقدار آن خالی باشد.

۵. در بخش ۵ صحت خروجی و انتخاب بر اساس کمترین خطای واژه با اولویت گام زودتر را بررسی کنید. بخش ۶ اختیاری و خصوصی است. فقط `rnnt-epoch5.json` را برای بازبینی ارسال کنید. بستهٔ `PRIVATE-rnnt-epoch5-recovery.tar.gz` و `PRIVATE-persian-recognizer.pt` را همراه نسخهٔ قبلی حاوی کش نگه دارید. test همچنان محفوظ است.

### دور ششم مشترک RNN-T در نوت‌بوک ۲۷

۱. طبق [بازبینی دور پنجم](experiments/surt_cv27_rnnt_epoch5_2026-12-18.md)، گام ۵۴٬۸۵۲ برنده و ۵۶٬۷۴۰ آخرین گام است. نسخهٔ نوت‌بوک ۲۶ را با فایل‌ها به صورت خصوصی ذخیره کنید. بستهٔ `rnnt-epoch5/epoch5.vMpO2k/PRIVATE-rnnt-epoch5-recovery.tar.gz` شامل هر دو وضعیت است. کش `rnnt-epoch4/epoch4.c8pCp4/PRIVATE-fbank/` از نوت‌بوک ۲۵ جداگانه لازم است. اگر هر دو در یک نسخه ذخیره شده‌اند همان نسخه کفایت می‌کند.

۲. در سشن خصوصی تازه روی T4، خروجی‌های بالا را به [نوت‌بوک ۲۷](../notebooks/27_persian_surt_cv27_rnnt_epoch6_kaggle.ipynb) اضافه، اینترنت را برای نصب فعال و بخش‌های ۱، ۲ و ۳ را اجرا کنید. در صورت ابهام در کشف ورودی‌ها، `RNNT_OVERRIDE` مسیر مطلق بسته و `FBANK_OVERRIDE` مسیر پوشهٔ کش هستند. آرشیو CV27، Secret و تغییر SHA لازم نیست. گزارش قبلی پیش از ذخیرهٔ وزن‌ها تنها ۴٫۴۱ GiB فضای آزاد پس از آماده‌سازی ثبت کرده است. در سشن فعال فقط در صورت داشتن دست‌کم ۴ GiB پس از بازیابی ورودی‌ها و دسترسی به هر دو مسیر، می‌توان از سلول مستقل `outputs/27_cv27_rnnt_epoch6_cell.txt` استفاده کرد. فرمان تولید از ریشهٔ مخزن `python3 -B scripts/surt_cv27_phase1/make_rnnt_full_cell.py --epoch6 --sync-notebook > outputs/27_cv27_rnnt_epoch6_cell.txt` است.

۳. سه مقدار مسیر ابتدای ۴الف را خالی بگذارید. پس از `Staging exit 0`، ۴ب را اجرا کنید. انتظار بازتولید ۷۴۱ و ۷۷۸ خطای کلمه در گام‌های ۵۴٬۸۵۲ و ۵۶٬۷۴۰ را داشته باشید. طبق [تنظیمات دور ششم](../configs/surt_cv27_phase1/rnnt_epoch6.json)، هر دو جفت ScaledAdam و Eden با ۵۶٬۷۴۰ و ۵۲٬۳۲۸ به‌روزرسانی بازیابی می‌شوند. شاخص‌های دور Eden برابر ۸ و ۵ و شاخص sampler برابر ۱۱ است. اولین گام جدید ۵۶٬۷۴۱ است. سقف batch همان ۲۴ ثانیه است. ارزیابی پس از ۵۰۰ گام و در مرز هر یک‌چهارم دور است. زمان تخمینی پس از نصب ۳۰ تا ۴۰ دقیقه است. در توقف فنی، `RESUME_DIR` را روی پوشهٔ قبلی `epoch6.*` شامل checkpoint و `progress-01.json` یا بالاتر تنظیم و ۴الف و ۴ب را تکرار کنید. قبل از مرز اول مقدار آن خالی باشد.

۴. بخش ۵ برای بررسی انتخاب بر اساس کمترین خطای واژه با اولویت گام زودتر و صحت بسته است. بخش ۶ اختیاری و خصوصی است. فقط `rnnt-epoch6.json` را برای بازبینی ارسال کنید. بستهٔ `PRIVATE-rnnt-epoch6-recovery.tar.gz` و `PRIVATE-persian-recognizer.pt` را همراه نسخه‌های قبلی نگه دارید. test محفوظ می‌ماند.

### دور هفتم مشترک RNN-T در نوت‌بوک ۲۸

۱. نسخهٔ نوت‌بوک ۲۷ را با فایل‌ها به صورت خصوصی ذخیره کنید. در همان سشن با محیط آماده، کش در دسترس و حداقل ۴ GiB فضای آزاد پس از بازیابی، محتوای `outputs/28_cv27_rnnt_epoch7_cell.txt` را در یک سلول Python اجرا کنید. فرمان تولید از ریشهٔ مخزن `python3 -B scripts/surt_cv27_phase1/make_rnnt_full_cell.py --epoch7 --sync-notebook > outputs/28_cv27_rnnt_epoch7_cell.txt` است.

۲. در سشن تازه، [نوت‌بوک ۲۸](../notebooks/28_persian_surt_cv27_rnnt_epoch7_kaggle.ipynb) را با GPU و اینترنت نصب باز کنید. ورودی‌ها شامل خروجی نوت‌بوک ۲۷ با `rnnt-epoch6/epoch6.G6ZwLP/PRIVATE-rnnt-epoch6-recovery.tar.gz` و کش نوت‌بوک ۲۵ با `rnnt-epoch4/epoch4.c8pCp4/PRIVATE-fbank/` هستند. اگر هر دو در یک نسخه موجودند همان کافی است. در صورت ابهام در بخش ۱، `RNNT_OVERRIDE` مسیر مطلق بسته و `FBANK_OVERRIDE` مسیر پوشهٔ کش هستند. بخش‌های ۱ تا ۳ را به‌ترتیب اجرا کنید.

۳. سه مقدار مسیر ابتدای ۴الف را خالی بگذارید. پس از `Staging exit 0`، ۴ب را اجرا کنید. [پین‌های دور هفتم](../configs/surt_cv27_phase1/rnnt_epoch7.json) گزارش اصلی وزن برنده را هم بررسی می‌کنند. انتظار بازتولید ۷۴۱ و ۷۵۵ خطای کلمه در گام‌های ۵۴٬۸۵۲ و ۶۴٬۳۰۴ را داشته باشید. هر دو جفت ScaledAdam و Eden با ۶۴٬۳۰۴ و ۵۹٬۸۹۲ به‌روزرسانی بازیابی می‌شوند. شاخص‌های دور Eden برابر ۹ و ۶ و شاخص sampler برابر ۱۲ است. نخستین گام جدید ۶۴٬۳۰۵ است. سقف batch همان ۲۴ ثانیه می‌ماند. پس از ۵۰۰ گام و در مرز هر یک‌چهارم دور، validation و نمونهٔ ثابت train جداگانه ارزیابی می‌شوند. برآورد روی T4 پس از نصب ۳۰ تا ۴۵ دقیقه است. در توقف فنی، `RESUME_DIR` را روی پوشهٔ قبلی `epoch7.*` شامل checkpoint و `progress-01.json` یا بالاتر تنظیم و ۴الف و ۴ب را تکرار کنید. قبل از مرز اول مقدار آن خالی باشد.

۴. در بخش ۵ انتخاب وزن و روند فاصلهٔ دو WER را ببینید. طبق [بازبینی دور ششم](experiments/surt_cv27_rnnt_epoch6_2026-12-18.md) اگر هیچ وزن جدیدی کمتر از ۷۴۱ خطا نداشت، گام ۵۴٬۸۵۲ را حفظ و آموزش را متوقف کنید. فقط `rnnt-epoch7.json` را ارسال کنید. بستهٔ `PRIVATE-rnnt-epoch7-recovery.tar.gz`، وزن `PRIVATE-persian-recognizer.pt`، نسخه‌های قبلی و کش را خصوصی نگه دارید.

۵. بخش ۶ برای مرور خصوصی رونویسی‌هاست. بخش ۷ اختیاری است و پس از بخش ۳ نیز با وزن منتخب خروجی نوت‌بوک ۲۷ اجرا می‌شود. `AUDIO_INPUT` مسیر مطلق WAV تک‌گویندهٔ شخصی ۰٫۵ تا ۲۵ ثانیه است. برای خروجی جدید، `MODEL_DIR` را مسیر پوشهٔ کامل `epoch7.*` قرار دهید. این سلول با وزن منتخب و BPE فارسی رونویسی می‌کند و خروجی خصوصی دارد. صوت test را وارد نکنید. برای آزمون نهایی، معیارها، وزن، decoder و نرمال‌سازی باید تثبیت شوند و استقلال داده و مجوز اجرای test جداگانه بررسی شوند.

### مقایسهٔ وزن‌های دور پنجم و هفتم در نوت‌بوک ۲۹

۱. طبق [بازبینی دور هفتم](experiments/surt_cv27_rnnt_epoch7_2026-12-18.md) گام ۷۱٬۸۴۴ برنده است. از نوت‌بوک ۲۸ نسخهٔ خصوصی با فایل‌ها بگیرید. کل پوشهٔ `rnnt-epoch7/epoch7.QSRcYn/` شامل دو فایل `PRIVATE-val-054852.jsonl` و `PRIVATE-val-071844.jsonl`، گزارش، پوشهٔ `PRIVATE-parent` و خروجی منتخب را نگه دارید. بستهٔ بازیابی به‌تنهایی همهٔ این فایل‌ها را ندارد.

۲. در سشن فعلی، سلول مستقل `outputs/29_cv27_validation_paired_cell.txt` را اجرا کنید. در سشن تازه، خروجی نوت‌بوک ۲۸ را به [نوت‌بوک ۲۹](../notebooks/29_persian_surt_cv27_rnnt_review_kaggle.ipynb) متصل و بخش ۱ را اجرا کنید. در صورت ابهام در کشف ورودی، `RUN_DIR` مسیر مطلق پوشهٔ اجراست. این بخش با CPU و کتابخانهٔ استاندارد پایتون، بدون بازآموزی یا امتیازدهی test کار می‌کند. تغییر WER از قدیم به جدید گزارش می‌شود. مقدار منفی به نفع مدل جدید است. بازهٔ توصیفی با ۱۰٬۰۰۰ بازنمونهٔ جفت‌شده از ۱۹۴ گوینده محاسبه می‌شود.

۳. برای مقایسهٔ اختیاری صوت شخصی، در سشن فعال نوت‌بوک ۲۸ سلول `outputs/29_cv27_personal_paired_cell.txt` را اجرا کنید. در سشن تازه با GPU و اینترنت بخش‌های ۲، ۳ و ۴ را اجرا کنید. در بخش ۴ پنج ردیف مسیر مطلق WAV تک‌گویندهٔ شخصی ۰٫۵ تا ۲۵ ثانیه و متن مرجع واقعی را وارد کنید. برای رونویسی بدون امتیاز، همهٔ متن‌ها را خالی بگذارید. فایل صوتی و متن، لاگ، تنظیمات ورودی و `PRIVATE-comparison.json` را خصوصی نگه دارید. بخش ۵ اختیاری است. پنج صوت مبنای انتخاب وزن یا برآورد کیفیت عمومی نیستند.

۴. گزارش‌های قابل مرور `validation-paired.json` و در صورت اجرا `personal-paired.json` هستند. برای بازسازی سلول‌های مستقل و همگام‌سازی نوت‌بوک از ریشهٔ مخزن `python3 -B scripts/surt_cv27_phase1/make_paired_review.py` را اجرا کنید. در این مرحله به کش، آرشیو CV27، تغییر SHA یا اجرای آموزش نیازی نیست.

### مقایسهٔ Greedy و Modified Beam Search در نوت‌بوک ۳۰

۱. پس از [بازبینی نوت‌بوک ۲۹](experiments/surt_cv27_rnnt_paired_2026-12-18.md)، گام ثابت ۷۱٬۸۴۴ را با beam برابر ۴ و بدون آموزش مجدد مقایسه کنید. ورودی‌ها شامل خروجی کامل نوت‌بوک ۲۸ با پوشهٔ `epoch7.QSRcYn` و کش نوت‌بوک ۲۵ در `epoch4.c8pCp4/PRIVATE-fbank` هستند. در سشن فعال ۲۸ یا ۲۹ با GPU و محیط آماده، محتوای `outputs/30_cv27_beam_review_cell.txt` را در یک سلول Python اجرا کنید. در سشن تازه، [نوت‌بوک ۳۰](../notebooks/30_persian_surt_cv27_beam_kaggle.ipynb) و همان دو ورودی را اضافه کنید. اینترنت را برای نصب فعال کنید و بخش‌های ۱ و ۲ را اجرا کنید. آرشیو CV27، Secret و تغییر SHA لازم نیست.

۲. در بخش ۳ یا ابتدای سلول مستقل، `RUN_DIR` و `FBANK_DIR` برای کشف خودکار خالی بمانند. اگر یافت نشدند، مسیر مطلق پوشه‌های بالا را قرار دهید. برای بررسی همان پنج ضبط، `INCLUDE_PERSONAL=1` بگذارید. فایل‌های اصلی WAV باید در مسیرهای قبلی قابل دسترس باشند. در سشن فعال، سلول پوشهٔ قبلی را با هش گزارش شناسایی می‌کند. در سشن تازه، خروجی خصوصی ۲۹ و WAVها را نیز متصل کنید و `PERSONAL_DIR` را مسیر پوشهٔ `personal.*` شامل `personal-paired.json`، `PRIVATE-input.json` و `PRIVATE-comparison.json` بگذارید. اگر این ورودی‌ها در دسترس نیستند، مقدار صفر را حفظ کنید.

۳. پس از `Staging exit 0`، بخش ۴ را اجرا کنید. سلول مستقل هر دو بخش را اجرا می‌کند. برآورد اولیه روی T4 پس از نصب ۳ تا ۱۰ دقیقه است. گزارش باید متن و شناسه‌های Greedy را برای هر ۲۵۶ کلیپ و مجموع ۷۳۷ خطا از ۱٬۵۷۷ واژه بازتولید کند. هر دو decoder خروجی یکسان Encoder را دریافت می‌کنند. برای پنج ضبط اختیاری، متن‌های وزن جدید و شمار ۷۰ خطا از ۱۱۵ واژه کنترل می‌شود. در صورت خطای ورودی شخصی، گزارش validation پیش از آن ذخیره شده است. زمان decoder از کلیپ دوم و بدون هزینهٔ Encoder محاسبه می‌شود.

۴. بخش ۵ برای مرور نتیجه است. فقط `validation-beam.json` و در صورت اجرا `personal-beam.json` را ارسال کنید. مقادیر منفی اختلاف WER به سود Beam هستند. گزارش جفت‌شدهٔ گویندگان صرفاً توصیفی است. خروجی‌های خصوصی را منتشر نکنید. [تنظیمات](../configs/surt_cv27_phase1/beam_review.json) و فرمان `python3 -B scripts/surt_cv27_phase1/make_beam_review.py` برای بازتولید سلول مستقل و همگام‌سازی نوت‌بوک در مخزن موجودند.

### مقایسهٔ SpecAugment در نوت‌بوک ۳۱

۱. پس از [بازبینی Beam](experiments/surt_cv27_rnnt_beam_2026-12-18.md)، برای یک مقایسهٔ مجاز دو ادامهٔ جدا از گام ۷۱٬۸۴۴ آماده است. در سشن آمادهٔ ۳۰، متن `outputs/31_cv27_specaugment_ab_cell.txt` را در یک سلول Python اجرا کنید. در سشن تازه [نوت‌بوک ۳۱](../notebooks/31_persian_surt_cv27_specaugment_kaggle.ipynb) را با T4 و اینترنت نصب و ورودی‌های خصوصی نوت‌بوک ۲۸ شامل `epoch7.QSRcYn/PRIVATE-rnnt-epoch7-recovery.tar.gz` و کش نوت‌بوک ۲۵ شامل `epoch4.c8pCp4/PRIVATE-fbank` باز کنید. ورودی صوتی دیگر و Secret لازم نیست. بخش‌های ۱ تا ۳ محیط و مسیرها را آماده می‌کنند. در صورت ابهام مسیرها، `RNNT_OVERRIDE` و `FBANK_OVERRIDE` را تنظیم کنید.

۲. بخش ۴ هر دو اجرا را به‌ترتیب با نمایش پیشرفت شروع می‌کند. هر کدام از وضعیت یکسان هر دو جفت ScaledAdam و Eden با سقف batch معادل ۲۴ ثانیه شروع می‌شود. فایل خصوصی رونویسی پایه و ۷۳۷ خطا از ۱٬۵۷۷ واژه باید بازتولید شوند. هر شاخه ۳۰٬۴۱۱ کلیپ را یک بار می‌بیند. B روی کپی در حافظهٔ ویژگی‌های train، دو نوار زمانی هرکدام حداکثر ۳۰ فریم و ۵٪ طول و یک نوار فرکانسی ۱ تا ۸ باند را با میانگین همان کلیپ پر می‌کند. نمونه‌گیری ماسک از RNG مستقل استفاده می‌کند. این تنظیم پیشنهادی است. کش، padding، validation و پایش train تغییری نمی‌کنند. برای دو شاخه دست‌کم ۸٫۵ GiB فضای آزاد در بودجهٔ ۱۹٫۵ GB در نظر بگیرید. برآورد ۵۵ تا ۷۵ دقیقه به‌علاوهٔ ۵ تا ۱۵ دقیقه برای نصب تازه است. سقف محاسبهٔ هر شاخه سه ساعت است.

۳. اگر یک شاخه تمام شد، مسیر کامل پوشهٔ آن را در `A_DONE` یا `B_DONE` بگذارید. برای شاخهٔ قطع‌شده با حداقل `progress-01.json` و فایل‌های کامل، مسیر پوشه را در `A_RESUME` یا `B_RESUME` بگذارید. برای هر شاخه فقط یکی را تنظیم کنید. پیش از اولین ذخیره، هر دو مقدار همان شاخه خالی بمانند. در صورت شکست صرفاً گزارش نهایی، هر دو DONE را مشخص کنید. بخش‌های ۳ و ۴ را تکرار کنید. خروجی قبلی حذف نشود.

۴. بخش ۵ برای مرور است. فقط `specaugment-ab.json` را بفرستید. هر دو پوشهٔ `epoch8-A.*` و `epoch8-B.*` در `rnnt-epoch8/` را با Save Version خصوصی همراه فایل‌ها نگه دارید. هر کدام دارای گزارش، وزن منتخب و بستهٔ مستقل `PRIVATE-rnnt-epoch8-recovery.tar.gz` است. کش جدا می‌ماند. مقایسهٔ اصلی روی آخرین گام مشترک است. برای بازسازی از [تنظیمات](../configs/surt_cv27_phase1/rnnt_epoch8.json) و `python3 -B scripts/surt_cv27_phase1/make_specaugment.py` استفاده کنید.

### بازبینی گویندگان تازهٔ dev در نوت‌بوک ۳۲

۱. پس از [بازبینی SpecAugment](experiments/surt_cv27_rnnt_specaugment_2026-12-18.md)، هر دو پوشهٔ کامل `epoch8-A.dWOsJF` و `epoch8-B.Ye5Vot` در `rnnt-epoch8`، آرشیو خصوصی `cv27-download` و سه دفترچهٔ مواجهه از `surt-mini-1b-20261119-d` لازم‌اند. دو آرشیو بازیابی به‌تنهایی کافی نیستند. در سشن فعال سلول `outputs/32_cv27_dev_review_cell.txt` را پس از اتصال ورودی‌ها در Python اجرا کنید. در سشن تازه، [نوت‌بوک ۳۲](../notebooks/32_persian_surt_cv27_dev_review_kaggle.ipynb) را با T4 و اینترنت برای نصب و خروجی کامل سشن ۳۱ وارد و بخش‌های ۱ تا ۵ را به‌ترتیب اجرا کنید. در صورت نیاز در بخش ۳ مسیر پوشهٔ مشترک هر دو شاخه را در `RUN_ROOT`، مسیر آرشیو را در `ARCHIVE_FILE` و ریشهٔ سه فایل را در `MINI_ROOT` وارد کنید.

۲. زمان تخمینی ۱۵ تا ۳۵ دقیقه به‌علاوهٔ ۵ تا ۱۵ دقیقه برای نصب تازه است. سقف زمان کنترل‌شده ۹۰ دقیقه و فضای آزاد لازم ۲ GiB با سقف ۱ GiB برای MP3های موقت است. آرشیو در محل هش می‌شود. از میان ردیف‌های dev پس از بررسی شناسهٔ گوینده، منبع، هش فایل و صوت با train، validation اولیه و مواجهه‌های mini، تا ۲٬۰۴۸ کلیپ به‌صورت نوبتی از گویندگان انتخاب می‌شوند. ترکیب نمونه با validation قبلی فرق دارد. اختلاف هر دو مدل روی همین نمونه ملاک است. هیچ وزنی به‌روزرسانی نمی‌شود و test امتیاز نمی‌گیرد.

۳. فقط `dev-review.json` را ارسال کنید. فهرست داده و متن‌های خصوصی کنار گزارش می‌مانند. ورودی‌های ۳۱ را جداگانه حفظ کنید. [تنظیمات](../configs/surt_cv27_phase1/dev_review.json) و فرمان `python3 -B scripts/surt_cv27_phase1/make_dev_review.py` برای بازتولید نوت‌بوک و سلول مستقل در دسترس‌اند.

<a id="cv27-error-review"></a>

### بررسی خطاهای دو نمونه با سلول ۳۳

۱. در ادامهٔ سشن ۳۲ با خروجی کامل ۳۱، محتوای `outputs/33_cv27_dev_error_review_cell.txt` را یکجا در سلول Python اجرا کنید. در نشست تازهٔ خصوصی، خروجی هر دو اجرا را متصل کنید. CPU و کتابخانهٔ استاندارد Python کافی‌اند. زمان برآوردی ۱۰ ثانیه تا دو دقیقه است. برای ساخت مجدد متن سلول از [سورس](../scripts/surt_cv27_phase1/dev_error_review.py) و [تنظیمات](../configs/surt_cv27_phase1/dev_error_review.json)، فرمان `python3 -B scripts/surt_cv27_phase1/dev_error_review.py` را در ریشهٔ مخزن به کار ببرید.

۲. مسیرها پیش‌فرض خالی‌اند. در صورت ابهام `DEV_DIR` را به خود پوشهٔ `dev.eHGraT` شامل گزارش، `PRIVATE-dev.jsonl` و `PRIVATE-dev-predictions.jsonl` و `RUN_ROOT` را به پوشهٔ `rnnt-epoch8` شامل هر دو شاخه بدهید. سلول فایل‌های `rnnt-epoch8.json` و `PRIVATE-val-079386.jsonl` هر دو و `PRIVATE-parent/freeze/{train,validation}.jsonl` از B را می‌خواند. هش گزارش‌ها و فهرست‌ها، شناسه‌ها، متن مرجع و بازتولید شمار خطاها کنترل می‌شود.

۳. فقط `dev-error-review.json` را بفرستید. در هر نمونه، WER و CER با شمار خطا و مخرج، WER با وزن برابر برای هر گوینده، طول جمله، تکرار متن و واژه‌های دیده‌نشده در متن نرمال‌شدهٔ train گزارش می‌شود. طبقه‌های فراوانی واژه صفر، یک تا پنج و شش بار یا بیشتر هستند. `frequency_mix_pp` سهم تغییر نسبت واژه‌های هر طبقه و `within_frequency_pp` سهم تغییر نرخ حذف و جایگزینی در همان طبقه‌ها را با میانگین متقارن دو نمونه نشان می‌دهد. جمع آن دو با `insertion_gap_pp` اختلاف WER دو نمونه را به واحد درصد می‌دهد. این تفکیک توصیفی است. واژهٔ دیده‌نشده می‌تواند با چند قطعهٔ معتبر BPE ساخته شود.

<a id="cv27-validated"></a>

### سلول ۳۳ب و ممیزی validated پیش از آزمایش سرعت

۱. در سشن خصوصی فعلی یا تازه با CPU، فقط ورودی `cv27-download` را وصل کنید. محتوای `outputs/33b_cv27_validated_audit_cell.txt` را در یک سلول Python اجرا کنید. در صورت ابهام در کشف مسیر، `ARCHIVE_FILE` را به فایل اصلی `.tar.gz` تنظیم کنید. برآورد اولیه ۵ تا ۱۵ دقیقه است. در صورت ناقص بودن مدت‌های رسمی، خواندن مجدد آرشیو برای بررسی سرآیندهای MP3 زمان بیشتری می‌برد. بازسازی فایل سلول با `python3 -B scripts/surt_cv27_phase1/validated_audit.py` انجام می‌شود. [سورس](../scripts/surt_cv27_phase1/validated_audit.py)

۲. در `validated-audit.json`، بخش `membership.train` پوشش مسیرهای رسمی train در validated و سازگاری شناسهٔ گوینده و متن نرمال‌شده را ثبت می‌کند. مجموعه‌های رسمی train، dev و test زیرمجموعهٔ کلیپ‌های تأییدشده‌اند. ساعت‌ها از `clip_durations.tsv` یا سرآیند فایل به دست می‌آیند و ممکن است با مدت اندازه‌گیری‌شده از صوت decodeشده متفاوت باشند. [تعریف تقسیم‌ها](https://common-voice.github.io/common-voice-docs/en/datasets/) · [طرح فایل‌ها](https://github.com/common-voice/cv-dataset/blob/main/datasets/scripted-speech/README.md)

۳. در `pools` مقدار `outside_official_paths` موجودی اولیهٔ خارج از سه فهرست رسمی است. `new_speakers` گوینده‌های خارج از هر سه بخش و `existing_train_speakers` ضبط‌های اضافهٔ گوینده‌های آشنا را پس از حذف گویندگان dev و test، فایل‌های غایب، MP3های یکسان، موارد مبهم، متن خالی و مدت خارج از ۰٫۵ تا ۲۴ ثانیه می‌شمارند. `combined` جمع این دو است. زیرمجموعه‌های دارای شرط عدم تکرار متن جداگانه گزارش می‌شوند. تطبیق test صرفاً برای کنترل هم‌پوشانی است. بررسی بازکدگذاری، سابقهٔ مواجهه، کیفیت صوت و برچسب‌های BPE پیش از هر تصمیم دربارهٔ گسترش train باقی می‌ماند. فقط گزارش تجمیعی را بفرستید.

<a id="cv27-candidates"></a>

### سلول ۳۳C و آماده‌سازی ضبط‌های گویندگان جدید

۱. یک سشن خصوصی CPU با دست‌کم ۲ GiB فضای آزاد و ورودی اصلی `cv27-download` آماده کنید. اگر در دسترس است، `surt-mini-1b-20261119-d` را هم برای تطبیق سه دفترچهٔ مواجهه متصل کنید. نتیجهٔ بدون دفترچه‌ها بررسی کامل سوابق را پوشش نمی‌دهد. سلول از محیط سازگار `/tmp/surt-cv27-venv` استفاده می‌کند. در صورت نبود آن، اینترنت را برای نصب موقت Python 3.12.10 و بسته‌های CPU پین‌شده فعال کنید.

۲. فایل `outputs/33c_cv27_validated_candidates_cell.txt` را یکجا در سلول Python اجرا کنید. در اولین اجرا `ARCHIVE_FILE` و `MINI_ROOT` خالی باشند. در صورت نیاز اولی مسیر فایل tar.gz و دومی ریشهٔ سه دفترچه است. بازسازی متن سلول از ریشهٔ پروژه با `python3 -B scripts/surt_cv27_phase1/make_validated_candidates.py` انجام می‌شود. [سورس](../scripts/surt_cv27_phase1/validated_candidates.py) · [تنظیمات](../configs/surt_cv27_phase1/validated_candidates.json)

۳. انتظار بازتولید ۹٬۴۸۵ ضبط از ۵۵ گوینده و ۸٫۳۶۵۴۱ ساعت متادیتا را داریم. آرشیو دو بار خوانده می‌شود. بار اول پین‌ها و انتخاب گروه کنترل می‌شود. بار دوم هش waveform با صوت‌های سه بخش رسمی و ضبط‌های پیشنهادی تطبیق داده می‌شود. پردازش Dev و Test فقط برای بررسی هم‌پوشانی است. BPE فارسی و ظرفیت فریم‌ها برای گروه پیشنهادی کنترل می‌شود. زمان تخمینی ۱۰ تا ۲۵ دقیقه به‌علاوهٔ ۲ تا ۵ دقیقه برای محیط تازه است. سقف پردازش یک ساعت است.

۴. پوشهٔ `validated-candidates/new-speakers.*` شامل `PRIVATE-clips`، `PRIVATE-candidates.jsonl`، توکنایزر، لاگ و گزارش را با Save Version with Files خصوصی نگه دارید. ردیف‌های فهرست، ضبط‌های پیشنهادی را تعیین می‌کنند. فقط `validated-candidates.json` را برای مرور ارسال کنید. مقادیر `retained`، `top_speaker_share`، `top_five_share`، `official_waveform_failures` و `verified_mini` را قبل از تغییر مجموعهٔ آموزش بررسی کنید. سلول وزن مدل یا فهرست فریز‌شدهٔ قبلی را تغییر نمی‌دهد.

<a id="cv27-speed"></a>

### سلول ۳۴ و تغییر سرعت صوت train در شاخهٔ C دور هشتم

این پروتکل آماده و به تصمیم فعلی کاربر فعلاً به تعویق افتاده است. شاهدی از اجرای آن دریافت نشده است.

۱. از سشن خصوصی نوت‌بوک ۳۲ با یک T4 و دست‌کم ۸ GiB فضای آزاد استفاده کنید. در سشن تازه، خروجی کامل ۳۱ شامل `epoch8-A.dWOsJF/PRIVATE-parent`، خروجی ۳۲ شامل پوشهٔ کامل `dev.eHGraT` و آرشیو اصلی `cv27-download` را وصل کنید. فقط بخش‌های ۱ و ۲ [نوت‌بوک ۳۲](../notebooks/32_persian_surt_cv27_dev_review_kaggle.ipynb) را با اینترنت اجرا کنید. در سشن آماده، مستقیماً به سلول ۳۴ بروید.

۲. تمام `outputs/34_cv27_speed_trial_cell.txt` را در یک سلول Python اجرا کنید. در صورت ابهام در کشف ورودی‌ها، `A_DIR` خود پوشهٔ `epoch8-A.dWOsJF`، `DEV_DIR` خود پوشهٔ `dev.eHGraT` و `ARCHIVE_FILE` فایل اصلی tar.gz است. ساخت مجدد متن سلول از ریشهٔ مخزن با `python3 -B scripts/surt_cv27_phase1/make_speed_cell.py` انجام می‌شود. [تنظیمات](../configs/surt_cv27_phase1/rnnt_speed.json) · [پردازش و مقایسه](../scripts/surt_cv27_phase1/speed_review.py)

۳. سلول از گام ۷۱٬۸۴۴ داخل شاخهٔ A هر دو جفت ScaledAdam و Eden را بازیابی می‌کند. ابتدا ۷۳۷ خطا از ۱٬۵۷۷ واژهٔ validation ثابت بازتولید می‌شود. یک بار ۳۰٬۴۱۱ کلیپ با ترتیب و ۷٬۵۴۲ به‌روزرسانی مشابه A آموزش می‌بینند. برای هر کلیپ train از سرعت‌های ۰٫۹، ۱ و ۱٫۱ یکی با seed ثابت انتخاب می‌شود. تغییر با بازنمونه‌گیری موج ۱۶ کیلوهرتزی قبل از Fbank اعمال می‌شود و زیر و بمی را هم تغییر می‌دهد. برای رعایت سقف ۲۴ ثانیه و ظرفیت خروجی، بعضی انتخاب‌ها به سرعت اصلی برمی‌گردند. شمار نهایی در `speed_tenths` ثبت می‌شود. SpecAugment خاموش است. ارزیابی، پایش train و انتخاب وزن با صوت اصلی انجام می‌شوند. وزن منتخب validation کوچک و وزن پایانی هر دو حفظ می‌شوند.

۴. برآورد پس از نصب روی T4 حدود ۴۵ تا ۷۰ دقیقه است. فضای کاری طبق سقف ۱۹٫۵ میلیارد بایت کنترل می‌شود. پس از کپی والد حداقل ۷ GiB و پس از استخراج حداقل ۴ GiB لازم است. بررسی هش و استخراج آرشیو پیش از حرکت نوار آموزش چند دقیقه طول می‌کشد. زمان مجاز محاسبات ۱۰٬۸۰۰ ثانیه است. پیشرفت آموزش و سپس بازسنجی ۲٬۰۴۸ کلیپ در خروجی دیده می‌شود. اگر اجرا پس از ثبت `progress-01.json` یا بالاتر متوقف شد، با همان ورودی‌ها `RESUME_DIR` را به پوشهٔ اجرای قبلی بدهید و سلول را تکرار کنید. با `progress-05.json` و checkpointهای لازم، گام آموزشی تکرار نمی‌شود. قبل از مرز اول مقدار آن خالی باشد.

۵. در `speed-trials/speed-C.*` فایل‌های `speed-review.json` و `rnnt-epoch8.json` را برای مرور ارسال کنید. مقایسهٔ اصلی پایان C با پایان A روی همان dev و بازهٔ جفت‌شدهٔ گویندگان است. وزن‌های منتخب و پایانی، `PRIVATE-rnnt-epoch8-recovery.tar.gz`، پوشه‌های ورودی و خروجی کامل را خصوصی حفظ کنید. در صورت خطا، لاگ `speed-trial.log` یا `stage.log` را بررسی کنید.

<a id="cv27-expanded"></a>

### سلول ۳۵ و آموزش با ضبط‌های تازه

تا ۲۰۲۶-۱۲-۲۲ چهار دور این پروتکل با موفقیت تکمیل شده‌اند. پوشه‌های `epoch-01.ssL9Bv`، `epoch-02.A0AUfe`، `epoch-03.nGplT4` و `epoch-04.mNX4Gx` و بسته‌های بازیابی آن‌ها حفظ شوند. گام‌های ۱۰۰٬۳۶۲ و ۱۰۹٬۸۸۱ دو نامزد اصلی‌اند. برای مرحلهٔ بعد به [فهرست دقیق checkpointها](experiments/surt_cv27_phase1_status_2026-12-22.md#checkpoint-registry) مراجعه کنید. دستورهای زیر برای بازتولید تاریخی این چهار دور باقی مانده‌اند. اجرای دور پنجم در برنامهٔ فعال فعلی قرار ندارد.

۱. از خروجی خصوصی ۳۳C با **Save Version with Files** نسخه بگیرید. اگر محیط GPU نوت‌بوک ۳۲ برقرار است و فضای آزاد دارید، در همان سشن ادامه دهید. در نشست خصوصی تازه با یک T4 و اینترنت برای نصب، فقط بخش‌های ۱ و ۲ [نوت‌بوک ۳۲](../notebooks/32_persian_surt_cv27_dev_review_kaggle.ipynb) را اجرا کنید. SHA همان `62ea30a99e621c26b2f73b275207b2b8705ceead` است. اجرای ۳۴، اتصال mini، کش Fbank، Secret و دریافت مجدد پیکره لازم نیست.

۲. این چهار ورودی باید در working یا input در دسترس باشند. برای مسیرهای تکراری یا پیدا نشده، متغیر همان سطر را در ابتدای سلول تنظیم کنید.

| متغیر | ورودی |
|---|---|
| `A_DIR` | پوشهٔ کامل `epoch8-A.dWOsJF` از خروجی ۳۱ با گزارش و `PRIVATE-parent` شامل وزن گام ۷۱٬۸۴۴، گزارش دور هفتم و فهرست‌ها |
| `DEV_DIR` | پوشهٔ `dev.eHGraT` از ۳۲ با `dev-review.json`، `PRIVATE-dev.jsonl` و `PRIVATE-dev-predictions.jsonl` |
| `CANDIDATE_DIR` | پوشهٔ `new-speakers.m9mmdw_p` از ۳۳C با `validated-candidates.json` و `PRIVATE-candidates.jsonl` |
| `ARCHIVE_FILE` | فایل اصلی فارسی CV27 با پسوند tar.gz از `cv27-download` |

۳. با حداقل ۸ GiB آزاد در شروع، تمام `outputs/35_cv27_expanded_train_cell.txt` را در یک سلول Python بگذارید. `EXPANDED_EPOCH = 1` و مسیرهای اختیاری خالی باشند. هر اجرا یک گذر مستقل از نظر ذخیره‌سازی دارد. نام پوشه مانند `/kaggle/working/surt-cv27-phase1/rnnt-expanded/epoch-01.XXXXXX` است. ساخت متن از سورس با `python3 -B scripts/surt_cv27_phase1/make_expanded_cell.py` انجام می‌شود. [تنظیمات](../configs/surt_cv27_phase1/rnnt_expanded.json) · [کنترل داده و مقایسه](../scripts/surt_cv27_phase1/expanded_train.py)

۴. سلول فهرست اصلی را ثابت نگه می‌دارد، برچسب‌ها را با BPE پین‌شده بازسازی و فهرست جداگانهٔ ۳۹٬۸۹۶ کلیپی ایجاد می‌کند. صداهای لازم از آرشیو متصل استخراج می‌شوند. پس از کپی والد، ۷ GiB برای استخراج اولیه و پس از استخراج ۴ GiB برای ادامه لازم است. در دورهای بعد یک پوشهٔ صوتی کامل از اجرای قبلی دوباره استفاده می‌شود. اگر فضای کافی نیست نسخهٔ خصوصی خروجی را به سشن تازه وصل کنید. برآورد روی T4 پس از نصب ۵۵ تا ۹۰ دقیقه برای دور اول و ۴۵ تا ۷۵ دقیقه برای دور بعد با صوت موجود است. سقف محاسبه پس از آماده‌سازی ۱۰٬۸۰۰ ثانیه است. برای نصب ۵ تا ۱۵ دقیقه جدا در نظر بگیرید.

۵. دور اول باید در گام ۷۱٬۸۴۴ با WER برابر ۴۶٫۷۳٪ روی ۲۵۶ کلیپ آغاز شود. بعد از هر بازه، خطای validation، پایش همان ۲۵۶ کلیپ Train، checkpoint و تأیید بارگذاری ثبت می‌شود. سقف هر batch برابر ۲۴ ثانیه است. پس از ذخیرهٔ دور کامل، ارزیابی dev روی ۲٬۰۴۸ کلیپ برای گام ۷۹٬۳۸۶ و گام پایانی انجام می‌شود. در دورهای بعد فقط پایان دور روی dev سنجیده می‌شود. معیارها و محدودیت‌ها در [گزارش ۳۳C](experiments/surt_cv27_validated_candidates_2026-12-20.md) آمده‌اند.

۶. فقط `rnnt-expanded.json` و `expanded-review.json` را برای مرور ارسال کنید. تمام خروجی، از جمله `PRIVATE-expanded-recovery.tar.gz`، وزن منتخب `PRIVATE-persian-recognizer.pt`، checkpointهای کامل، فهرست‌ها و پیش‌بینی‌های متنی را خصوصی حفظ کنید. برای ادامهٔ عادی پس از بررسی نتیجه فقط مقدار `EXPANDED_EPOCH` را یک واحد افزایش دهید. آخرین checkpoint کامل دور قبلی با هر دو ScaledAdam و Eden بارگذاری می‌شود. در سشن تازه چهار ورودی اصلی و پوشهٔ کامل دور قبل را متصل کنید. اگر چند اجرای کامل برای دورهٔ قبل دارید، `PREVIOUS_DIR` را روی پوشهٔ منتخب همان دور بگذارید.

۷. اگر اجرا قطع شد، شمارهٔ دور را ثابت نگه دارید. اگر `progress-01.json` یا بالاتر ذخیره شده است، در `RESUME_DIR` مسیر مطلق همان پوشهٔ نیمه‌کاره را بگذارید. اجرا در پوشه‌ای تازه از آخرین مرز ذخیره‌شده ادامه می‌یابد. اگر صرفاً ارزیابی dev قطع شده باشد، گذر کامل تکرار نمی‌شود. در صورت توقف محافظ فروپاشی، ابتدا گزارش را بررسی کنید. قبل از رفتن به دور بعد `RESUME_DIR` را خالی کنید. خطاها در `stage.log` و `expanded-train.log` هستند.

<a id="cv27-manual-review"></a>

### سلول ۳۶ و بازبینی شنیداری خطاهای فارسی

۱. از همان سشن خصوصی دور چهارم استفاده کنید یا خروجی خصوصی کامل `rnnt-expanded/epoch-04.mNX4Gx` را همراه cache صوت دور اول در input وصل کنید. در صورت نبود صوت، آرشیو متصل CV27 برای استخراج فقط کلیپ‌های پنل Dev کافی است. خروجی `dev.eHGraT` نوت‌بوک ۳۲ متن قبل از نرمال‌سازی و هش هر MP3 را برای کنترل تکمیلی دارد.

۲. تمام محتوای `outputs/36_cv27_manual_dev_review_cell.txt` را در یک سلول Python اجرا کنید. نسخهٔ اصلی همان [فایل Python مستقل](../scripts/surt_cv27_phase1/manual_dev_review_cell.py) است. GPU یا محیط آموزش لازم نیست. `OFFSET=0` و `PAGE_SIZE=50` اولین ۵۰ مورد از بالاترین WER را نمایش می‌دهند. برای صفحه‌های بعد offset را به ۵۰، ۱۰۰ و ... تغییر دهید. در صورت ابهام در مسیر، از `RUN_DIR`، `AUDIO_DIR`، `DEV_DIR` و `ARCHIVE_FILE` استفاده کنید.

۳. ورودی رونویسی `PRIVATE-expanded-dev-109881.jsonl` با هش پین‌شدهٔ گزارش دور چهارم بررسی می‌شود. مجموع WER/CER اولیه باید ۵۶٫۱۳٪ و ۲۲٫۰۹٪ باشد. WER پس از تبدیل نیم‌فاصله به فاصله و WER/CER پس از حذف نیم‌فاصله صرفاً تحلیل حساسیت هستند. صوت و دو متن برای تشخیص خطاهای واقعی بازشناس، تفاوت رسم‌الخط، اشکال مرجع و کیفیت صوت پخش و نمایش داده می‌شوند. نمونه‌های دارای WER بالا برای کشف الگوهای خطا مناسب‌اند و میزان شیوع آن الگوها باید جداگانه اندازه‌گیری شود.

۴. کاربر اجرای این سلول را تأیید کرده است. آمار حساسیت و مشاهدات شنیداری هنوز دریافت نشده‌اند. همهٔ صوت‌ها و رونویسی‌ها در سشن خصوصی حفظ شوند. [توضیح تشخیصی در گزارش جامع](experiments/surt_cv27_phase1_status_2026-12-22.md#manual-review).

### مسیر بعدی پژوهش

Continual Fine-tuning به پیشنهاد استاد راهنما و تأیید کاربر با شروع از وزن اصلی انگلیسی انجام خواهد شد. جزئیات منابع انتخاب‌شده، استفاده از خروجی خصوصی آرشیو CV27، واژگان، بودجهٔ مبتنی بر ساعات واقعی، Replay و Forgetting Measure در [راهنمای فعال](PERSIAN_SURT_CONTINUAL_FINETUNING_FA.md) ثبت شده‌اند. آماده‌سازی داده و ساخت tokenizer و baseline گام‌های پیش از آموزش‌اند. وزن‌های فارسی قبلی برای این مسیر جدید والد آموزش نیستند. checkpoint کامل هر دو نامزد و پنل‌های توسعه و فهرست Test را حفظ کنید. بازبینی فعلی فاقد تغییر وزن است.

## بازتولید تاریخی نشست تازهٔ نوت‌بوک ۱۸ با receipt کامل

1. نوت‌بوک Kaggle خصوصی، یک GPU و اینترنت را آماده کنید. برای checkout از SHA کامل commit پوش‌شدهٔ فاز ۱ استفاده کنید. خروجی cv27-download را با Add Input وصل کنید و سلول پیدا کردن آرشیو را اجرا کنید. برای مرحلهٔ checkout، مقدار `ALLOW_SETUP = True` را در سلول تنظیمات قرار دهید و همان سلول را دوباره اجرا کنید. در صورت خطا، سلول checkout نام مرحله، مسیر لاگ و ۲۵ خط آخر آن را چاپ می‌کند. در همان سشن می‌توانید سلول «نمایش خطای checkout در صورت توقف» را هم اجرا کنید. اگر checkout ناقص باشد یا فایل‌های رهگیری‌شدهٔ Icefall تغییر کرده باشند، یک checkout تازه در مسیر موقت کنار آن ساخته می‌شود. پس از تطبیق SHA و بررسی تمیز بودن checkout تازه، مسیر قبلی در پوشهٔ `.preserved.*` نگه داشته می‌شود و checkout معتبر در مسیر اصلی قرار می‌گیرد. اگر fetch اولیه شکست بخورد، Git یک بار دریافت همان SHA را با HTTP/1.1 تکرار می‌کند. ممیزی وزن و آماده‌سازی را هر کدام بعد از مجوز مربوط روشن کنید. Python 3.12.10، uv 0.8.22، Torch/torchaudio 2.3.1+cu121، k2 و kaldifeat از freeze Base پین می‌شوند. محیط ایزوله زیر `/tmp` است. مسیر داده و اجرای خصوصی `/kaggle/working/surt-cv27-phase1` است.
2. سلول ممیزی باید `audit.json` و reload موفق warm start را تولید کند. سپس تأیید SHA-256 آرشیو متصل و آماده‌سازی داده را انجام دهید. فایل شواهد و receipt gate را قبل از فعال کردن freeze در مسیر خصوصی قرار دهید. اگر شواهد آماده نیست، `data-audit.json` را برای مرور بردارید و آموزش را متوقف نگه دارید.
3. نوبت اول `STOP_STEP=1` اجرا می‌شود. نتیجهٔ گام صفر و یک روی validation مشترک و update واقعی را بازبینی کنید. بستهٔ مرور و بازیابی را از سلول پایانی بگیرید. برای ادامه یک attempt تازه با `STOP_STEP=500` و `RESUME_PT` گام یک بسازید؛ `AUDIT_DIR` و `FROZEN_DIR` به attempt قبلی اشاره می‌کنند. با تغییر SHA، سلول تنظیمات یک شناسهٔ تلاش تازه می‌سازد. برای تکرار مرحله با همان SHA، یک شناسهٔ تازه در `ATTEMPT_OVERRIDE` وارد کنید و تنظیمات را دوباره اجرا کنید. هر مرحله پوشهٔ خروجی یکتا دارد و اجرای دوبارهٔ یک مرحله با همان شناسه، نتیجهٔ قبلی را جایگزین نمی‌کند.
4. در نشست تازه برای resume همان SHA و مسیر `PRIVATE-recovery.tar.gz` را تنظیم کنید. از `bundle-index.json` مقدار `latest`، `audit` و `frozen` را با پیشوند ریشهٔ فاز وارد کنید. اتصال آرشیو CV27 با SHA صحیح، سپس restore و restore-clips. استخراج مجدد مسیر نسبی basename را به clip cache جدید وصل و هش تمام کلیپ‌های فریز‌شده را کنترل می‌کند. resume state، شمار optimizer step، RNG پایتون و Torch/CUDA و ترتیب batch را بازمی‌گرداند. نتیجهٔ restore و اولین update ادامه را در `fit.json` بررسی کنید.

## بودجه و پروتکل ارزیابی آغازین نوت‌بوک ۱۸

| بخش | بودجه یا شاهد |
| --- | --- |
| داده و زمان CPU | آرشیو کامل ۱۰٫۴۶ GiB، deadline دریافت ۲ ساعت. استخراج سه split رسمی فقط برای manifestهای همین کار، ۴ worker برای بررسی CPU، مهلت آماده‌سازی ۴ ساعت. مدت‌های خط‌خورده و نزدیک آستانه در manifest خصوصی ثبت می‌شوند. |
| دیسک | پیش از دانلود دست‌کم اندازهٔ آرشیو به‌علاوهٔ ۵ GiB فضای آزاد پس از setup. استخراج در زمان کمبود فضای آزاد ۲ GiB متوقف می‌شود. محیط در filesystem موقت و بستهٔ بازیابی شامل checkpointهاست. اگر فضای working کافی نیست، آرشیو کامل را از mount خصوصیِ مجاز بخوانید. آرشیو ناموفق و cache سابق حفظ می‌شوند. |
| GPU | یک GPU، FP32، حداکثر ۴ کلیپ در batch، ۵۰۰ update در اجرای اولیه، سقف ۴ ساعت برای هر فراخوان fit و ۳۰ دقیقه برای هر validation. ۵۰۰ گام حداکثر ۲٬۰۰۰ ارائهٔ کلیپ train دارد. تمام train واجد شرایط در pool است و اجرای اول یک epoch کامل را تضمین نمی‌کند. |
| پذیرش فنی | finite هر دو loss و norm گرادیان، تغییر غیرصفر یک پارامتر با gradient واقعی، strict reload سریال‌شده، یک گام resume در فرایند تازه با شمار optimizer درست. خطای معماری یا nonfinite اجرا را برای بررسی متوقف می‌کند. |
| شاهد یادگیری | در گام‌های ۰، ۱، ۱۰۰، ۲۵۰ و ۵۰۰ و انتهای هر run مجاز، scorer و greedy Icefall با حداکثر یک نماد در فریم ثابت‌اند. transcript با همان BPE decode و نرمال می‌شود. WER جمع فاصلهٔ ویرایشی کلمات تقسیم بر کلمات مرجع، CER همان نسبت برای کدپوینت‌ها پس از حذف فاصله است. خطاها و اندازهٔ مخرج ثبت می‌شوند. `fit.json` loss آموزش و validation بر حسب utterance، optimizer steps، زمان و peak GPU allocated/reserved را دارد. انتخاب بین گام‌های آموزش‌دیده بر اساس کمترین WER، سپس CER و سپس گام زودتر است. |
| قضاوت کیفیت | مقایسهٔ ثابت گام صفر و مدل منتخب روی validation واقعی، با شمار خطا و مخرج. پذیرش به بازبینی و معیار کیفیت توافق‌شده وابسته است. پس از پایان سقف گام و تصویب انتخاب، فرمان `final-test` با مسیر آخرین checkpoint، audit، frozen و clips و مجوز جدا، منتخب validation را یک بار روی test رسمی فریز‌شده می‌سنجد. |

در محدودیت زمان یا قطع سشن، آخرین checkpoint دارای `checkpoint-*.json` و SHA معتبر نقطهٔ ادامه است. step نهایی در `fit.json` ممکن است بعد از آخرین step قابل بازیابی باشد. یک فراخوان بعدی پوشهٔ attempt تازه دارد. مرحلهٔ `final-test` همان روش normalization، decoder و loss را به کار می‌برد و برای تصمیم انتخاب checkpoint استفاده نمی‌شود.

## خروجی و حریم داده

فرمان‌ها، SHA پروژه و upstream، محیط، seed، precision، config، هویت manifest و ورودی checkpoint در receiptها ثبت می‌شوند. هر سلول شل با `%%bash` محیط و لاگ مستقل دارد و exit code را حفظ می‌کند. سلول تأیید آرشیو، فایل متصل را در محل می‌خواند و دریافت مجدد یا Secret API ندارد.

- `review.tar.gz`: شاخص SHA، خلاصهٔ عمومی داده و اجرای فنی، انتقال/خروجی پارامترها، نتایج validation و آمار optimizer. خروجی‌های طولانی سلول در `logs/<attempt>/` می‌مانند.
- `PRIVATE-recovery.tar.gz`: بستهٔ بالا به‌همراه warm start، baseline، منتخب و آخرین training checkpoint، state optimizer/RNG، tokenizer، handoff و manifestهای خصوصی در مسیرهای نسبی اصلی. آرشیو رسمی/کلیپ‌ها و شواهد خام gate جداگانه با شرایط MDC نگهداری می‌شوند. هر دو SHA در `bundle-index.json` هستند. [راهنمای آرتیفکت‌ها](KAGGLE_SURT_ARTIFACTS_FA.md)

در گزارش پیاده‌سازی اولیهٔ نوت‌بوک ۱۸، ممیزی محلی شامل سورس واقعی Icefall در revision پین‌شده، قرارداد هدف و loss، هش و شناسهٔ کامل هر BPE، JSON نوت‌بوک و syntax پایتون و هر سلول شل بود. دریافت پیکره، نصب در Kaggle، decode صوت، بارگذاری checkpoint، تست، آموزش و بازیابی عملی در این تحویل اجرا نشده‌اند. قیود freeze و receipt بالا مربوط به همان مسیر آغازین‌اند. برای وضعیت فعلی به [گزارش جامع](experiments/surt_cv27_phase1_status_2026-12-22.md) و بخش سلول ۳۶ مراجعه کنید.
