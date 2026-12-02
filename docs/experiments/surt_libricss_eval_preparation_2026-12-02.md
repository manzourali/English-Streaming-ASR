# آماده‌سازی مستقل English LibriCSS evaluation

به‌روزرسانی وضعیت در ۲۰۲۶-۱۲-۰۳: اجرای مستقل
`en-libricss-20261202T211112-b06011` با ۲۸ نمونه و بازبینی شنیداری کاربر برای هدف فنی
محدود پذیرفته شد؛ [گزارش پذیرش](surt_libricss_eval_review_2026-12-03.md).
متن زیر سابقهٔ آماده‌سازی/توسعه است و جای گزارش اجرای موفق را نمی‌گیرد.

این سند گزارش اجرا یا کیفیت ASR نیست. در این تغییر فقط کد، منابع کوچک upstream و شواهد
ذخیره‌شده بررسی شده‌اند؛ تست، صوت، وزن و inference محلی اجرا نشده‌اند. اجرا مخصوص Kaggle
است. [runbook مستقل](../KAGGLE_SURT_LIBRICSS_EVAL_RUNBOOK_FA.md) و
[قرارداد ورودی](../SURT_LIBRICSS_EVAL_INPUT_CONTRACT_FA.md) پیش‌نیازهای اجرا را مشخص می‌کنند.

## بازبینی وضعیت قبلی

`master_prompt.md`، roadmap، feasibility، pins و تمام ماژول‌های `scripts/surt_base/`
مرور شدند. شواهد `outputs/surt-base-1a-review/` شامل command، result، checkpoint-contract،
source-evidence و review-status هستند. review-status آن snapshot تاریخیِ قبل از تأیید
کاربر است؛ پذیرش ثبت‌شدهٔ 1A در master/roadmap مبناست. 1A دو clean از LibriSpeech
test-clean و یک mixture داشت؛ LibriCSS واقعی نبود و whole-batch greedy بود.

گزارش مرحلهٔ ۲ و summaries اجرای `pilot2-20261202-b` مرور شدند؛ gate همچنان OPEN است.
پنج مانع سلامت MP3، continuity گوینده، exposure history، تکرار بازکدگذاری‌شده و کران پایین
ترافیک تاریخی با این ارزیابی انگلیسی رفع نمی‌شوند. هیچ سند، snapshot یا خروجی پیشین
تغییر نکرده است. runbook 1C-B و قرارداد آن مرجع مستقل streaming پذیرفته‌شده باقی می‌مانند.

| جزء | موجود | استفاده در فاز جدید |
| --- | --- | --- |
| وزن/tokenizer رسمی Base | سه SHA256 در pins 1A، strict-loading در runtime قدیمی | cache فقط در صورت تطبیق hash؛ کنترل هویت تک‌تک ۵۰۰ piece، blank=0 و unk=2، strict=True |
| معماری Base و context | argv ثبت‌شدهٔ 1A و recipe پین‌شده | همان DPRNN/Zipformer/LSTM؛ decode chunk=32، left chunks=4، B=1 و FP32 |
| frontend واقعی | kaldifeat ۸۰بعدی در pretrained و Lhotse | کلاس واقعی Lhotse با همان پیش‌فرض‌ها و SDM loudness recipe؛ بدون feature ساختگی |
| inference 1A | runner محدود به سه فایل و greedy | adapter مستقل به اجزای واقعی mask/encoder/joint و decoder upstream؛ تغییر API قبلی ندارد |
| PI-WER محدود | scorer انگلیسی در `surt_base/common.py` | همان normalization/Levenshtein/کمینه‌سازی؛ speaker concatenation زمان‌مرتب قبل از PI |
| ORC | dependency پین‌شده و API recipe موجود | scorer مستقل utterance-level؛ فرستادن لیست جملات مرتب، نه دو stream مرجع مصنوعی |
| streaming 1C | adapter پذیرفته‌شده و تست‌های native | در روش اصلی استفاده نشده؛ whole-file را packet-by-packet معرفی نمی‌کنیم |
| LibriCSS واقعی | منبع/انتخاب/بسته شنیداری در 1A نبود | input contract، انتخاب قبل decode، manifest فریز، extraction و بسته‌های مستقل افزوده شدند |

## سورس‌های دقیق و تفاوت با مقاله

- [Icefall](https://github.com/k2-fsa/icefall/tree/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1/egs/libricss/SURT)،
  همان revision مورد استفادهٔ 1A. SHA فایل‌های اصلی در pins جدید آمده است. در checkout
  **اختصاصی** تنها patch قبلی SimpleCutSampler اعمال می‌شود؛ instrumentation وابسته به
  سه ورودی 1A در pretrained اعمال نمی‌شود.
- [مدل و tokenizer](https://huggingface.co/desh2608/icefall-surt-libricss-dprnn-zipformer/tree/5413ea7aac8d667d36127260ce5fa54253d74270)،
  همان `exp/surt_base/pretrained.pt` از 1A؛ نوع **base** است. model card و جدول recipe
  نتایج adapted را با modified beam search=4 معرفی می‌کنند؛ این فایل وزن و ۲۸ crop را
  بازتولید آن اعداد نمی‌نامیم.
- [Lhotse v1.33.0](https://github.com/lhotse-speech/lhotse/tree/d72ceb0ed13ef61e9bccef8daba6992688387e4c)،
  همان محیط قبلی. recipe آن SDM را کانال صفر `record/raw_recording.wav` می‌گیرد.
- [MeetEval v0.4.3](https://github.com/fgnt/meeteval/tree/badcd3c7cf82f98d2ac1f292801fbe6e9093ee2f)،
  همان dependency محیط 1A. فایل `orc.py` از همین tag بررسی و hash آن برای runtime ثبت شد.
- [LibriCSS رسمی](https://github.com/chenzhuo1011/libri_css/tree/9e3b7b0c9bffd8ef6da19f7056f3a2f2c2484ffa)،
  revision مشاهده‌شده در روز بررسی، نه master شناور؛ تنها Google Drive archive کامل
  احراز شد. جزئیات اندازه/مانع/شرایط در قرارداد ورودی است.

`local/compute_fbank_libricss.py` در Icefall پین‌شده session0 را dev و سایر sessionها را
test می‌گیرد و برای SDM loudness=-23 اعمال می‌کند. این فاز هم session0 را حذف می‌کند.
`train_adapt.py` در همین revision، هر دو نوع SDM و IHM-Mix را از split=dev برای adaptation
می‌گیرد؛ پس session0 test مستقل نیست. metadata همان revision مدل، پوشه‌های جداگانهٔ
`exp/surt_base` و `exp/surt_base_adapt` دارد. این شواهد کوچک در
`configs/surt_libricss_eval/source-evidence.json` ثبت شده‌اند؛ وزن بررسی یا دانلود نشده است.
انتخاب کوتاه از مرز کامل جملات، با segmentation تقریباً یک‌دقیقه‌ای all_res یکسان نیست؛
هیچ ادعای مقایسهٔ عددی مستقیم مقاله وجود ندارد. کل corpus LibriCSS نیز گفتار LibriSpeech
پخش‌شده و ضبط‌شده در اتاق است؛ ضبط طبیعی مکالمهٔ بداهه نامیده نمی‌شود.

در `beam_search.py` همین revision، `modified_beam_search` پارامتر beam=4 و
`return_timestamps=True` دارد؛ خروجی hyps و timestamps در ترتیب اولیهٔ batch برگردانده
می‌شوند. این مسیر emission frame بعد از subsampling را می‌دهد. زمان ذخیره‌شده
`frame * 4 * 0.01` روی grid اسمی است، نه آغاز/پایان کلمه و نه latency زنده.
مرجع یا assignment scorer هرگز به ورودی مدل داده نمی‌شوند. feature mask، waveform
جداشده نیست؛ هیچ صوت جداسازی‌شده وعده داده نمی‌شود.

## انتخاب و تعریف امتیاز

هدف فریز‌شده ۶ نمونه از هر OV10/20/30/40 و دو نمونه از هر 0L/0S است. seed=20261202،
مدت ۱۰–۶۰ثانیه و دقیقاً دو گویندهٔ متمایز در **کل** بازه لازم است. قطعه‌های connected
overlap فقط در فاصلهٔ بدون جملهٔ فعال از هم جدا می‌شوند؛ بازه‌های candidate شامل تمام
جملات بین دو مرز هستند. متن، utterance ID و overlap زمانی قبل از decode deduplicate
می‌شوند؛ کنترل PCM دقیق هنگام extraction است. جایگزینی پس از مشاهدهٔ کیفیت وجود ندارد.
کمبود نمونه و session گزارش می‌شود؛ reencoded duplicate equivalence اثبات نشده است.

ترتیب candidateها از SHA256ِ seed/recording/offset/duration، با اولویت تنوع session است؛
خروجی decoder نقشی در آن ندارد. ترتیب ورودی filesystem مبنای انتخاب نیست. نسبت شرط
corpus جدا از overlap crop ذخیره می‌شود. overlap اصلی: اجتماع زمان‌های دارای حداقل دو
گویندهٔ متمایز فعال، تقسیم بر مدت crop با احتساب سکوت؛ مخرج speech-union نیز جدا ثبت
می‌شود. این نسبت از interval مرجع محاسبه می‌شود، نه VAD مستقل.

ORC-WER اصلی از لیست **utteranceهای زمان‌مرتب** با MeetEval محاسبه می‌شود؛ یک utterance
ممکن است به branch متفاوتی از utterance قبلی همان گوینده نسبت داده شود. PI-WER این
فاز هر speaker را به ترتیب `(start,end,utterance_id)` concatenate می‌کند، مجموع edit
distance دو شاخه را برای دو permutation می‌گیرد و کمینه را تقسیم بر کل reference
words می‌کند. این فرمول restricted two-speaker cpWER است؛ با ORC مترادف نیست. برای
تعداد گویندهٔ غیر از دو، PI برابر N/A با علت است؛ ORC همچنان قابلیت ارزیابی دارد.

Normalization انگلیسی v1 همان تابع 1A است: حروف ASCII بزرگ، apostrophe داخلی محفوظ و
سایر علائم حذف؛ اعداد و واژه‌های غیر ASCII پشتیبانی نمی‌شوند. این قاعده برای reference
و hypothesis یکسان است و raw متن همیشه حفظ می‌شود. S/D/I/words و مجموع errors/words
گزارش می‌شوند؛ میانگین درصد فایل‌ها معیار اصلی نیست. شکست decode با دو خروجی خالی
در denominator باقی می‌ماند؛ علت failure جدا و قابل شنیدن‌نبودن صوت صریح است.

## حدود تأیید فعلی

کد و اسناد مستقل آماده شده‌اند؛ AST/JSON و syntax شل، pinهای سورس، مرزهای artifact و
diff به‌صورت ایستا بررسی می‌شوند. تست‌های نوشته‌شده fixture نرم‌افزارند و اجرا نشده‌اند.
اثبات سازگاری runtime، تعداد واقعی نمونه، strict loading واقعی این attempt، امتیازها و
کیفیت دو گفتار هم‌پوشان تا اجرای Kaggle و بازبینی شنیداری **معلق** هستند.
نبود private input معتبر مانع داده است و با scaffold، validate-only یا دادهٔ جایگزین
پوشانده نمی‌شود. نتیجهٔ فنی pipeline، کیفیت recognition و بازتولید مقاله جدا گزارش
می‌شوند؛ هیچ gate فارسی تغییر نمی‌کند.

## تکمیل session تازه با درخواست بعدی کاربر

کاربر دریافت مستقیم سه asset انگلیسی را بدون اجرای 1A درخواست کرد. سلول ۳ب ران‌بوک و
`download_model.py` افزوده شدند؛ سیاست اولیهٔ صفر شبکهٔ وزن فقط برای این سه فایل رسمی
به دانلود محدود با revision/hash/اندازهٔ ثابت تغییر کرد. سقف داده همچنان صفر است.
تنظیمات مدل در `model-download.json`، رزرو payload تجمعی ۲۵۶MiB و deadline هر اجرا
۶۰۰ثانیه است. ledger خصوصی، رزروهای تلاش ناموفق را حفظ می‌کند. هیچ وزن یا داده‌ای محلی
دریافت نشد؛ تست‌های حساب انتقال فقط برای Kaggle نوشته شده‌اند. بررسی محلی فقط ایستا بود.

## اتصال corpus آپلودشدهٔ کاربر

کاربر `for_release.zip` را به `/kaggle/input/datasets/alimanzour77/libricss-files`
متصل کرد. سلول ۳ج برای آماده‌سازی همان ورودی اضافه شد: inventory متن/زمان تمام testها،
انتخاب ثابت قبل از decode، بررسی فقط recordingهای لازم و استخراج محدود فقط در صورت
باقی‌ماندن ZIP. metadata/hashها خودکار تولید می‌شوند؛ ادعای بررسی شرایط یا اصالت مستقل
داده تولید نمی‌شود. سلول ۶ باید عین plan اولیه را بازتولید کند. هیچ دانلود یا پردازش
صوت محلی انجام نشد؛ fixtureهای extracted/ZIP فقط برای اجرای Kaggle نوشته شده‌اند.
