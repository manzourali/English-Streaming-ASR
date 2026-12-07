# پذیرش فنی محدود ارزیابی انگلیسی SURT روی LibriCSS

تاریخ پذیرش: **۲۰۲۶-۱۲-۰۳**. Run ID: `en-libricss-20261202T211112-b06011`.
وضعیت: **ACCEPTED_TECHNICAL_BOUNDED_ENGLISH**. کاربر پس از شنیدن نمونه‌ها و بررسی متن‌ها، این دامنه را صریحاً کافی و پذیرفته اعلام کرد.

> اجرای عملی SURT 2.0 برای رونویسی دوشاخه‌ایِ انگلیسی روی زیرمجموعهٔ محدود LibriCSS، همراه با scoring و بازبینی شنیداری کاربر، تأیید شد.

این پذیرش برای راه‌اندازی و اجرای checkpoint رسمی است؛ ادعای آموزش مدل از صفر، کیفیت محصول، بازتولید مقاله یا پذیرش مرحلهٔ فارسی نیست.

## مدل، داده و پروتکل

- وزن: `exp/surt_base/pretrained.pt` از `desh2608/icefall-surt-libricss-dprnn-zipformer`، revision برابر `5413ea7aac8d667d36127260ce5fa54253d74270`؛ SHA256 وزن: `919bb9454526fb9ad963eb5a4168940a43c3b8331017a1c9ade477197c7072d4`. همان Base انگلیسی 1A با tokenizer همراه؛ بدون adaptation جدید.
- توکنایزر انگلیسی همراه وزن **SentencePiece Unigram Tokenizer (500 vocabulary pieces)** است. ممیزی ۲۰۲۶-۱۲-۰۷ مقدارهای `trainer_spec.model_type = UNIGRAM`، `trainer_spec.vocab_size = 500` و `trainer_spec.byte_fallback = false` را از `ModelProto` استخراج کرد. تعداد قطعه‌های `BYTE` صفر بود. نام `bpe.model` نام فایل در recipe است. SHA-256 فایل با pin پروژه برابر است (`c53433de083c4a6ad12d034550ef22de68cec62c4f58932a7b6b8b2f1e743fa5`). [ممیزی در نوت‌بوک ۱۶](../../notebooks/16_persian_surt_tokenizer_kaggle.ipynb)
- Icefall: `f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1`؛ modified beam search با beam=4، B=1، FP32، decode chunk=32 و left chunks=4.
- داده: ضبط واقعی SDM کانال صفر با loudness برابر −23 LUFS؛ ۲۸ بازهٔ مرجع‌بندی‌شدهٔ ۱۰–۶۰ثانیه‌ای از session1 تا session9؛ session0 کنار گذاشته شده است.
- شش نمونه از هر OV10/OV20/OV30/OV40 و دو نمونه از هر 0L/0S؛ تمام بازه‌ها دو گویندهٔ مرجع متمایز دارند. مجموع صوت ۵۱۳٫۷۸۸۴۳۷ ثانیه، حدود ۸٫۵۶ دقیقه است.
- انتخاب با seed=20261202 پیش از inference؛ شرط اسمی corpus با overlap واقعی crop یکسان فرض نشده است. whole-file با context محدود و segmentation مرجع است، نه ارزیابی continuous بدون مرزبندی یا packet-by-packet زنده.

## نتیجهٔ قابل مشاهده

لاگ ارائه‌شدهٔ کاربر `28 completed, 0 failed` دارد. هر ۲۸ predictions دارای status=ok و فاقد scoring fallback هستند. تمام ۲۴ نمونهٔ هم‌پوشان دو شاخهٔ متنی غیرخالی دارند. چهار کنترل بدون هم‌پوشانی هرکدام یک شاخهٔ خالی دارند؛ دو گویندهٔ متوالی می‌توانند در یک شاخه ظاهر شوند.
کاربر پخش صوت‌ها و تطبیق متن‌ها را انجام داده و اجرای عملی را تأیید کرده است. بازبینی محلی فقط اسناد کوچک و ساختار artifactها بود؛ صوتی محلی decode/پخش/بازپردازش نشده و مدل یا تست اجرا نشده است.

| مجموعه | نمونه | errors/words برای ORC | ORC-WER اصلی | PI-WER |
| --- | ---: | ---: | ---: | ---: |
| کل | 28 | 341/1609 | 21.19% | 42.26% |
| هم‌پوشان | 24 | 320/1335 | 23.97% | 33.48% |
| کنترل بدون هم‌پوشانی | 4 | 21/274 | 7.66% | 85.04% |
| OV10 | 6 | 50/329 | 15.20% | 32.22% |
| OV20 | 6 | 53/295 | 17.97% | 24.41% |
| OV30 | 6 | 129/379 | 34.04% | 46.17% |
| OV40 | 6 | 88/332 | 26.51% | 28.31% |
| 0L | 2 | 17/159 | 10.69% | 87.42% |
| 0S | 2 | 4/115 | 3.48% | 81.74% |

ORC کل: ۱۵۲ substitution، ۹۲ deletion و ۹۷ insertion؛ مجموع ۳۴۱ خطا برای ۱۶۰۹ کلمه. تجمیع از مجموع errors/words است، نه میانگین درصد نمونه‌ها. نمونهٔ 027 دارای ۹ خطا برای ۳۶ کلمه و ORC/PI برابر ۲۵٪ است.
ORC با MeetEval=0.4.3 و مرجع utterance-level محاسبه شده است. PI concatenation زمانی هر speaker و کمینه‌سازی روی جابه‌جایی دو شاخه را می‌سنجد. PI بالای کنترل‌ها با قرارگرفتن گفتارهای متوالی در یک شاخه سازگار است؛ ORC و PI مترادف نیستند و این مدل speaker-agnostic است. ۲۸ نمونه برای نتیجه‌گیری کلی دربارهٔ مقاله یا روند یکنواخت شرایط overlap کافی نیستند.

## بازبینی شواهد و حدود آن

متن branchها با predictions.json و مرجع هر نمونه با manifest مطابقت داشت. S/D/I/words و تجمیع کل/هم‌پوشان/کنترل‌ها با summary سازگارند. hash ثبت‌شدهٔ ورودی در prediction و extraction یکسان است؛ وجود ۲۸ WAV کنترل شد، اما بایت صوت‌ها محلی hash یا decode نشد.
پنج فایل موجود در listening که در selection-seal نام دارند، hash مطابق دارند: manifest، config، pins، base-pins و inventory. شش فایل seal در بستهٔ listening نیستند؛ این فقدان ویژگی بسته است و تأیید کامل seal ادعا نمی‌شود. runtime.json، checkpoint-contract.json و لاگ کامل تست/source در بستهٔ بررسی‌شده موجود نیستند؛ بارگذاری strict و اجرای موفق بر پایهٔ مسیر runner و لاگ ارائه‌شده‌اند، نه ممیزی مستقل همهٔ artifactهای runtime.
پیام‌های `fatal: not a git repository` در لاگ موفق مربوط به ثبت metadata محیط از cwd خارج از Git هستند. همان لاگ، بررسی صریح source پین‌شده و پایان inference را نیز ثبت می‌کند؛ این پیام‌ها در این run شکست ASR نبوده‌اند.
خروجی همچنان دو جریان متن است؛ هویت ثابت گوینده، diarization و مرز دقیق زمانی کلمه تولید نشده‌اند. emission توکن روی grid اسمی است؛ oracle assignment صرفاً متعلق به scorer است. waveform جداشده تولید نشده است.

## فایل‌ها و ثبت پذیرش

بستهٔ خصوصی بررسی‌شده در workspace:

`outputs/en-libricss-20261202T211112-b06011-listening-PRIVATE-1796246152810564777/`

نمای شنیداری `index.html` و پوشه‌های `samples/sample-000` تا `sample-027` شامل input.wav، reference، branch_0/1، predictions و scores هستند. مسیر اصلی Kaggle:

`/kaggle/working/surt-libricss-eval/runs/en-libricss-20261202T211112-b06011/`

خلاصهٔ خام عددی، CSV بدون متن و پذیرش مستقل در [evidence/en-libricss-20261202T211112-b06011/](evidence/en-libricss-20261202T211112-b06011/) ثبت شدند. `acceptance.json` نظر بازبینی است؛ `summary.raw.json` کپی بایت‌به‌بایت summary خودکار است و مقادیر requires_review/UNREVIEWED آن دست‌نخورده‌اند. این مقادیر پیش از شنیدن کاربر تولید شده‌اند؛ پذیرش بعدی در سند جدا ثبت می‌شود. هیچ فایل بستهٔ خصوصی یا شواهد شکست‌های پیشین تغییر نکرده است.
صوت، HTML دارای متن، manifest خصوصی و وزن وارد Git نشده‌اند. برای حفظ restart واقعی، بستهٔ restart خصوصی و ورودی اصلی داده باید نزد کاربر باقی بمانند؛ بازیابی restart در این بازبینی آزموده نشده است.

## مرز نهایی این فاز

هدف عملی مستقل انگلیسی تمام و پذیرفته است؛ نیاز به تکرار همین اجرا برای اثبات دوبارهٔ این هدف نیست. gate مرحلهٔ ۲ فارسی همچنان OPEN با موانع قبلی است. این پذیرش مجوز شروع آموزش، مرحلهٔ ۳ یا FastMSS نیست.
برای بازتولید تازه از [runbook](../KAGGLE_SURT_LIBRICSS_EVAL_RUNBOOK_FA.md) استفاده شود؛ [سند آماده‌سازی](surt_libricss_eval_preparation_2026-12-02.md) سابقهٔ توسعه است.
