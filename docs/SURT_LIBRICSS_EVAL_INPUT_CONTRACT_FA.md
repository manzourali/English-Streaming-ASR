# قرارداد ورودی خصوصی English LibriCSS evaluation

سقف شبکهٔ **داده** صفر بایت و زمان دریافت داده صفر است؛ corpus downloader وجود ندارد.
با درخواست جدید کاربر برای session تازه، فقط سه asset رسمی مدل در سلول ۳ب ران‌بوک قابل
دریافت‌اند: سقف رزرو تجمعی payload برابر ۲۵۶MiB و زمان هر اجرا ۶۰۰ثانیه است.
این مجوز مدل شامل دادهٔ LibriCSS نیست؛ تنظیمات جدا در `model-download.json` ثبت شده‌اند.
دانلود code/dependency در سلول محیط جداست؛ Torch/CUDA/k2/kaldifeat همان freeze مرحلهٔ 1A
می‌مانند. سقف مستقل دیسکِ این فاز ۴GiB شامل checkoutهای اختصاصی، cache و تمام آرشیوهاست؛
محیط مشترک Python بیرون این مسیر است. حداقل فضای آزاد ۵۱۲MiB است. سقف مجموع فایل‌های
منبع بررسی‌شده ۴GiB، metadata برابر ۱۶MiB و زمان inventory برابر ۶۰۰ثانیه است.
تمام سقف‌ها در `configs/surt_libricss_eval/evaluation.json` ثبت شده‌اند.

## منبع و مانع دریافت محدود

مخزن رسمی در revision `9e3b7b0c9bffd8ef6da19f7056f3a2f2c2484ffa` به
[فایل رسمی Google Drive](https://drive.google.com/file/d/1Piioxd5G_85K9Bhcr8ebdhXx0CnaHy7l/view)
ارجاع می‌دهد. در بررسی landing page در ۲۰۲۶-۱۲-۰۲ نام `for_release.zip` و اندازهٔ
۶٬۴۰۷٬۲۹۷٬۶۳۷ بایت دیده شد؛ این اندازه، checksum یا تضمین دسترسی آتی نیست.
هیچ payload صوتی دریافت نشد. URL موقت، cookie و محتوای landing page نگه داشته نمی‌شوند.

[Lhotse پین‌شده](https://github.com/lhotse-speech/lhotse/blob/d72ceb0ed13ef61e9bccef8daba6992688387e4c/lhotse/recipes/libricss.py)
همان ZIP را کامل دریافت و استخراج می‌کند؛ انتخاب crop بعد از آن «دانلود subset» نیست.
دریافت یک عضو مستقل یا Range قابل اتکا در این بررسی احراز نشده است؛ هیچ fallback به
دانلود کامل، دریافت ناشناس از mirror یا LibriSpeech وجود ندارد.

اندازهٔ کامل استخراج از metadata معتبر احراز نشده است. صرفاً برای تصور هزینه:
۱۰ ساعت PCM شانزده‌بیتیِ ۱۶kHz هفت‌کاناله، حدود ۸٫۰۶۴GB برای ضبط raw نیاز دارد؛
cleanهای چندکاناله و سایر فایل‌ها جدا هستند. این محاسبه اندازهٔ واقعی ZIP استخراج‌شده
نیست. دانلود کامل علاوه بر archive به فضای استخراج و حاشیه نیاز دارد و از سقف پیش‌فرض
بیرون است. بدون inventory اندازهٔ واقعی و اجازهٔ مستقل، آن را شروع نکنید.

## ورودی مورد انتظار

مسیر واقعی Dataset آپلودشدهٔ کاربر:
`/kaggle/input/datasets/alimanzour77/libricss-files`.
سلول **۳ج** ران‌بوک، `for_release` استخراج‌شده یا `for_release.zip` باقی‌مانده را تشخیص
می‌دهد. ابتدا تمام transcriptهای test در سقف metadata برای انتخاب ثابت بررسی می‌شوند؛
فقط recordingهای لازم checksum/header-check می‌شوند. در حالت ZIP تنها اعضای منتخب
استخراج می‌شوند، با اعلام بایت و کنترل فضای دیسک پیش از استخراج. این «دریافت subset از
اینترنت» نیست؛ corpus کامل را خود کاربر از قبل آپلود کرده است. sourceهای استخراج‌شدهٔ
mount کپی نمی‌شوند؛ rawهای استخراج‌شده از ZIP در data-cache بیرون restart می‌مانند.

`prepared-provenance.json` و `preselection.json` به‌صورت خودکار و خصوصی در run ساخته
می‌شوند؛ قرار دادن provenance دستی کنار Dataset برای این مسیر لازم نیست. منشأ فایل،
اعلام کاربر است و اصالت مستقل corpus احراز نشده؛ شرایط بازنشر unknown ثبت می‌شود و
هیچ boolean تأییدشدهٔ ساختگی برای آن نوشته نمی‌شود. عدم بررسی شرایط بازنشر مانع اجرای
خصوصی نیست؛ انتشار عمومی داده همچنان نیاز به بررسی مستقل دارد.

برای مسیر قدیمیِ ورودی آماده، این ساختار هم پشتیبانی می‌شود. تنها recordingهای از قبل موجود
و مجاز را بیاورید؛ لازم نیست کل corpus موجود باشد. در هر recording، فایل transcript
باید کامل باشد، نه فقط جملات منتخب. selection براساس availability ورودی است و نمونه‌گیری
یکنواخت از کل corpus محسوب نمی‌شود.

```text
private-input/
  provenance.json
  for_release/
    OV10/overlap_ratio_10.0_sil0.1_1.0_session1_actual10.2/
      record/raw_recording.wav
      transcription/meeting_info.txt
    ...
```

نام session مثال بالا باید از corpus واقعی عیناً آمده باشد. شرط‌ها `0L`, `0S`, `OV10`,
`OV20`, `OV30`, `OV40` هستند. raw ضبط واقعی هفت‌کاناله با نرخ ۱۶kHz لازم است؛
`clean/mix.wav` یا فایل separation خروجی ابزار دیگر پذیرفته نیست.
حداقل سه session از session1 تا session9 ترجیح دارد؛ session0 اصلاً وارد pool نمی‌شود.
`all_res.json` لازم نیست، چون این فاز بازه‌های کوتاه‌تر را از مرز کامل جملات می‌سازد؛
این تفاوت با segmentation تقریباً یک‌دقیقه‌ای recipe در گزارش ثبت می‌شود.

`provenance.json` در مسیر قدیمی باید schema زیر را داشته باشد. در مسیر آپلود جدید،
سلول ۳ج این metadata را با اندازه/header و checksum واقعی خودکار می‌سازد.

| کلید | قرارداد |
| --- | --- |
| `official_drive_file_id` | `1Piioxd5G_85K9Bhcr8ebdhXx0CnaHy7l` |
| `audio_type` | `SDM` |
| `complete_transcripts` | boolean true؛ کل meeting_info هر recording حفظ شده |
| `terms_reviewed` | true فقط با شواهد بررسی؛ در آماده‌سازی خودکار null و انتشار صرفاً خصوصی است |
| `private_use_only` | boolean true |
| `acquisition_description` | توصیف کوتاه منشأ واقعی و تاریخ دریافت/دارنده؛ بدون URL، credential یا cookie |
| `files` | نگاشت مسیر نسبی زیر input به metadata فایل |

برای **هر دو فایل** WAV و meeting_info هر recording، `files[relative_path]` باید
`sha256` کامل و `bytes` واقعی داشته باشد. برای WAV علاوه بر این دو، `sample_rate:16000`
و `channels:7` لازم است. checksumها پیش از انتخاب بررسی و header واقعی هنگام extraction
کنترل می‌شود. hash اختصاصی ورودی، صحت انتقال را بررسی می‌کند؛ چون checksum رسمی corpus
در دست نیست، اصالت منشأ همچنان وابسته به provenance معتبر صاحب داده است.

هیچ فایل خصوصی را وارد Git نکنید. ZIP آپلودشده با سلول ۳ج و به‌صورت محدود پشتیبانی
می‌شود؛ دانلود یا استخراج کامل corpus انجام نمی‌شود. نبود ورودی، `data-blocker.json`
تولید می‌کند و inference شروع نمی‌شود. کمبود بازهٔ واجد شروط در `selection-report.json`
می‌ماند؛ برای رسیدن ظاهری به ۲۸ نمونه، شرط‌ها خودکار شل نمی‌شوند.

## وزن، حریم و بازیابی

وزن در ساختار `exp/surt_base/pretrained.pt` و tokenizer همراه در
`data/lang_bpe_500/{bpe.model,tokens.txt}` لازم است. از cache موجود 1A یا یک ورودی خصوصی
با همین ساختار بازاستفاده می‌شود؛ هر سه hash با `configs/surt_base/pins.json` تطبیق
می‌یابند. checkpoint فارسی mini و tokenizer فارسی پذیرفته نیستند. هیچ وزن قبلی overwrite
نمی‌شود؛ دانلود مستقیم مدل فقط از مسیر محدود سلول ۳ب انجام می‌شود. اندازهٔ وزن پین‌شده ۱۰۶٬۹۴۴٬۷۹۶ بایت است.

مجوز MIT مخزن کد LibriCSS را مجوز جامع بازنشر تمام ضبط‌ها فرض نکنید.
[LICENSE رسمی پین‌شده](https://github.com/chenzhuo1011/libri_css/blob/9e3b7b0c9bffd8ef6da19f7056f3a2f2c2484ffa/LICENSE)
همچنین به CC-BY 4.0 برای LibriSpeech اشاره می‌کند؛ شرایط بستهٔ واقعی LibriCSS و انتساب
منبع را جدا بررسی کنید. بستهٔ listening و restart همیشه خصوصی‌اند. انتشار عمومی
audio/reference/وزن در این فاز انجام نمی‌شود.

`cache/ledger.jsonl` حساب زنجیره‌ای تمام attemptها با network=0 است؛ حذف آن راه بازیابی
نیست. دادهٔ mountشده و cache قدیمی فقط خوانده می‌شوند. restart شامل ledger، همان run،
صوت منتخب، مرجع، source snapshot و در صورت موجودبودن سه asset رسمی است. venv چندگیگابایتی
و raw recordingهای mountشده کپی نمی‌شوند؛ محیط از pinها بازسازی و raw source برای انتخاب
تازه دوباره متصل می‌شود. برای بازبینی اجرای قبلی، همان listening بازیابی‌شده کافی است.

بازیابی با hash آرشیو در archive-index، فقط فایل عادی و مسیر امن، در مسیر canonical
`/kaggle/working/surt-libricss-eval` انجام می‌شود. فایل موجود فقط اگر دقیقاً یکسان باشد
پذیرفته می‌شود؛ ledger جدیدتر با ledger قدیمی overwrite نمی‌شود. پس از شکست، attempt
تازه بسازید؛ شاهد ناقص قبلی را تغییر ندهید. انتخاب با همان ورودی/seed ثابت تکرارپذیر است.
