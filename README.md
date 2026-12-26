# پروژه گروهی یادگیری عمیق: زمان‌بندی نرخ یادگیری (Learning-Rate Scheduling)

این مخزن شامل کدهای آزمایشی و نتایج موضوع شماره ۱۰ (**Learning-Rate Scheduling**) برای بررسی تأثیر تغییر نرخ یادگیری در طول آموزش یک شبکه پرسپترون چندلایه (MLP) روی دیتاست **Fashion-MNIST** است.

---

## ۱. ساختار پروژه

```text
mlp-lr-scheduling/
├── data/                   # دانلود خودکار Fashion-MNIST (در Git ذخیره نمی‌شود)
├── results/                # خروجی آزمایش‌ها (فایل‌های metrics.csv و config.json)
├── src/
│   ├── __init__.py
│   ├── utils.py            # تثبیت Seed، انتخاب Device و ذخیره JSON
│   ├── data.py             # تقسیم قطعی 70/15/15 Stratified و نرمال‌سازی
│   └── model.py            # معماری استاندارد MLP با مقداردهی Kaiming/He
├── train.py                # اسکریپت اصلی آموزش با پشتیبانی از همه زمان‌بندها
├── requirements.txt        # پیش‌نیازهای عمومی
└── README.md
```

---

## ۲. پیکربندی ثابت آزمایش‌ها (پروتکل مشترک)

برای تضمین **مقایسه منصفانه** و **تکرارپذیری کامل**، تنظیمات زیر در تمام آزمایش‌ها ثابت است:
* **دیتاست:** Fashion-MNIST (کل ۷۰٬۰۰۰ تصویر با `split_seed=42` به‌صورت Stratified تقسیم شده است)
  * **Train (70%):** ۴۹٬۰۰۰ تصویر
  * **Validation (15%):** ۱۰٬۵۰۰ تصویر
  * **Test (15%):** ۱۰٬۵۰۰ تصویر *(تا مرحله ارزیابی نهایی کاملاً دست‌نخورده می‌ماند)*
* **معماری MLP:** `784 → 512 → 256 → 128 → 10` با تابع فعال‌ساز `ReLU` و مقداردهی اولیه `Kaiming/He`
* **تنظیمات ثابت آموزش:** `Batch Size = 128`، `Epochs = 50`، تابع خطا `CrossEntropyLoss`، و `Seed = 42`

> **قانون مهم گروهی:** هیچ عضوی نباید بدون هماهنگی کل گروه، فایل‌های `src/data.py` و `src/model.py` یا مقدار `split_seed` را تغییر دهد. همچنین فقط فایل‌های `metrics.csv` و `config.json` را در Git پوش کنید (فایل‌های وزن `.pt` در `.gitignore` قرار دارند).

---

## ۳. راه‌اندازی محیط اجرا

پیشنهاد می‌شود از **Python 3.12 یا بالاتر** (تست‌شده روی 3.12 و 3.15) در یک محیط مجازی (`venv`) استفاده کنید:

```bash
# ۱. ساخت و فعال‌سازی محیط مجازی (ویندوز)
python -m venv .venv
.venv\Scripts\activate

# ۲. نصب PyTorch و TorchVision متناسب با سخت‌افزار (CUDA یا CPU) از سایت رسمی pytorch.org
# مثال برای CUDA:
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# ۳. نصب سایر پیش‌نیازها
python -m pip install -r requirements.txt
```

### اجرا روی Google Colab یا Kaggle (برای اعضای بدون GPU محلی)
```bash
!git clone <REPOSITORY_URL>
%cd mlp-lr-scheduling
!python train.py --optimizer sgd --scheduler step --lr 0.1 --step-size 15 --gamma 0.2
```

---

## ۴. دستورات اجرای آزمایش‌ها به تفکیک اعضا

### عضو ۱: زیرساخت پایه و نرخ یادگیری ثابت (`Exp 1: Fixed LR`) — [تکمیل شده]
```bash
python train.py --optimizer sgd --scheduler fixed --lr 0.1
python train.py --optimizer sgd --scheduler fixed --lr 0.03
python train.py --optimizer sgd --scheduler fixed --lr 0.01
python train.py --optimizer sgd --scheduler fixed --lr 0.001
```

### عضو ۲: زمان‌بند پله‌ای (`Exp 2: StepLR`) و زمان‌بند تطبیقی (`Exp 5`)
*(نکته: با توجه به شروع زودهنگام افزایش Val Loss در نرخ‌های بالا، تست `step-size 10` در کنار `15` توصیه می‌شود.)*
```bash
# Exp 2 - StepLR (تنظیم ۱: کاهش هر ۱۵ Epoch)
python train.py --optimizer sgd --scheduler step --lr 0.1 --step-size 15 --gamma 0.2
python train.py --optimizer sgd --scheduler step --lr 0.03 --step-size 15 --gamma 0.2
python train.py --optimizer sgd --scheduler step --lr 0.01 --step-size 15 --gamma 0.2

# Exp 2 - StepLR (تنظیم ۲: کاهش زودتر هر ۱۰ Epoch)
python train.py --optimizer sgd --scheduler step --lr 0.1 --step-size 10 --gamma 0.2
python train.py --optimizer sgd --scheduler step --lr 0.03 --step-size 10 --gamma 0.2
python train.py --optimizer sgd --scheduler step --lr 0.01 --step-size 10 --gamma 0.2

# Exp 5 - ReduceLROnPlateau (اختیاری)
python train.py --optimizer sgd --scheduler plateau --lr 0.1 --patience 5 --factor 0.2
python train.py --optimizer sgd --scheduler plateau --lr 0.03 --patience 5 --factor 0.2
```

### عضو ۳: زمان‌بند کسینوسی (`Exp 3: Cosine`) و بهینه‌ساز Adam (`Exp 4`)
```bash
# Exp 3 - CosineAnnealingLR
python train.py --optimizer sgd --scheduler cosine --lr 0.1
python train.py --optimizer sgd --scheduler cosine --lr 0.03
python train.py --optimizer sgd --scheduler cosine --lr 0.01

# Exp 4 - مقایسه Fixed و Cosine روی Adam (اختیاری)
python train.py --optimizer adam --scheduler fixed --lr 0.01
python train.py --optimizer adam --scheduler fixed --lr 0.001
python train.py --optimizer adam --scheduler fixed --lr 0.0001
python train.py --optimizer adam --scheduler cosine --lr 0.001
```

### عضو ۴: ارزیابی چند-Seed (`Exp 6`)، تست نهایی و مصورسازی
پس از انتخاب بهترین پیکربندی هر روش (`Fixed`، `StepLR` و `Cosine`) بر اساس نتایج Validation، اجراها را با دو Seed دیگر (`--seed 123` و `--seed 2026`) تکرار کنید و در پایان بهترین مدل‌ها را روی ۱۵٪ داده `Test` ارزیابی نمایید.

---

## ۵. قالب خروجی‌ها
هر اجرا به‌صورت خودکار پوشه‌ای در `results/` می‌سازد که شامل فایل‌های زیر است:
* `metrics.csv`: شامل ستون‌های `epoch, lr, train_loss, train_acc, val_loss, val_acc, epoch_time`
* `config.json`: شامل تمام آرگومان‌های اجرا، آماره دیتاست، `best_epoch`، `best_val_loss` و `best_val_acc`
* `best_model.pt`: وزن‌های بهترین Checkpoint بر اساس کمترین `val_loss` (به صورت محلی ذخیره می‌شود)