# Text Classification and Word Representation

NLP Assignment 1 — طبقه‌بندی متن و بازنمایی واژه‌ها

[English](#english) | [فارسی](#فارسی)

![Summary of the experiments](HM1_Summary.png)

## English

This project compares classical and neural text representations for topic classification and sentiment analysis. The experiments are organized into four parts.

### Experiments

| Part | Dataset | Representation and classifier |
| --- | --- | --- |
| [1](Part1/part1.py) | NYT | Binary BoW, Count BoW, and TF-IDF with Logistic Regression and Multinomial Naive Bayes |
| [2](Part2/part2.py) | NYT and AG News | 100-dimensional GloVe and Word2Vec (CBOW and Skip-gram), followed by Logistic Regression |
| [3](Part3/part3_GPU_local.ipynb) | NYT | Fine-tuning BERT (`bert-base-uncased`) with a linear classification layer |
| [4](Part4/part4.py) | NLTK Movie Reviews | BoW, TF-IDF, Word2Vec, GloVe, and frozen BERT features with both classical classifiers |

The NYT dataset is split into training, validation, and test sets (80/10/10), using stratification and random seed 42. Movie Reviews is split into training and test sets (80/20).

### Results

Best test results by part, based on Macro-F1:

| Part | Best method | Accuracy (%) | Macro-F1 (%) |
| --- | --- | ---: | ---: |
| 1 | Logistic Regression + TF-IDF | 99.31 | 98.25 |
| 2 | Logistic Regression + Word2Vec (NYT) | 98.87 | 97.18 |
| 3 | Fine-tuned BERT | 97.92 | 95.29 |
| 4 | Logistic Regression + TF-IDF | 84.00 | 83.98 |

Complete evaluation results are available in the CSV files in each part. The sentiment experiments also include confusion matrices.

### Installation and execution

The local scripts use Python 3.13. From the repository root, create an environment:

```bash
python -m venv .venv
```

Activate the environment (`.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux/macOS), then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the original course datasets in `Datasets/` before running the news classification experiments. The raw CSV files are not distributed with the repository.

| Required file | Columns | Usage |
| --- | --- | --- |
| `Datasets/nyt.csv` | `text`, `label` | Parts 1–3 |
| `Datasets/ag.csv` | `text` | Word2Vec training in Part 2 |

Run the local experiments from the repository root:

```bash
python Part1/part1.py
python Part2/part2.py
python Part4/part4.py
```

For Part 3, open `Part3/part3_GPU_local.ipynb` in Google Colab, enable a GPU runtime, and upload `nyt.csv` to `/content` before executing the cells. The notebook saves checkpoints during training and exports the evaluation results. Its comparison table includes the recorded results from Parts 1 and 2.

GloVe, BERT, and the NLTK Movie Reviews resources are downloaded when needed. The first run of Part 4 may take longer because BERT features are computed on the CPU and cached locally.

### Repository structure

```text
.
├── Datasets/
├── Part1/                 # BoW / TF-IDF and results
├── Part2/                 # Word embeddings and results
├── Part3/                 # BERT notebook and results
├── Part4/                 # Sentiment analysis and confusion matrices
├── preprocessing.py       # Shared NYT preprocessing and splits
├── HM1_Report_FA.html     # Experiment report in Persian
├── HM1_Summary.png        # Results overview
└── requirements.txt
```

The [complete experiment report](HM1_Report_FA.html) is provided in Persian as an HTML file and can be opened locally in a browser.

## فارسی

در این پروژه، روش‌های کلاسیک و مبتنی بر شبکه‌های عصبی برای بازنمایی متن و طبقه‌بندی اخبار و تحلیل احساسات نقدهای فیلم بررسی و مقایسه شده‌اند. آزمایش‌ها در چهار بخش انجام شده‌اند.

### بخش‌های پروژه

| بخش | مجموعه‌داده | روش |
| --- | --- | --- |
| ۱ | NYT | بازنمایی دودویی و شمارشی کیسهٔ کلمات و TF-IDF با رگرسیون لجستیک و بیز سادهٔ چندجمله‌ای |
| ۲ | NYT و AG News | بردارهای ۱۰۰بعدی GloVe و Word2Vec با معماری‌های CBOW و Skip-gram و رگرسیون لجستیک |
| ۳ | NYT | تنظیم دقیق مدل `bert-base-uncased` با یک لایهٔ طبقه‌بندی خطی |
| ۴ | NLTK Movie Reviews | مقایسهٔ بازنمایی‌های متنی و برداری، از جمله ویژگی‌های ثابت BERT، با دو طبقه‌بند کلاسیک |

داده‌های NYT با نسبت ۸۰، ۱۰ و ۱۰ درصد به مجموعه‌های آموزش، اعتبارسنجی و آزمون تقسیم شده‌اند. تقسیم داده‌های نقد فیلم با نسبت ۸۰ به ۲۰ انجام شده است. در هر دو مورد، نسبت کلاس‌ها حفظ شده و مقدار `random_state=42` در نظر گرفته شده است.

### نتایج

بهترین نتیجهٔ آزمون هر بخش بر اساس معیار Macro-F1:

| بخش | بهترین روش | صحت (%) | Macro-F1 (%) |
| --- | --- | ---: | ---: |
| ۱ | Logistic Regression + TF-IDF | 99.31 | 98.25 |
| ۲ | Logistic Regression + Word2Vec (NYT) | 98.87 | 97.18 |
| ۳ | Fine-tuned BERT | 97.92 | 95.29 |
| ۴ | Logistic Regression + TF-IDF | 84.00 | 83.98 |

مقادیر کامل معیارهای ارزیابی در فایل‌های CSV هر بخش ذخیره شده‌اند. ماتریس‌های خطای آزمایش‌های تحلیل احساسات نیز در پوشهٔ `Part4` قرار دارند.

### نصب و اجرا

برای اجرای بخش‌های محلی، Python 3.13 در نظر گرفته شده است. ابتدا محیط مجازی ایجاد و با دستور `.\.venv\Scripts\Activate.ps1` در PowerShell یا `source .venv/bin/activate` در لینوکس و macOS فعال می‌شود. سپس وابستگی‌ها نصب می‌شوند:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

فایل‌های اصلی `nyt.csv` با ستون‌های `text` و `label` و `ag.csv` با ستون `text` باید از منابع درس تهیه و در پوشهٔ `Datasets` قرار داده شوند. داده‌های خام همراه مخزن منتشر نمی‌شوند.

اجرای بخش‌های ۱، ۲ و ۴ از مسیر اصلی پروژه:

```bash
python Part1/part1.py
python Part2/part2.py
python Part4/part4.py
```

بخش سوم در Google Colab اجرا می‌شود. پس از فعال‌سازی GPU و بارگذاری `nyt.csv` در مسیر `/content`، سلول‌های نوت‌بوک `Part3/part3_GPU_local.ipynb` به‌ترتیب اجرا می‌شوند. مراحل آموزش و نتایج ارزیابی قابل ذخیره هستند. جدول مقایسهٔ نوت‌بوک شامل نتایج ثبت‌شدهٔ بخش‌های اول و دوم است.

منابع موردنیاز NLTK و مدل‌های GloVe و BERT در صورت نبود نسخهٔ محلی دریافت می‌شوند. استخراج اولیهٔ ویژگی‌های BERT در بخش چهارم روی CPU انجام می‌شود و نتایج آن برای اجرای بعدی در حافظهٔ محلی ذخیره می‌شوند.

### گزارش و ساختار پروژه

پوشه‌های `Part1` تا `Part4` شامل کد و نتایج هر بخش هستند. فایل `preprocessing.py` برای پیش‌پردازش مشترک داده‌های خبری به کار می‌رود.

[گزارش کامل تمرین](HM1_Report_FA.html) به زبان فارسی و در قالب HTML ارائه شده است. فایل [HM1_Summary.png](HM1_Summary.png) خلاصهٔ تصویری نتایج آزمایش‌ها را نشان می‌دهد.
