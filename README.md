# Text Classification and Word Representation

NLP Assignment 1 — طبقه‌بندی متن و بازنمایی واژه‌ها

[English](#english) | [فارسی](#فارسی) | [Full report (PDF)](HM1_Report_FA.pdf)

## English

### Overview

This assignment investigates how different text representations affect the performance of classification models. Classical sparse representations, static word embeddings, and contextualized BERT representations are evaluated on news topic classification and movie review sentiment analysis. The experiments use Logistic Regression (LR), Multinomial Naive Bayes (NB), and a fine-tuned BERT classifier.

### Datasets and evaluation

| Dataset | Description | Usage |
| --- | --- | --- |
| New York Times (NYT) | 11,519 labeled news articles in three categories: business, politics, and sports | Parts 1–3: topic classification |
| AG News | 90,000 news texts without labels in the supplied CSV file | Part 2: unsupervised Word2Vec training |
| NLTK Movie Reviews | 2,000 reviews (1,000 positive and 1,000 negative) | Part 4: sentiment classification |

The NYT experiments use the same stratified split: 9,215 training samples (80%), 1,152 validation samples (10%), and 1,152 test samples (10%), with `random_state=42`. Movie Reviews is divided into 1,600 training and 400 test samples with the same random seed.

The reported test metrics are Accuracy, Precision, Recall, Macro-F1, and Micro-F1. In the news classification experiments, Precision and Recall are macro-averaged, and validation Macro-F1 is used for model selection. In sentiment classification, the positive-class Precision, Recall, and F1-score are also reported.

### Part 1 — Bag-of-Words representations

The NYT texts are lowercased and punctuation is removed. A shared vocabulary is fitted on the training split using `CountVectorizer` with `min_df=3` to filter rare terms.

Three feature representations are constructed:

- **Binary BoW:** records the presence or absence of each vocabulary term.
- **Count BoW:** records the raw frequency of each term.
- **TF-IDF:** weights terms according to their frequency in a document and their rarity in the training corpus. IDF is fitted only on the training split, and L2 normalization is applied.

Logistic Regression and Multinomial Naive Bayes are trained separately for each representation. The regularization parameter `C` (0.01, 0.1, 1, 10, 100) and the smoothing parameter `alpha` (0.01, 0.1, 0.5, 1, 2, 5) are selected on the validation set.

**Best result:** LR with TF-IDF achieves **98.25% Macro-F1** on the test set.

[Source code](Part1/part1.py) · [Complete results](Part1/Part1_Results.csv)

### Part 2 — Word2Vec and GloVe

Documents are represented by averaging their 100-dimensional word vectors. Out-of-vocabulary words are excluded from the average; a zero vector is used if no recognized words remain.

Three embedding sources are compared:

- **Pre-trained GloVe:** `glove-wiki-gigaword-100`.
- **Word2Vec on AG News:** CBOW and Skip-gram are trained with window size 5, `min_count=2`, and 10 epochs.
- **Word2Vec on NYT:** trained exclusively on the NYT training split. Skip-gram is selected based on validation performance.

Only Logistic Regression is used in this part, since the dense embedding components may be negative and therefore are not directly suitable for Multinomial Naive Bayes.

Simple averaging loses word order, treats frequent and informative words alike, and cannot distinguish different meanings of the same word. The report discusses TF-IDF-weighted averaging as a proposed improvement to word importance; it is a conceptual extension rather than an additional implemented experiment.

**Best result:** LR with Word2Vec trained on NYT achieves **97.18% Macro-F1**.

[Source code](Part2/part2.py) · [Complete results](Part2/Part2_Results.csv)

### Part 3 — Fine-tuning BERT

The pre-trained `bert-base-uncased` model is fine-tuned for the three-class NYT classification task. The representation of the final hidden-layer `[CLS]` token is passed to a linear classification head.

| Training configuration | Value |
| --- | --- |
| Maximum sequence length | 64 tokens |
| Padding and truncation | Dynamic padding and truncation |
| Batch size | 16 |
| Epochs per learning rate | 3 |
| Optimizer | AdamW |
| Learning rates tested | `2e-5`, `3e-5`, `5e-5` |
| Selected learning rate | `2e-5` |

The notebook runs on a GPU in Google Colab, saves training checkpoints, and exports validation and test results. BERT achieves 95.29% Macro-F1, below the best classical and static-embedding models in this experiment. Fine-tuning all BERT parameters also introduces a substantially larger computational workload. The recorded training time for the three learning-rate experiments is approximately 16.5 minutes on a Tesla T4; comparative training times were not recorded for Parts 1 and 2.

[Notebook](Part3/part3_GPU_local.ipynb) · [Validation results](Part3/Validation.csv) · [Test results](Part3/Part3_Results.csv) · [Model comparison](Part3/Comparison.csv)

### Part 4 — Sentiment analysis

The NLTK Movie Reviews corpus is used to classify reviews as positive or negative. For word-based representations, preprocessing includes lowercasing, tokenization, punctuation and stopword removal, and POS-aware WordNet lemmatization. Negation words such as **no**, **nor**, and **not** are retained.

#### 4.1 Text representation

Six representations are evaluated: Binary BoW, Count BoW, TF-IDF, Word2Vec, GloVe, and BERT. Word2Vec is trained only on the training reviews using Skip-gram, while GloVe uses pre-trained 100-dimensional vectors. For BERT, the pre-trained model is kept frozen and its 768-dimensional `[CLS]` representation is extracted from the original review text with a maximum length of 128 tokens.

#### 4.2 Classification and comparison

Logistic Regression and Multinomial Naive Bayes are evaluated on all six representations using the same training and test split. For Naive Bayes, dense features are transformed to non-negative values using `MinMaxScaler`, fitted on the training set only.

The evaluation includes classification metrics and confusion matrices. LR with TF-IDF achieves the highest test Macro-F1 (**83.98%**). The best NB result is obtained with Binary BoW (**83.00% Macro-F1**). BERT in this part uses fixed features, unlike the fine-tuned model in Part 3; the two experiments should not be interpreted as identical BERT approaches.

[Source code](Part4/part4.py) · [Complete results](Part4/Part4_Results.csv) · [LR confusion matrices](Part4/Part4_LR.png) · [NB confusion matrices](Part4/Part4_NB.png)

### Results summary

| Part | Best method | Test Accuracy (%) | Test Macro-F1 (%) |
| --- | --- | ---: | ---: |
| 1 | LR + TF-IDF | 99.31 | 98.25 |
| 2 | LR + Word2Vec (NYT) | 98.87 | 97.18 |
| 3 | Fine-tuned BERT | 97.92 | 95.29 |
| 4 | LR + TF-IDF | 84.00 | 83.98 |

![Test Macro-F1 results for news classification and movie review sentiment analysis](HM1_Summary.png)

The [complete experiment report (PDF)](HM1_Report_FA.pdf) contains the detailed methodology, evaluation tables, analysis, and confusion matrices.

### Installation and execution

The local Python scripts were developed with Python 3.13.

Create a virtual environment from the repository root:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or in Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The original course CSV files are required for Parts 1–3 and are not included in this repository. Place them in the following locations:

```text
Datasets/
├── nyt.csv    # columns: text, label
└── ag.csv     # column: text
```

Run the local scripts from the project root:

```bash
python Part1/part1.py
python Part2/part2.py
python Part4/part4.py
```

For Part 3, open `Part3/part3_GPU_local.ipynb` in Google Colab, select a GPU runtime, upload `nyt.csv` to `/content`, and execute the notebook cells in order. GloVe, BERT, and NLTK resources are downloaded automatically when needed. The first execution of Part 4 computes BERT features on the CPU and caches them for subsequent runs.

### Repository structure

```text
.
├── Datasets/
├── Part1/                     # BoW and TF-IDF experiments
├── Part2/                     # Word2Vec and GloVe experiments
├── Part3/                     # BERT fine-tuning notebook and results
├── Part4/                     # Sentiment analysis and confusion matrices
├── preprocessing.py           # Shared NYT preprocessing and splitting
├── HM1_Report_FA.pdf           # Complete experiment report (Persian)
├── HM1_Summary.png             # Visual summary of the results
├── requirements.txt
├── .gitignore
└── README.md
```

## فارسی

### معرفی پروژه

هدف این تمرین، بررسی تأثیر روش‌های بازنمایی متن بر عملکرد مدل‌های طبقه‌بندی است. در این پروژه، روش‌های کلاسیک بازنمایی متن، بردارهای واژه و بازنمایی‌های وابسته به بافت مبتنی بر BERT در دو مسئلهٔ طبقه‌بندی موضوعی اخبار و تحلیل احساسات نقد فیلم بررسی و مقایسه شده‌اند.

### مجموعه‌داده‌ها و معیارهای ارزیابی

| مجموعه‌داده | مشخصات | کاربرد |
| --- | --- | --- |
| NYT News | ۱۱٬۵۱۹ خبر در سه کلاس تجاری، سیاسی و ورزشی | طبقه‌بندی اخبار در بخش‌های ۱ تا ۳ |
| AG News | ۹۰٬۰۰۰ متن خبری بدون برچسب در فایل ارائه‌شده | آموزش بدون نظارت Word2Vec در بخش ۲ |
| NLTK Movie Reviews | ۲٬۰۰۰ نقد فیلم شامل ۱٬۰۰۰ نقد مثبت و ۱٬۰۰۰ نقد منفی | تحلیل احساسات در بخش ۴ |

در سه بخش اول، داده‌های NYT با حفظ نسبت کلاس‌ها به ۹٬۲۱۵ نمونهٔ آموزش، ۱٬۱۵۲ نمونهٔ اعتبارسنجی و ۱٬۱۵۲ نمونهٔ آزمون تقسیم شده‌اند. در بخش چهارم نیز نسبت آموزش و آزمون ۸۰ به ۲۰ است. در هر دو مسئله از `random_state=42` استفاده شده است.

معیارهای ارزیابی شامل Accuracy، Precision، Recall، Macro-F1 و Micro-F1 هستند. در آزمایش‌های خبری، میانگین سادهٔ کلاس‌ها برای Precision و Recall و معیار Macro-F1 اعتبارسنجی برای انتخاب مدل استفاده شده است. در تحلیل احساسات، Precision، Recall و F1 کلاس مثبت نیز گزارش شده‌اند.

### بخش اول — طبقه‌بندی متن با بازنمایی‌های کیسهٔ کلمات

ابتدا متن اخبار با کوچک‌کردن حروف و حذف علائم نگارشی پیش‌پردازش شده است. واژه‌نامه فقط از داده‌های آموزش و با حداقل فراوانی سندی `min_df=3` ساخته شده است.

سه روش بازنمایی مورد بررسی عبارت‌اند از:

- **Binary BoW:** ثبت حضور یا عدم حضور هر واژه در سند.
- **Count BoW:** ثبت تعداد تکرار هر واژه در سند.
- **TF-IDF:** وزن‌دهی به واژه‌ها براساس فراوانی در سند و میزان رواج در مجموعه. IDF تنها از داده‌های آموزش محاسبه شده و نرمال‌سازی L2 اعمال شده است.

برای هر بازنمایی، مدل‌های رگرسیون لجستیک و بیز سادهٔ چندجمله‌ای آموزش دیده‌اند. پارامترهای `C` و `alpha` با استفاده از مجموعهٔ اعتبارسنجی انتخاب شده‌اند.

بهترین نتیجه مربوط به رگرسیون لجستیک با TF-IDF و **Macro-F1 برابر ۹۸٫۲۵٪** است.

[کد بخش اول](Part1/part1.py) · [نتایج کامل](Part1/Part1_Results.csv)

### بخش دوم — بازنمایی واژه‌ها با Word2Vec و GloVe

برای ساخت بردار هر سند، از میانگین بردارهای ۱۰۰بعدی واژه‌های موجود در واژه‌نامه استفاده شده است. واژه‌های خارج از واژه‌نامه از محاسبهٔ میانگین حذف می‌شوند.

سه منبع بردار واژه بررسی شده‌اند:

- **GloVe آماده:** مدل `glove-wiki-gigaword-100`.
- **Word2Vec روی AG News:** آموزش معماری‌های CBOW و Skip-gram با اندازهٔ پنجرهٔ ۵، حداقل فراوانی ۲ و ۱۰ دوره.
- **Word2Vec روی NYT:** آموزش فقط با داده‌های آموزشی NYT و انتخاب معماری Skip-gram براساس مجموعهٔ اعتبارسنجی.

در این بخش از رگرسیون لجستیک استفاده شده است، زیرا مؤلفه‌های بردارهای چگال ممکن است منفی باشند و مستقیماً برای بیز سادهٔ چندجمله‌ای مناسب نیستند.

میانگین‌گیری ساده ترتیب واژه‌ها، اهمیت متفاوت آن‌ها و چندمعنایی واژه‌ها را به‌خوبی مدل نمی‌کند. در گزارش، میانگین‌گیری وزنی با TF-IDF به‌عنوان راهکاری برای لحاظ‌کردن اهمیت واژه‌ها پیشنهاد شده است؛ این راهکار به‌صورت مفهومی بررسی شده و آزمایش مستقلی برای آن انجام نشده است.

بهترین نتیجه مربوط به Word2Vec آموزش‌دیده روی NYT همراه با رگرسیون لجستیک و **Macro-F1 برابر ۹۷٫۱۸٪** است.

[کد بخش دوم](Part2/part2.py) · [نتایج کامل](Part2/Part2_Results.csv)

### بخش سوم — تنظیم دقیق BERT

در این بخش، مدل `bert-base-uncased` برای طبقه‌بندی سه‌کلاسهٔ اخبار تنظیم دقیق شده است. بردار توکن `[CLS]` از آخرین لایهٔ مدل استخراج و به یک لایهٔ طبقه‌بندی خطی داده می‌شود.

| تنظیم | مقدار |
| --- | --- |
| حداکثر طول ورودی | ۶۴ توکن |
| تکمیل و برش دنباله | Padding پویا و Truncation |
| اندازهٔ دسته | ۱۶ |
| تعداد دوره برای هر نرخ یادگیری | ۳ |
| بهینه‌ساز | AdamW |
| نرخ‌های یادگیری بررسی‌شده | `2e-5`، `3e-5`، `5e-5` |
| نرخ یادگیری منتخب | `2e-5` |

آموزش با GPU در Google Colab انجام شده و نوت‌بوک امکان ذخیرهٔ مراحل آموزش و استخراج نتایج را فراهم می‌کند. مدل BERT در مجموعهٔ آزمون به **Macro-F1 برابر ۹۵٫۲۹٪** رسیده است. در این آزمایش، بهترین مدل کلاسیک و بهترین مدل مبتنی بر Word2Vec امتیاز بالاتری به دست آورده‌اند. مجموع زمان آموزش برای سه نرخ یادگیری روی Tesla T4 حدود ۱۶٫۵ دقیقه بوده است. از آنجا که زمان آموزش بخش‌های اول و دوم ثبت نشده، مقایسهٔ عددی سرعت آن‌ها ممکن نیست.

[نوت‌بوک](Part3/part3_GPU_local.ipynb) · [نتایج اعتبارسنجی](Part3/Validation.csv) · [نتایج آزمون](Part3/Part3_Results.csv) · [مقایسهٔ مدل‌ها](Part3/Comparison.csv)

### بخش چهارم — تحلیل احساسات نقد فیلم

در این بخش، نقدهای فیلم به دو دستهٔ مثبت و منفی طبقه‌بندی شده‌اند. پیش‌پردازش روش‌های واژه‌محور شامل کوچک‌کردن حروف، توکن‌سازی، حذف علائم نگارشی و کلمات توقف و لماتیزه‌کردن مبتنی بر نقش دستوری است. واژه‌های منفی‌ساز مانند **no**، **nor** و **not** حفظ شده‌اند.

#### ۴.۱. بازنمایی متن

شش بازنمایی Binary BoW، Count BoW، TF-IDF، Word2Vec، GloVe و BERT استفاده شده‌اند. Word2Vec با معماری Skip-gram فقط روی نقدهای آموزشی آموزش دیده و GloVe از بردارهای آمادهٔ ۱۰۰بعدی استفاده می‌کند. برای BERT، بردار ۷۶۸بعدی `[CLS]` از متن اصلی نقد با حداکثر طول ۱۲۸ توکن استخراج شده است. برخلاف بخش سوم، وزن‌های BERT در این بخش ثابت هستند.

#### ۴.۲. آموزش و مقایسهٔ طبقه‌بندها

رگرسیون لجستیک و بیز سادهٔ چندجمله‌ای با هر شش بازنمایی و با تقسیم یکسان آموزش و آزمون بررسی شده‌اند. برای استفاده از بردارهای چگال در بیز ساده، ویژگی‌ها به کمک `MinMaxScaler` به مقادیر نامنفی تبدیل شده‌اند. پارامترهای این تبدیل فقط از داده‌های آموزش به دست آمده‌اند.

بهترین نتیجهٔ رگرسیون لجستیک با TF-IDF و **Macro-F1 برابر ۸۳٫۹۸٪** به دست آمده است. بهترین نتیجهٔ بیز ساده مربوط به Binary BoW با **Macro-F1 برابر ۸۳٫۰۰٪** است. معیارهای ارزیابی و ماتریس‌های خطا امکان بررسی تفاوت عملکرد دو دسته‌بند را فراهم می‌کنند.

[کد بخش چهارم](Part4/part4.py) · [نتایج کامل](Part4/Part4_Results.csv) · [ماتریس‌های خطای LR](Part4/Part4_LR.png) · [ماتریس‌های خطای NB](Part4/Part4_NB.png)

### خلاصهٔ نتایج

| بخش | بهترین روش | Accuracy (%) | Macro-F1 (%) |
| --- | --- | ---: | ---: |
| ۱ | LR + TF-IDF | 99.31 | 98.25 |
| ۲ | LR + Word2Vec (NYT) | 98.87 | 97.18 |
| ۳ | Fine-tuned BERT | 97.92 | 95.29 |
| ۴ | LR + TF-IDF | 84.00 | 83.98 |

[نمودار خلاصهٔ نتایج](HM1_Summary.png) — [گزارش کامل آزمایش‌ها (PDF)](HM1_Report_FA.pdf)

### نصب و اجرا

کدهای محلی با Python 3.13 توسعه داده شده‌اند. ابتدا محیط مجازی ساخته و فعال می‌شود:

```bash
python -m venv .venv
```

فعال‌سازی در Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

فعال‌سازی در لینوکس یا macOS:

```bash
source .venv/bin/activate
```

نصب کتابخانه‌ها:

```bash
python -m pip install -r requirements.txt
```

فایل‌های اصلی داده‌های خبری همراه مخزن منتشر نشده‌اند و باید از منابع درس تهیه و در پوشهٔ `Datasets` قرار داده شوند:

| فایل | ستون‌های موردنیاز |
| --- | --- |
| `Datasets/nyt.csv` | `text` و `label` |
| `Datasets/ag.csv` | `text` |

اجرای بخش‌های محلی از مسیر اصلی پروژه:

```bash
python Part1/part1.py
python Part2/part2.py
python Part4/part4.py
```

برای اجرای بخش سوم، نوت‌بوک `Part3/part3_GPU_local.ipynb` در Google Colab باز می‌شود. پس از فعال‌سازی GPU و بارگذاری فایل `nyt.csv` در مسیر `/content`، سلول‌های نوت‌بوک به‌ترتیب اجرا می‌شوند.

منابع GloVe، BERT و NLTK در صورت نیاز به‌صورت خودکار دریافت می‌شوند. در اجرای اول بخش چهارم، بردارهای BERT روی CPU استخراج و برای اجراهای بعدی ذخیره می‌شوند.

### گزارش پروژه

[گزارش کامل پروژه](HM1_Report_FA.pdf) شامل جزئیات روش‌ها، کدهای منتخب، جداول ارزیابی، تحلیل نتایج و مقایسهٔ ماتریس‌های خطا است. ساختار پوشه‌های پروژه در بخش انگلیسی README آمده است.

