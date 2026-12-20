import sys  # برای دسترسی به ماژول‌های مشترک
from pathlib import Path  # کار با مسیر پوشه‌ها

# پیدا کردن پوشهٔ این بخش در اجرای فایل یا سلول در VS Code
PART_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if (PART_DIR / "Part2").is_dir():
    PART_DIR = PART_DIR / "Part2"
ROOT = PART_DIR.parent  # پوشهٔ اصلی پروژه
sys.path.insert(0, str(ROOT))  # دسترسی به ماژول‌های پروژه

import pandas as pd
from preprocessing import DATA_DIR, prepare_data

from Part1.part1 import train_lr, evaluate
from sklearn.metrics import f1_score
#بخش دوم

# ==================== Part 2: Word Embeddings ====================


# وارد کردن کتابخانه محاسبات عددی
import numpy as np

# وارد کردن ابزار دانلود مدل‌های آماده
import gensim.downloader as api

# ==================== 3. Document Vector Averaging ====================

# تعریف تابع تبدیل یک خبر به بردار
def get_document_vector(words, model):

    # ایجاد لیست خالی برای ذخیره بردار کلمات
    vectors = []

    # پیمایش کلمات خبر
    for word in words:

        # بررسی وجود کلمه در مدل و نادیده گرفتن کلمات OOV
        if word in model:

            # اضافه کردن بردار کلمه به لیست
            vectors.append(model[word])

    # بررسی وجود حداقل یک کلمه دارای بردار
    if len(vectors) > 0:

        # محاسبه میانگین ستونی بردارهای کلمات
        return np.mean(vectors, axis=0)

    # اگر هیچ کلمه‌ای دارای بردار نبود
    else:

        # برگرداندن بردار صفر با ابعاد مدل
        return np.zeros(model.vector_size)


# ==================== 4. Create Embeddings ====================

# تعریف تابع تبدیل تمام خبرها به بردار
def create_embeddings(documents, model):

    # ایجاد لیست خالی برای ذخیره بردار خبرها
    document_vectors = []

    # پیمایش تک‌تک خبرها
    for words in documents:

        # محاسبه بردار هر خبر
        vector = get_document_vector(words, model)

        # اضافه کردن بردار خبر به لیست
        document_vectors.append(vector)

    # تبدیل لیست بردارها به ماتریس عددی
    return np.array(document_vectors)


def main():
    # دریافت همان داده‌ها برای آموزش و ارزیابی
    train, val, test = prepare_data()

    # ==================== 1. Tokenization ====================

    # تبدیل متن خبرهای آموزشی به لیست کلمات
    train_tokens = train["clean_text"].str.split()

    # تبدیل متن خبرهای اعتبارسنجی به لیست کلمات
    val_tokens = val["clean_text"].str.split()

    # تبدیل متن خبرهای آزمون به لیست کلمات
    test_tokens = test["clean_text"].str.split()


    # ==================== 2. Pre-trained GloVe ====================

    # دانلود و بارگذاری مدل آماده GloVe با بردارهای ۱۰۰ بعدی
    glove = api.load("glove-wiki-gigaword-100")

    # ==================== 5. GloVe Embeddings ====================

    # ساخت ماتریس بردارهای آموزشی
    glove_train = create_embeddings(train_tokens, glove)

    # ساخت ماتریس بردارهای اعتبارسنجی
    glove_val = create_embeddings(val_tokens, glove)

    # ساخت ماتریس بردارهای آزمون
    glove_test = create_embeddings(test_tokens, glove)


    # ==================== 6. Logistic Regression ====================

    # آموزش مدل و انتخاب بهترین C با استفاده از تابع بخش اول
    lr_glove = train_lr(glove_train, glove_val, train, val)


    # ==================== 7. AG News Dataset ====================

    # وارد کردن کلاس آموزش مدل Word2Vec
    from gensim.models import Word2Vec

    # خواندن دیتاست AG News
    ag_df = pd.read_csv(DATA_DIR / "ag.csv")

    # حذف ردیف‌هایی که متن ندارند
    ag_df = ag_df.dropna(subset=["text"])

    # تبدیل حروف بزرگ به کوچک
    ag_df["clean_text"] = ag_df["text"].str.lower()

    # حذف علائم نگارشی و فاصله‌های اضافی
    ag_df["clean_text"] = ag_df["clean_text"].str.replace(r"[\W_]+", " ", regex=True)

    # حذف فاصله‌های ابتدا و انتهای متن
    ag_df["clean_text"] = ag_df["clean_text"].str.strip()

    # تبدیل متن هر خبر به لیست کلمات
    ag_tokens = ag_df["clean_text"].str.split()


    # ==================== 8. Word2Vec AG News - CBOW ====================

    # ساخت و آموزش مدل Word2Vec با معماری CBOW
    w2v_cbow = Word2Vec(
        sentences=ag_tokens,    # متن‌های توکن‌سازی‌شده AG News
        vector_size=100,        # تعداد ابعاد بردار هر کلمه
        window=5,               # حداکثر فاصله کلمات اطراف
        min_count=2,            # حذف کلمات با کمتر از دو تکرار
        epochs=10,              # تعداد دفعات آموزش روی کل داده‌ها
        sg=0,                   # انتخاب معماری CBOW
        seed=42,                # تعیین مقدار اولیه تصادفی
        workers=1               # استفاده از یک پردازشگر برای تکرارپذیری بهتر
    )

    # تبدیل خبرهای آموزشی NYT به بردار با مدل CBOW
    cbow_train = create_embeddings(train_tokens, w2v_cbow.wv)

    # تبدیل خبرهای اعتبارسنجی NYT به بردار
    cbow_val = create_embeddings(val_tokens, w2v_cbow.wv)

    # تبدیل خبرهای آزمون NYT به بردار
    cbow_test = create_embeddings(test_tokens, w2v_cbow.wv)

    # آموزش رگرسیون لجستیک و انتخاب بهترین C
    lr_cbow = train_lr(cbow_train, cbow_val, train, val)


    # ==================== 9. Word2Vec AG News - Skip-gram ====================

    # ساخت و آموزش مدل Word2Vec با معماری Skip-gram
    w2v_skipgram = Word2Vec(
        sentences=ag_tokens,    # متن‌های توکن‌سازی‌شده AG News
        vector_size=100,        # تعداد ابعاد بردار هر کلمه
        window=5,               # حداکثر فاصله کلمات اطراف
        min_count=2,            # حذف کلمات با کمتر از دو تکرار
        epochs=10,              # تعداد دفعات آموزش روی کل داده‌ها
        sg=1,                   # انتخاب معماری Skip-gram
        seed=42,                # تعیین مقدار اولیه تصادفی
        workers=1               # استفاده از یک پردازشگر
    )

    # تبدیل خبرهای آموزشی NYT به بردار با مدل Skip-gram
    skipgram_train = create_embeddings(train_tokens, w2v_skipgram.wv)

    # تبدیل خبرهای اعتبارسنجی NYT به بردار
    skipgram_val = create_embeddings(val_tokens, w2v_skipgram.wv)

    # تبدیل خبرهای آزمون NYT به بردار
    skipgram_test = create_embeddings(test_tokens, w2v_skipgram.wv)

    # آموزش رگرسیون لجستیک و انتخاب بهترین C
    lr_skipgram = train_lr(skipgram_train, skipgram_val, train, val)


    # ==================== 10. Compare CBOW and Skip-gram ====================

    # پیش‌بینی داده‌های اعتبارسنجی با مدل CBOW
    cbow_pred = lr_cbow.predict(cbow_val)

    # پیش‌بینی داده‌های اعتبارسنجی با مدل Skip-gram
    skipgram_pred = lr_skipgram.predict(skipgram_val)

    # محاسبه Macro-F1 اعتبارسنجی مدل CBOW
    cbow_score = f1_score(val["label"], cbow_pred, average="macro")

    # محاسبه Macro-F1 اعتبارسنجی مدل Skip-gram
    skipgram_score = f1_score(val["label"], skipgram_pred, average="macro")

    # نمایش امتیاز مدل CBOW
    print("CBOW Macro-F1:", round(cbow_score, 4))

    # نمایش امتیاز مدل Skip-gram
    print("Skip-gram Macro-F1:", round(skipgram_score, 4))

    # بررسی بهتر بودن معماری CBOW
    if cbow_score >= skipgram_score:

        # انتخاب معماری CBOW
        best_sg = 0

        # نمایش معماری منتخب
        print("Best Architecture: CBOW")

    # در صورت بهتر بودن Skip-gram
    else:

        # انتخاب معماری Skip-gram
        best_sg = 1

        # نمایش معماری منتخب
        print("Best Architecture: Skip-gram")


    # ==================== 11. Word2Vec NYT ====================

    # آموزش مدل Word2Vec فقط روی خبرهای آموزشی NYT
    w2v_nyt = Word2Vec(
        sentences=train_tokens,    # استفاده فقط از داده‌های آموزشی NYT
        vector_size=100,           # تعداد ابعاد بردار هر کلمه
        window=5,                  # حداکثر فاصله کلمات اطراف
        min_count=2,               # حداقل تعداد تکرار هر کلمه
        epochs=10,                 # تعداد دفعات آموزش
        sg=best_sg,                # استفاده از معماری منتخب مرحله قبل
        seed=42,                   # تعیین مقدار اولیه تصادفی
        workers=1                  # استفاده از یک پردازشگر
    )

    # تبدیل خبرهای آموزشی به بردارهای Word2Vec
    nyt_train = create_embeddings(train_tokens, w2v_nyt.wv)

    # تبدیل خبرهای اعتبارسنجی به بردارهای Word2Vec
    nyt_val = create_embeddings(val_tokens, w2v_nyt.wv)

    # تبدیل خبرهای آزمون به بردارهای Word2Vec
    nyt_test = create_embeddings(test_tokens, w2v_nyt.wv)

    # آموزش رگرسیون لجستیک و انتخاب بهترین C
    lr_nyt = train_lr(nyt_train, nyt_val, train, val)


    # ==================== 12. Evaluation ====================

    # تعیین نام ستون‌های جدول نتایج
    columns = ["Accuracy", "Precision", "Recall", "Macro-F1", "Micro-F1"]

    # ساخت جدول خالی برای ذخیره نتایج بخش دوم
    results_part2 = pd.DataFrame(columns=columns)

    # ارزیابی مدل GloVe با استفاده از تابع evaluate بخش اول
    results_part2.loc["GloVe"] = evaluate(lr_glove, glove_test, test)

    # ارزیابی مدل Word2Vec آموزش‌دیده روی AG News با CBOW
    results_part2.loc["Word2Vec AG - CBOW"] = evaluate(lr_cbow, cbow_test, test)

    # ارزیابی مدل Word2Vec آموزش‌دیده روی AG News با Skip-gram
    results_part2.loc["Word2Vec AG - Skip-gram"] = evaluate(lr_skipgram, skipgram_test, test)

    # ارزیابی مدل Word2Vec آموزش‌دیده روی NYT
    results_part2.loc["Word2Vec NYT"] = evaluate(lr_nyt, nyt_test, test)


    # ==================== 13. Comparison ====================

    # مرتب‌سازی نتایج براساس بیشترین Macro-F1
    results_part2 = results_part2.sort_values(by="Macro-F1", ascending=False)

    # ذخیره نتایج بخش دوم در فایل CSV
    results_part2.to_csv(PART_DIR / "Part2_Results.csv")

    # نمایش جدول نتایج به درصد با دو رقم اعشار
    print((results_part2 * 100).round(2).to_string())
    return results_part2


if __name__ == "__main__":
    main()
