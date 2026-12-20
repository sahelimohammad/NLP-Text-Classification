import sys  # برای دسترسی به ماژول‌های مشترک
from pathlib import Path  # کار با مسیر پوشه‌ها

# پیدا کردن پوشهٔ این بخش در اجرای فایل یا سلول در VS Code
PART_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if (PART_DIR / "Part1").is_dir():
    PART_DIR = PART_DIR / "Part1"
ROOT = PART_DIR.parent  # پوشهٔ اصلی پروژه
sys.path.insert(0, str(ROOT))  # دسترسی به ماژول‌های پروژه

import pandas as pd
from preprocessing import prepare_data
from sklearn.naive_bayes import MultinomialNB


#Logistic Regression
# وارد کردن کلاس رگرسیون لجستیک
from sklearn.linear_model import LogisticRegression

# وارد کردن معیار F1 برای انتخاب بهترین مدل
from sklearn.metrics import f1_score


# تعریف تابع آموزش رگرسیون لجستیک
def train_lr(X_train, X_val, train, val):

    # تعریف مقادیر مختلف پارامتر C
    C_values = [0.01, 0.1, 1, 10, 100]

    # مقدار اولیه بهترین امتیاز
    best_score = -1

    # پیمایش مقادیر مختلف C
    for C in C_values:

        # ساخت مدل با مقدار فعلی C
        model = LogisticRegression(C=C, max_iter=2000)

        # آموزش مدل با داده‌های آموزشی
        model.fit(X_train, train["label"])

        # پیش‌بینی موضوع خبرهای اعتبارسنجی
        y_pred = model.predict(X_val)

        # محاسبه میانگین F1 سه کلاس
        score = f1_score(val["label"], y_pred, average="macro")

        # نمایش مقدار C و امتیاز اعتبارسنجی
        #print("C =", C, "Macro-F1 =", round(score, 4))

        # بررسی بهتر بودن امتیاز مدل فعلی
        if score > best_score:

            # ذخیره بهترین امتیاز
            best_score = score

            # ذخیره بهترین مدل آموزش‌دیده
            best_model = model

    # نمایش بهترین مقدار C
    #print("Best C:", best_model.C)

    # نمایش بهترین امتیاز اعتبارسنجی
    #print("Best Macro-F1:", round(best_score, 4))

    # برگرداندن بهترین مدل
    return best_model

#naive bayes

# وارد کردن کلاس بیز ساده چندجمله‌ای


# تعریف تابع آموزش مدل بیز
def train_nb(X_train, X_val, train, val):

    # تعریف مقادیر مختلف پارامتر آلفا
    alpha_values = [0.01, 0.1, 0.5, 1, 2, 5]

    # مقدار اولیه بهترین امتیاز
    best_score = -1
    #f1 is 0<=f1<=1

    # پیمایش مقادیر مختلف آلفا
    for alpha in alpha_values:

        # ساخت مدل با مقدار فعلی آلفا
        model = MultinomialNB(alpha=alpha)

        # آموزش مدل با داده‌های آموزشی
        model.fit(X_train, train["label"])

        # پیش‌بینی موضوع خبرهای اعتبارسنجی
        y_pred = model.predict(X_val)

        # محاسبه میانگین F1 سه کلاس
        score = f1_score(val["label"], y_pred, average="macro")

        # نمایش مقدار آلفا و امتیاز اعتبارسنجی
        #print("Alpha =", alpha, "Macro-F1 =", round(score, 4))

        # بررسی بهتر بودن امتیاز مدل فعلی
        if score > best_score:

            # ذخیره بهترین امتیاز
            best_score = score

            # ذخیره بهترین مدل آموزش‌دیده
            best_model = model

    # نمایش بهترین مقدار آلفا
    #print("Best Alpha:", best_model.alpha)

    # نمایش بهترین امتیاز اعتبارسنجی
    #print("Best Macro-F1:", round(best_score, 4))

    # برگرداندن بهترین مدل
    return best_model

#evaluation

# وارد کردن معیارهای ارزیابی مدل
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# تعریف تابع مشترک برای ارزیابی تمام مدل‌ها
def evaluate(model, X_test, test):

    # پیش‌بینی موضوع خبرهای آزمون توسط مدل
    y_pred = model.predict(X_test)

    # دریافت موضوع واقعی خبرهای آزمون
    y_true = test["label"]

    # محاسبه نسبت کل پیش‌بینی‌های صحیح
    accuracy = accuracy_score(y_true, y_pred)

    # محاسبه میانگین Precision سه کلاس
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    #در چنین شرایطی مقدار صفر رو برای اون معیار در نظر بگیره چون تعریف نشده میشه تقسیم بر صفر.
    # محاسبه میانگین Recall سه کلاس
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    # برای گرفتن میانگین ریکال ها چون هر کلاس ریکال خودش رو داره و برای اعلام یک عدد میانگین همه رو میگیریم این میشه همون ماکرو
    # محاسبه میانگین F1 سه کلاس با وزن برابر
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    # محاسبه F1 با تجمیع آمار تمام کلاس‌ها
    micro_f1 = f1_score(y_true, y_pred, average="micro")

    # برگرداندن پنج معیار در قالب یک لیست
    return [accuracy, precision, recall, macro_f1, micro_f1]


def main():
    # دریافت همان داده‌ها برای آموزش و ارزیابی
    train, val, test = prepare_data()

    """
        مدل‌های یادگیری ماشین ما مثل Logistic Regression ورودی عددی می‌خوان. پس باید این جملات رو به بردارهای عددی تبدیل کنیم.

    اما قبلش باید مشخص کنیم هر خانه از بردار نماینده کدوم کلمه است.

    اینجاست که Vocabulary به کار میاد.

    تمام کلمات منحصربه‌فرد رو استخراج می‌کنیم.
    
    """


    # وارد کردن کلاس استخراج کلمات
    from sklearn.feature_extraction.text import CountVectorizer

    # ساخت آبجکت برای استخراج کلمات
    vectorizer = CountVectorizer(token_pattern=r"\b\w+\b")

    r"""r	رشته خام (Raw String)
    \b	مرز کلمه (Word Boundary)
    \w	حروف، اعداد و زیرخط
    +	یک یا چند تکرار
    \bمرز پایان کلمه
    """

    # ساخت واژه‌نامه از خبرهای آموزشی
    vectorizer.fit(train["clean_text"])

    # دریافت کلمات منحصربه‌فرد
    vocabulary = vectorizer.get_feature_names_out()
    # این متد هست برا همون پرانتز داره
    #این متد نام ویژگی‌هایی که آبجکت یاد گرفته رو به ترتیب شماره ستون برمی‌گردونه.

    # نمایش تعداد کلمات
    #print(len(vocabulary))

    # نمایش ۳۰ کلمه اول
    #print(vocabulary[:30])


    # دریافت دیکشنری کلمات و شماره آن‌ها
    word_dict = vectorizer.vocabulary_
    # این صفت هست برای همین پرانتز نداره

    # نمایش ۱۰ کلمه و شماره مربوط به آن‌ها
    #print(list(word_dict.items())[:10])

    #-----------------------------------------------------------------------


    #tf/idf


    #در مرحله قبلی تمام کلمات منحصربه‌فرد رو استخراج کردیم، حتی کلماتی که فقط در یک خبر وجود داشتن. حالا می‌خوایم فقط کلماتی باقی بمونن که حداقل در سه خبر مختلف دیده شدن.
    # ساخت آبجکت جدید برای حذف کلمات کم‌تکرار
    vectorizer = CountVectorizer(
        min_df=3,                    # حضور در حداقل سه خبر مختلف
        token_pattern=r"\b\w+\b"     # الگوی استخراج کلمات
    )

    # یادگیری واژه‌نامه جدید از داده‌های آموزشی
    vectorizer.fit(train["clean_text"])
    #بعد کلمات تکراری در واژه‌نامه فقط یک بار در نظر گرفته می‌شن و به هر کلمه یک شماره ستون اختصاص داده می‌شه.
    #این خط تمام متن‌های آموزشی رو بررسی می‌کنه، کلمات منحصربه‌فرد رو پیدا می‌کنه و به هر کلمه یک شماره اختصاص می‌ده.
    # دریافت کلمات باقی‌مانده
    final_vocabulary = vectorizer.get_feature_names_out()


    # نمایش تعداد کلمات قبل از فیلتر
    #print("Before:", len(vocabulary))

    # نمایش تعداد کلمات بعد از فیلتر
    #print("After:", len(final_vocabulary))

    # نمایش تعداد کلمات حذف‌شده
    #print("Removed:", len(vocabulary) - len(final_vocabulary))

    #--------------------------------------------------------------------------


    # تبدل کلمات منحصر بفرد به بردار با سه روش
    #count bow
    #دتعداد تکرار هر کلمه رو در هر خبر محاسبه میکنیم

    # تبدیل متن‌های آموزشی به بردار شمارش کلمات
    count_train = vectorizer.transform(train["clean_text"])

    # تبدیل متن‌های اعتبارسنجی به بردار شمارش کلمات
    count_val = vectorizer.transform(val["clean_text"])

    # تبدیل متن‌های آزمون به بردار شمارش کلمات
    count_test = vectorizer.transform(test["clean_text"])

    # نمایش ابعاد ماتریس داده‌های آموزشی
    #print("Train:", count_train.shape)

    # نمایش ابعاد ماتریس داده‌های اعتبارسنجی
    #print("Validation:", count_val.shape)

    # نمایش ابعاد ماتریس داده‌های آزمون
    #print("Test:", count_test.shape)

    """
    متد transform() تعداد تکرار هر کلمه رو در هر خبر محاسبه می‌کنه.
    به این ماتریس Document-Term Matrix یا ماتریس سند-واژه می‌گن.
    - هر سطر نماینده یک خبر
    - هر ستون نماینده یک کلمه
    - هر خانه نماینده تعداد تکرار اون کلمه در اون خبر
    [
        [2, 1, 0, 0],
        [1, 0, 1, 1],
        [0, 3, 0, 1]
    ]

    ۳. چرا تعداد ستون‌های هر سه مجموعه یکسانه؟
    چون برای هر سه مجموعه از همون واژه‌نامه ثابت استفاده کردیم.

    اگر کلمه جدیدی در Test وجود داشته باشه که داخل Vocabulary ما نباشه، نادیده گرفته می‌شه.

    به این کلمات OOV یا Out Of Vocabulary می‌گن.

    """

    #Binary BOW
    """اما در Binary فقط می‌خوایم بدونیم آیا کلمه در خبر وجود داره یا خیر؟
    - اگر وجود داشته باشه ← 1
    - اگر وجود نداشته باشه ← 0
    تعداد تکرار دیگه اهمیتی نداره.
    """

    # تبدیل بردارهای شمارشی آموزش به بردار دودویی
    binary_train = (count_train > 0).astype(int)
    #این شرط روی تک‌تک عناصر ماتریس بررسی می‌شه و نتیجه از نوع Boolean هست.
    #متد astype() برای تغییر نوع داده عناصر آرایه یا ماتریس استفاده می‌شه.


    # تبدیل بردارهای شمارشی اعتبارسنجی به بردار دودویی
    binary_val = (count_val > 0).astype(int)

    # تبدیل بردارهای شمارشی آزمون به بردار دودویی
    binary_test = (count_test > 0).astype(int)

    # نمایش ابعاد ماتریس آموزش
    #print("Train:", binary_train.shape)

    # نمایش ابعاد ماتریس اعتبارسنجی
    #print("Validation:", binary_val.shape)

    # نمایش ابعاد ماتریس آزمون
    #print("Test:", binary_test.shape)


    #tf-idf

    # وارد کردن کلاس محاسبه TF-IDF
    from sklearn.feature_extraction.text import TfidfTransformer

    # ساخت آبجکت با نرمال‌سازی L2
    tfidf = TfidfTransformer(norm="l2")
    # اون همون ال 2 هست نه 12


    # محاسبه و یادگیری IDF فقط از داده‌های آموزشی
    tfidf.fit(count_train)
    """
    ماتریس Count رو دریافت می‌کنه و برای هر ستون بررسی می‌کنه که اون کلمه در چند سند مختلف وجود داشته.

    سپس IDF هر کلمه رو محاسبه و داخل آبجکت ذخیره می‌کنه.

    tfidf.idf_
    یک Attribute هست که وزن IDF تمام کلمات داخلش ذخیره شده.

    تعداد این وزن‌ها باید برابر تعداد کلمات واژه‌نامه نهایی باشه.
    چرا فقط count_train؟
    چون استاد تأکید کرده IDF فقط از داده‌های آموزشی محاسبه بشه تا Data Leakage اتفاق نیفته.

    """

    # نمایش تعداد وزن‌های IDF
    #print(len(tfidf.idf_))

    # نمایش ۱۰ وزن اول
    #print(tfidf.idf_[:10])


    # فقط یک بار محاسبه IDF
    #tfidf.fit(count_train)
    # استفاده از همان IDF برای هر سه مجموعه

    # تبدیل ماتریس شمارشی آموزش به TF-IDF
    tfidf_train = tfidf.transform(count_train)
    # محاسبه TF-IDF و انجام نرمال‌سازی L2
    # تو هر سه بالایی انجام میشه تو این ترنسفور
    #برای اینکه طولانی بودن خبرها به‌تنهایی باعث بزرگ‌تر شدن اندازه بردار نشه، از نرمال‌سازی استفاده می‌کنیم.

    # تبدیل ماتریس شمارشی اعتبارسنجی به TF-IDF
    tfidf_val = tfidf.transform(count_val)

    # تبدیل ماتریس شمارشی آزمون به TF-IDF
    tfidf_test = tfidf.transform(count_test)

    # نمایش ابعاد ماتریس آموزش
    #print("Train:", tfidf_train.shape)

    # نمایش ابعاد ماتریس اعتبارسنجی
    #print("Validation:", tfidf_val.shape)

    # نمایش ابعاد ماتریس آزمون
    #print("Test:", tfidf_test.shape)

    #پس در پروژه خودمون، تمام عناصر بردار TF-IDF بین صفر و یک هستن و طول هر بردار غیرصفر دقیقاً یکه.
    # دقت کن طول بردار یعنی جذر مجموع مربع عناصر که بعد از نرمال سازی میشه یک و اگر خود عناصر مقدار منفی نداشته باشن که اینجا هم ندارن میشه بعد از نرمال سازی بین صفر و یک 


    #-----------------------------------------------------------------

    # آموزش مدل با روش Count BoW

    lr_count = train_lr(count_train, count_val, train, val)

    # آموزش مدل با روش Binary BoW

    lr_binary = train_lr(binary_train, binary_val, train, val)

    # آموزش مدل با روش TF-IDF

    lr_tfidf = train_lr(tfidf_train, tfidf_val, train, val)

    # آموزش مدل بیز با روش Count BoW

    nb_count = train_nb(count_train, count_val, train, val)

    # آموزش مدل بیز با روش Binary BoW

    nb_binary = train_nb(binary_train, binary_val, train, val)

    # آموزش مدل بیز با روش TF-IDF

    nb_tfidf = train_nb(tfidf_train, tfidf_val, train, val)

    # تعیین نام ستون‌های جدول نتایج
    columns = ["Accuracy", "Precision", "Recall", "Macro-F1", "Micro-F1"]

    # ساخت یک جدول خالی برای ذخیره نتایج
    results = pd.DataFrame(columns=columns)


    # ---------------- Logistic Regression ----------------

    # ارزیابی رگرسیون لجستیک با روش Count
    results.loc["LR - Count"] = evaluate(lr_count, count_test, test)

    # ارزیابی رگرسیون لجستیک با روش Binary
    results.loc["LR - Binary"] = evaluate(lr_binary, binary_test, test)

    # ارزیابی رگرسیون لجستیک با روش TF-IDF
    results.loc["LR - TF-IDF"] = evaluate(lr_tfidf, tfidf_test, test)


    # ---------------- Naive Bayes ----------------

    # ارزیابی بیز با روش Count
    results.loc["NB - Count"] = evaluate(nb_count, count_test, test)

    # ارزیابی بیز با روش Binary
    results.loc["NB - Binary"] = evaluate(nb_binary, binary_test, test)

    # ارزیابی بیز با روش TF-IDF
    results.loc["NB - TF-IDF"] = evaluate(nb_tfidf, tfidf_test, test)


    # نمایش جدول نتایج با چهار رقم اعشار
    #results.round(4)


    # مرتب کردن مدل‌ها براساس بیشترین Macro-F1
    results = results.sort_values(by="Macro-F1", ascending=False)

    # ذخیره جدول نتایج در فایل CSV
    results.to_csv(PART_DIR / "Part1_Results.csv")

    # تبدیل نتایج به درصد و نمایش با دو رقم اعشار
    print((results * 100).round(2).to_string())


    #matplotlib
    # وارد کردن کتابخانه رسم نمودار
    import matplotlib.pyplot as plt

    # رسم نمودار مقایسه Accuracy و Macro-F1 به درصد
    (results[["Accuracy", "Macro-F1"]] * 100).plot(
        kind="bar",                 # نمودار میله‌ای
        figsize=(11, 5),            # اندازه نمودار
        color=["steelblue", "orange"]  # رنگ میله‌ها
    )

    # تعیین عنوان نمودار
    plt.title("Comparison of Six Classification Models")

    # تعیین عنوان محور افقی
    plt.xlabel("Models")

    # تعیین عنوان محور عمودی
    plt.ylabel("Score (%)")

    # تعیین محدوده محور عمودی
    plt.ylim(0, 100)

    # چرخاندن نام مدل‌ها
    plt.xticks(rotation=30)

    # نمایش خطوط راهنمای افقی
    plt.grid(axis="y", alpha=0.3)

    # تنظیم فاصله اجزای نمودار
    plt.tight_layout()

    # نمایش نمودار
    plt.show()


    #--------------------------------------------------------
    return results


if __name__ == "__main__":
    main()
