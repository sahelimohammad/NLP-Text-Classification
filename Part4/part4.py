# %% ۱. ابزارهای مورد نیاز
import sys  # برای دسترسی به ماژول‌های مشترک
from pathlib import Path  # کار با مسیر پوشه‌ها

# پیدا کردن پوشهٔ این بخش در اجرای فایل یا سلول در VS Code
PART_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if (PART_DIR / "Part4").is_dir():
    PART_DIR = PART_DIR / "Part4"
ROOT = PART_DIR.parent  # پوشهٔ اصلی پروژه
sys.path.insert(0, str(ROOT))  # دسترسی به ماژول‌های پروژه

import re  # تشخیص کلمات و شکل کوتاه منفی
import nltk  # دریافت داده‌ها
from nltk.corpus import movie_reviews, stopwords  # نقد فیلم و کلمات توقف
from nltk.stem import WordNetLemmatizer  # پیدا کردن صورت پایهٔ کلمات انگلیسی
import pandas as pd  # ساخت جدول
import numpy as np  # محاسبات برداری
import matplotlib.pyplot as plt  # رسم نمودار
from sklearn.model_selection import train_test_split  # تقسیم داده
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer  # نمایش متن
from sklearn.linear_model import LogisticRegression  # رگرسیون لجستیک
from sklearn.naive_bayes import MultinomialNB  # بیز ساده
from sklearn.preprocessing import MinMaxScaler  # تبدیل ویژگی‌های منفی برای بیز
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score  # معیارها
from sklearn.metrics import ConfusionMatrixDisplay  # رسم ماتریس خطا
from gensim.models import Word2Vec, KeyedVectors  # بردار کلمات
from Part2.part2 import create_embeddings  # همان میانگین‌گیری بخش دوم با حذف کلمات ناشناخته

# %% ۲. دریافت داده و پاک‌سازی یک نظر
def load_resource(name, folder="corpora"):
    try:  # اول نسخهٔ محلی را بررسی می‌کنیم
        nltk.data.find(f"{folder}/{name}/")  # جست‌وجوی مجموعه روی سیستم
    except LookupError:  # اگر فایل موجود نبود
        nltk.download(name, quiet=True, raise_on_error=True)  # دریافت بدون نمایش پیشرفت


lemmatizer = WordNetLemmatizer()  # ابزار تبدیل واژه به صورت پایه


def lemmatize_words(words):
    # تبدیل برچسب‌های دستوری NLTK به کدهای اسم، فعل، صفت و قید در WordNet
    roles = {"N": "n", "V": "v", "J": "a", "R": "r"}
    tagged = nltk.pos_tag(words)  # تشخیص نقش کلمات قبل از حذف کلمات توقف برای حفظ بافت
    lemmas = []  # فهرست واژه‌های پایه
    for word, tag in tagged:  # بررسی هر کلمه و نقش آن
        role = roles.get(tag[0])  # حرف اول برچسب، گروه دستوری را مشخص می‌کند
        if role:  # کلمات با نقش‌های دیگر بدون تغییر می‌مانند
            word = lemmatizer.lemmatize(word, pos=role)  # مثلاً movies به movie تبدیل می‌شود
        lemmas.append(word)  # حفظ ترتیب و تعداد تکرار واژه‌ها
    return lemmas  # بازگرداندن فهرست واژه‌های پایه


def clean_text(text, stops):
    text = text.lower()  # کوچک کردن حروف
    text = re.sub(r"n\s*['’]\s*t\b", " not", text)  # حفظ منفی در کلماتی مثل isn't
    words = re.findall(r"[a-z]+", text)  # جداسازی کلمات و حذف علائم و اعداد
    lemmas = lemmatize_words(words)  # صورت پایه برای BoW، TF-IDF، Word2Vec و GloVe
    words = [lemma for word, lemma in zip(words, lemmas) if word not in stops and lemma not in stops]  # حذف کلمات توقف
    return " ".join(words)  # ساخت متن پاک‌سازی‌شده


def prepare_reviews():
    load_resource("movie_reviews")  # دریافت نقدهای فیلم
    load_resource("stopwords")  # دریافت کلمات توقف
    load_resource("wordnet")  # واژه‌نامهٔ مورد نیاز برای Lemmatization
    load_resource("averaged_perceptron_tagger_eng", "taggers")  # تشخیص نقش دستوری انگلیسی
    stops = set(stopwords.words("english")) - {"no", "nor", "not"}  # حفظ منفی‌کننده‌ها
    rows = []  # هر سطر یک نقد فیلم است
    for file_id in movie_reviews.fileids():  # مرور فایل‌های نقد فیلم
        text = movie_reviews.raw(file_id)  # متن اصلی برای BERT
        label = movie_reviews.categories(file_id)[0]  # برچسب pos یا neg
        clean = clean_text(text, stops)  # پاک‌سازی همین نقد
        rows.append([text, clean, label])  # نگهداری متن اصلی، متن تمیز و برچسب
    df = pd.DataFrame(rows, columns=["text", "clean", "label"])  # ساخت جدول
    return train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])  # تقسیم ۸۰ و ۲۰


# %% ۳. بخش ۴.۱ | ساخت سه نمایش بخش اول
def bow_features(train, test):
    counter = CountVectorizer(token_pattern=r"\b\w+\b")  # هر کلمه یک ستون است
    counts = counter.fit_transform(train["clean"])  # ساخت واژه‌نامه فقط از آموزش
    test_counts = counter.transform(test["clean"])  # استفاده از همان واژه‌نامه
    tfidf = TfidfTransformer(norm="l2").fit(counts)  # یادگیری وزن‌ها از آموزش
    features = {}  # هر روش یک جفت ماتریس آموزش و آزمون دارد
    features["Binary"] = (counts > 0).astype(int), (test_counts > 0).astype(int)  # حضور کلمه
    features["Count"] = counts, test_counts  # تعداد تکرار کلمه
    features["TF-IDF"] = tfidf.transform(counts), tfidf.transform(test_counts)  # وزن کلمه
    return features  # بازگرداندن سه روش


# %% ۴. بخش ۴.۱ | بردارهای ۱۰۰ بعدی
def load_glove():
    path = Path.home() / "gensim-data/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"  # مدل بخش دوم
    if path.exists():  # استفاده از نسخهٔ موجود
        return KeyedVectors.load_word2vec_format(str(path))  # خواندن بردارهای محلی
    import gensim.downloader as api  # دریافت مدل در اولین اجرا
    return api.load("glove-wiki-gigaword-100")  # دانلود بردارهای آماده


def word_features(train, test):
    train_words = train["clean"].str.split()  # کلمات نقدهای آموزشی
    test_words = test["clean"].str.split()  # کلمات نقدهای آزمون
    w2v = Word2Vec(train_words, vector_size=100, window=5, min_count=2,  # ابعاد، پنجره و حداقل تکرار
                   epochs=10, sg=1, seed=42, workers=1)  # آموزش Skip-gram فقط روی داده‌های آموزشی
    glove = load_glove()  # بردارهای آماده
    features = {}  # یک جفت ماتریس برای هر روش
    features["Word2Vec"] = create_embeddings(train_words, w2v.wv), create_embeddings(test_words, w2v.wv)  # میانگین بردارهای آموخته‌شده
    features["GloVe"] = create_embeddings(train_words, glove), create_embeddings(test_words, glove)  # میانگین بردارهای آماده
    return features  # ویژگی‌های هر دو روش


# %% ۵. استخراج بردارهای BERT و استفادهٔ مجدد از آن‌ها
def encode_reviews(texts):
    import torch  # محاسبه روی پردازنده
    from transformers import AutoTokenizer, BertModel  # توکنایزر و مدل آماده
    from transformers.utils import logging  # تنظیم پیام‌های مدل
    logging.disable_progress_bar()  # مخفی کردن نوار پیشرفت بارگذاری
    local = ROOT / "bert-base-uncased"  # مسیر نسخهٔ محلی
    name = local if local.is_dir() else "bert-base-uncased"  # مدل عمومی بدون آموزش روی اخبار
    tokenizer = AutoTokenizer.from_pretrained(name)  # توکنایزر مخصوص BERT
    model = BertModel.from_pretrained(name, add_pooling_layer=False)  # مدل آماده
    model.eval()  # حالت استخراج ویژگی
    vectors = []  # بردارهای نقدها
    for i in range(0, len(texts), 8):  # هر بار هشت نقد
        batch = texts.iloc[i:i+8].tolist()  # برداشتن هشت متن اصلی
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")  # آماده‌سازی ورودی
        with torch.no_grad():  # استخراج بدون آموزش مدل
            output = model(**inputs)  # پردازش گروه جاری
        cls = output.last_hidden_state[:, 0, :]  # انتخاب بردار اولین توکن هر نقد
        vectors.append(cls.numpy().copy())  # ذخیرهٔ بردارها
    return np.vstack(vectors)  # ترکیب همهٔ گروه‌ها


def saved_vectors(path, ids):
    if not path.exists():  # اولین اجرا
        return None  # هنوز برداری ذخیره نشده است
    with np.load(path) as cache:  # خواندن فایل قبلی
        if np.array_equal(cache["ids"], ids):  # ترتیب نقدها باید یکسان باشد
            return cache["vectors"]  # استفاده از بردارهای قبلی
    return None  # ترتیب داده‌ها تغییر کرده است


def bert_features(train, test):
    data = pd.concat([train, test])  # ابتدا آموزش و سپس آزمون
    ids = data.index.to_numpy()  # شناسهٔ هر نقد
    path = PART_DIR / "movie_bert128.npz"  # همان فایل قبلی
    vectors = saved_vectors(path, ids)  # بررسی بردارهای ذخیره‌شده
    if vectors is None:  # فقط در صورت نیاز
        vectors = encode_reviews(data["text"])  # استخراج ویژگی از متن اصلی
        np.savez(path, ids=ids, vectors=vectors)  # ذخیره برای اجرای بعد
    return vectors[:len(train)], vectors[len(train):]  # جداسازی دو مجموعه


# %% ۶. آموزش و پیش‌بینی
def train_lr(x_train, y_train, x_test):
    model = LogisticRegression(max_iter=2000)  # ساخت رگرسیون لجستیک
    model.fit(x_train, y_train)  # آموزش با برچسب‌های واقعی
    return model.predict(x_test)  # تشخیص احساس نقدهای آزمون


def train_nb(x_train, y_train, x_test, method):
    if method in ["Word2Vec", "GloVe", "BERT"]:  # بیز ویژگی منفی نمی‌پذیرد
        scaler = MinMaxScaler(clip=True)  # محدود کردن ویژگی‌ها به بازهٔ صفر تا یک
        x_train = scaler.fit_transform(x_train)  # یادگیری بازه‌ها فقط از آموزش
        x_test = scaler.transform(x_test)  # اعمال همان تبدیل روی آزمون
    model = MultinomialNB(alpha=1)  # ساخت بیز با هموارسازی لاپلاس
    model.fit(x_train, y_train)  # آموزش مدل
    return model.predict(x_test)  # تشخیص احساس نقدهای آزمون


# %% ۷. محاسبهٔ معیارها و رسم ماتریس خطا
def evaluate(y, pred):
    acc = accuracy_score(y, pred)  # نسبت پاسخ‌های درست
    precision = precision_score(y, pred, pos_label="pos", zero_division=0)  # دقت تشخیص نظر مثبت
    recall = recall_score(y, pred, pos_label="pos")  # بازیابی نظرهای مثبت
    f1 = f1_score(y, pred, pos_label="pos")  # اف‌یک کلاس مثبت
    macro = f1_score(y, pred, average="macro")  # میانگین اف‌یک دو کلاس
    micro = f1_score(y, pred, average="micro")  # اف‌یک کل
    return [acc, precision, recall, f1, macro, micro]  # شش معیار ارزیابی


def plot_matrix(y, pred, name, ax):
    chart = ConfusionMatrixDisplay.from_predictions(y, pred, labels=["neg", "pos"], ax=ax, cmap="Blues", colorbar=False)  # سطر واقعی و ستون پیش‌بینی
    ax.set_title(name)  # نام مدل بالای نمودار
    return chart.confusion_matrix.ravel().tolist()  # چهار مقدار TN، FP، FN و TP


def compare(features, train, test):
    columns = ["Accuracy", "Precision", "Recall", "F1", "Macro-F1", "Micro-F1", "TN", "FP", "FN", "TP"]  # ستون‌های گزارش
    results = pd.DataFrame(columns=columns)  # جدول خالی
    fig_lr, axes_lr = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)  # شش نمودار لجستیک
    fig_nb, axes_nb = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)  # شش نمودار بیز
    y_train = train["label"]  # برچسب‌های آموزش
    y_test = test["label"]  # برچسب‌های آزمون

    for i, method in enumerate(features):  # هر بار یک روش نمایش متن
        x_train, x_test = features[method]  # ورودی مشترک دو مدل
        lr = train_lr(x_train, y_train, x_test)  # پیش‌بینی لجستیک
        nb = train_nb(x_train, y_train, x_test, method)  # پیش‌بینی بیز
        lr_counts = plot_matrix(y_test, lr, method, axes_lr.flat[i])  # رسم خطاهای لجستیک
        nb_counts = plot_matrix(y_test, nb, method, axes_nb.flat[i])  # رسم خطاهای بیز
        results.loc["LR - " + method] = evaluate(y_test, lr) + lr_counts  # ثبت نتیجهٔ لجستیک
        results.loc["NB - " + method] = evaluate(y_test, nb) + nb_counts  # ثبت نتیجهٔ بیز

    fig_lr.suptitle("Logistic Regression")  # عنوان شکل اول
    fig_nb.suptitle("Multinomial Naive Bayes")  # عنوان شکل دوم
    fig_lr.savefig(PART_DIR / "Part4_LR.png", dpi=150)  # ذخیرهٔ نمودارهای لجستیک
    fig_nb.savefig(PART_DIR / "Part4_NB.png", dpi=150)  # ذخیرهٔ نمودارهای بیز
    plt.close(fig_lr)  # بستن شکل اول
    plt.close(fig_nb)  # بستن شکل دوم
    return results.sort_values("Macro-F1", ascending=False)  # مرتب‌سازی جدول


# %% ۸. اجرای کامل بخش چهارم
def main():
    train, test = prepare_reviews()  # دریافت و تقسیم داده
    features = bow_features(train, test)  # سه روش مبتنی بر شمارش
    features.update(word_features(train, test))  # افزودن دو نمایش کلمه
    features["BERT"] = bert_features(train, test)  # افزودن بردارهای وابسته به بافت
    results = compare(features, train, test)  # آموزش و ارزیابی ۱۲ ترکیب
    results.to_csv(PART_DIR / "Part4_Results.csv", index_label="Model")  # ذخیرهٔ نتایج کامل
    print(results.iloc[:, :6].round(4).to_string())  # نمایش معیارها بین صفر و یک
    return results  # دسترسی به جدول در اجرای سلولی


if __name__ == "__main__":  # فقط هنگام اجرای مستقیم فایل
    main()  # شروع برنامه
