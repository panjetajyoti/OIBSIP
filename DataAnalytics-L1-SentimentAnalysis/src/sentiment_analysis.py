import os
import re
import string
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK resources quietly
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Paths (works from root OIBSIP folder or inside project folder)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "sentiment_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

STOP_WORDS = set(stopwords.words("english"))


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove URLs, mentions (@user), hashtags symbol, and numbers
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\d+", "", text)
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Tokenize and remove stopwords
    tokens = word_tokenize(text)
    cleaned_tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(cleaned_tokens)


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "sentiment"]).copy()

    print(f"Total rows: {len(df)}")
    print("\nClass Distribution:")
    print(df["sentiment_label"].value_counts())

    # 1. Class Distribution Bar Chart
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="sentiment_label", palette="viridis")
    plt.title("Sentiment Class Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    # 2. Text Preprocessing
    print("\nPreprocessing text (this may take a few seconds)...")
    df["clean_text"] = df["text"].apply(preprocess_text)
    df = df[df["clean_text"].str.strip() != ""].copy()

    # 3. WordCloud for Positive & Negative Sentiments
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, label, cmap in zip(
        axes, ["Positive", "Negative"], ["Greens", "Reds"]
    ):
        text_blob = " ".join(df[df["sentiment_label"] == label]["clean_text"])
        if text_blob.strip():
            wc = WordCloud(
                width=600, height=400, background_color="white", colormap=cmap
            ).generate(text_blob)
            ax.imshow(wc, interpolation="bilinear")
            ax.set_title(f"{label} Sentiment WordCloud", fontsize=14)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "sentiment_wordclouds.png"), dpi=150)
    plt.close()

    # 4. TF-IDF Vectorization & 80/20 Train-Test Split
    X = df["clean_text"]
    y = df["sentiment"]
    raw_texts = df["text"]

    X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
        X, y, raw_texts, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 5. Train & Evaluate Two Classifiers
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
    }

    report_lines = []
    report_lines.append("SENTIMENT ANALYSIS REPORT\n")
    report_lines.append("=" * 50 + "\n")
    report_lines.append(f"Total Cleaned Samples: {len(df)}\n")
    report_lines.append(
        f"Train Size: {len(X_train)} | Test Size: {len(X_test)}\n"
    )
    report_lines.append("\nClass Distribution:\n")
    report_lines.append(df["sentiment_label"].value_counts().to_string() + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    best_model_name = None
    best_f1 = -1
    best_preds = None

    for idx, (name, model) in enumerate(models.items()):
        print(f"\nTraining {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        print(f"{name} -> Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

        report_lines.append(f"\n--- {name} ---\n")
        report_lines.append(
            f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | Weighted F1: {f1:.4f}\n"
        )
        report_lines.append(
            classification_report(y_test, y_pred, zero_division=0) + "\n"
        )

        # Confusion Matrix Plot
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx])
        axes[idx].set_title(f"Confusion Matrix: {name}")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_preds = y_pred

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()

    # 6. Error Analysis: 5 Misclassified Examples
    misclassified_idx = np.where(y_test.values != best_preds)[0][:5]
    report_lines.append(
        f"\n--- Error Analysis: 5 Misclassified Examples ({best_model_name}) ---\n"
    )
    print(f"\n5 Misclassified Examples ({best_model_name}):")
    for i, m_idx in enumerate(misclassified_idx, 1):
        actual = y_test.values[m_idx]
        pred = best_preds[m_idx]
        sample_text = text_test.values[m_idx]
        line = f"{i}. Actual: {actual} | Predicted: {pred} | Text: {sample_text}\n"
        report_lines.append(line)
        print(line.strip())

    report_lines.append("\n--- Conclusion ---\n")
    report_lines.append(
        f"Best performing model based on weighted F1-score is {best_model_name} (F1 = {best_f1:.4f}).\n"
    )

    report_path = os.path.join(OUTPUT_DIR, "sentiment_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.writelines(report_lines)

    print(f"\nDone! All charts and report saved inside: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()