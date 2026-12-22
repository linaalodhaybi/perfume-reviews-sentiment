"""Train and compare four sentiment models on Arabic perfume-store reviews.

Usage: python compare_models.py [folder with train_shared.csv and test_shared.csv]
Each file needs the columns review_clean and rating (1 to 5 stars).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

LABELS = ["Negative", "Neutral", "Positive"]


def load(path):
    data = pd.read_csv(path)
    labels = np.select([data["rating"] <= 2, data["rating"] == 3], LABELS[:2], LABELS[2])
    return data["review_clean"].fillna("").astype(str), labels


def with_tfidf(model):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), model)


def svm(c):
    return with_tfidf(LinearSVC(C=c, class_weight="balanced", random_state=42, max_iter=10000))


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    x_train, y_train = load(folder / "train_shared.csv")
    x_test, y_test = load(folder / "test_shared.csv")
    assert not set(x_train) & set(x_test), "The same review text is in both train and test"

    models = {
        "Logistic Regression (baseline)": with_tfidf(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        ),
        "Naive Bayes": with_tfidf(MultinomialNB()),
        "Linear SVM (C=1)": svm(1.0),
        "Linear SVM (C=0.1)": svm(0.1),
    }
    print(f"{len(x_train)} training reviews, {len(x_test)} test reviews\n")
    print(f"{'Model':<32}{'Accuracy':>9}{'Macro F1':>10}")
    for name, model in models.items():
        predicted = model.fit(x_train, y_train).predict(x_test)
        print(f"{name:<32}{accuracy_score(y_test, predicted):>9.4f}"
              f"{f1_score(y_test, predicted, average='macro'):>10.4f}")

    best = models["Linear SVM (C=1)"].predict(x_test)
    print("\nLinear SVM (C=1), per class:")
    print(classification_report(y_test, best, labels=LABELS, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
