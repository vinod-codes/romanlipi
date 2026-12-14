"""
romanlipi — train.py
====================
Trains the language identifier and reports honest, measured results.

Model: the classic language-identification recipe
--------------------------------------------------
1. TF-IDF over CHARACTER n-grams (analyzer="char_wb", n-grams of 3-5
   characters, words padded with spaces so word edges count too).
2. LogisticRegression on top of those features.

Why character n-grams work for language ID (plain words):
different languages have different favourite letter combinations.
Tamil written in Roman letters loves "zh", "nga", "da"; Kannada
loves "beku", "illa", "nange"; Malayalam loves "alle", "aanu",
"chetta"; English loves "the", "ing", "tion". A single word can be
shared between languages ("super" appears everywhere), but the
*pattern of letter chunks* across a whole sentence is a fingerprint
of the language. Character n-grams catch that fingerprint even when
the words are spelled inconsistently, which Romanised typing always
is ("sapadu" vs "saapadu"). TF-IDF just turns "how often does this
chunk appear here, vs how common is it everywhere" into numbers,
and logistic regression learns which chunks vote for which language.

Split: stratified 80/20 (train/test), random_state=42, so every
language keeps its 80/20 share in both halves.

Outputs
-------
- Prints accuracy, per-class precision/recall/F1 and the confusion
  matrix (also saved as results/confusion_matrix.png).
- Saves the trained pipeline to model.joblib so predict.py can use it.
- Writes results/metrics.json with the same numbers, for the README.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no screen needed — save the plot to a file
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA = "data/dataset.csv"
MODEL_PATH = "model.joblib"
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

LANGUAGES = ["english", "kannada", "malayalam", "tamil"]  # fixed label order


def main():
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df)} rows")
    print(df["language"].value_counts().to_string())

    # Stratified split: each language keeps its share in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["language"],
        test_size=0.20, stratify=df["language"], random_state=42,
    )
    print(f"\nTrain: {len(X_train)} rows | Test: {len(X_test)} rows")

    # The model: character n-gram TF-IDF + logistic regression.
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",   # character n-grams inside word boundaries
            ngram_range=(3, 5),   # chunks of 3, 4 and 5 characters
            max_features=50_000,  # keep the 50k most useful chunks
            sublinear_tf=True,    # dampen very frequent chunks
        )),
        ("clf", LogisticRegression(
            max_iter=1000,        # let the solver converge properly
            C=10,                 # mild regularisation; a reasonable
                                   # starting value — no grid search was run
            # (sklearn >= 1.5: multinomial loss is the default, no flag needed)
        )),
    ])

    print("\nTraining... (this takes a minute or two on CPU)")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== TEST ACCURACY: {acc:.4f} ({acc:.1%}) ===")

    report = classification_report(
        y_test, y_pred, labels=LANGUAGES, digits=4, output_dict=True
    )
    print("\nPer-class precision / recall / F1:")
    print(classification_report(y_test, y_pred, labels=LANGUAGES, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=LANGUAGES)
    print("Confusion matrix (rows = true language, columns = predicted):")
    print("            " + "  ".join(f"{l[:7]:>7}" for l in LANGUAGES))
    for lang, row in zip(LANGUAGES, cm):
        print(f"{lang:>10}  " + "  ".join(f"{v:7d}" for v in row))

    # Save the model for predict.py.
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    # Save metrics for the README.
    metrics = {
        "test_size": len(X_test),
        "train_size": len(X_train),
        "accuracy": round(acc, 4),
        "per_class": {
            lang: {
                "precision": round(report[lang]["precision"], 4),
                "recall": round(report[lang]["recall"], 4),
                "f1": round(report[lang]["f1-score"], 4),
                "support": int(report[lang]["support"]),
            }
            for lang in LANGUAGES
        },
        "confusion_matrix": {
            "labels": LANGUAGES,
            "rows_true_cols_pred": cm.tolist(),
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Metrics saved to results/metrics.json")

    # Confusion-matrix heatmap.
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LANGUAGES)))
    ax.set_yticks(range(len(LANGUAGES)))
    ax.set_xticklabels(LANGUAGES)
    ax.set_yticklabels(LANGUAGES)
    ax.set_xlabel("Predicted language")
    ax.set_ylabel("True language")
    ax.set_title(f"romanlipi confusion matrix (test n={len(X_test)})")
    for i in range(len(LANGUAGES)):
        for j in range(len(LANGUAGES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=150)
    print("Confusion matrix plot saved to results/confusion_matrix.png")


if __name__ == "__main__":
    main()
