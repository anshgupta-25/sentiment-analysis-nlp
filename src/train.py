"""Train and compare Logistic Regression, Naive Bayes and Linear SVM on TF-IDF features.

Steps
  1. Load the IMDB CSV
  2. Preprocess every review (cached to data/IMDB_Dataset_clean.csv)
  3. 80/20 stratified train/test split
  4. TF-IDF (unigrams + bigrams), fitted on the training set only
  5. Train the three classifiers
  6. Evaluate: accuracy, precision, recall, F1, confusion matrix
  7. Save models, metrics and plots
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import (BEST_MODEL_FILE, CLEAN_CSV, METRICS_JSON, MODEL_FILES, MODELS_DIR,
                        RANDOM_STATE, RAW_CSV, REPORTS_DIR, TEST_SIZE, VECTORIZER_PATH)
from src.preprocess import clean_text

LABELS = ["negative", "positive"]


def load_data() -> pd.DataFrame:
    if CLEAN_CSV.exists():
        print(f"[1/6] Loading cached preprocessed data from {CLEAN_CSV.name}")
        df = pd.read_csv(CLEAN_CSV)
        df["clean_review"] = df["clean_review"].fillna("")
        return df
    if not RAW_CSV.exists():
        raise SystemExit("Dataset not found. Run:  python -m src.download_data")
    print(f"[1/6] Loading {RAW_CSV.name} and preprocessing...")
    df = pd.read_csv(RAW_CSV)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)
    t = time.time()
    df["clean_review"] = df["review"].map(clean_text)
    print(f"      preprocessed {len(df):,} reviews in {time.time() - t:.0f}s")
    df.to_csv(CLEAN_CSV, index=False)
    return df


def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(C=4.0, max_iter=1000),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        # LinearSVC has no predict_proba; calibration adds probabilities for the app.
        "Linear SVM": CalibratedClassifierCV(LinearSVC(C=0.5), cv=3),
    }


def plot_confusion_matrices(results: dict, path):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.2))
    for ax, (name, r) in zip(axes, results.items()):
        sns.heatmap(np.array(r["confusion_matrix"]), annot=True, fmt=",d", cmap="Blues",
                    cbar=False, xticklabels=LABELS, yticklabels=LABELS, ax=ax,
                    annot_kws={"size": 13})
        ax.set_title(f"{name}\naccuracy = {r['accuracy']:.2%}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results: dict, path):
    metrics = ["accuracy", "precision", "recall", "f1"]
    df = pd.DataFrame({m: [results[n][m] for n in results] for m in metrics}, index=results.keys())
    ax = df.plot(kind="bar", figsize=(9, 4.8), rot=0, width=0.8,
                 color=["#2563eb", "#16a34a", "#f59e0b", "#9333ea"])
    ax.set_ylim(max(0.0, df.values.min() - 0.05), 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the test set")
    ax.legend(loc="lower right", ncol=4)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_top_words(vectorizer, lr_model, path, n=20):
    names = np.array(vectorizer.get_feature_names_out())
    coefs = lr_model.coef_[0]
    order = np.argsort(coefs)
    neg, pos = order[:n], order[-n:][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].barh(names[neg][::-1], coefs[neg][::-1], color="#dc2626")
    axes[0].set_title("Strongest NEGATIVE words / phrases")
    axes[1].barh(names[pos][::-1], coefs[pos][::-1], color="#16a34a")
    axes[1].set_title("Strongest POSITIVE words / phrases")
    for ax in axes:
        ax.set_xlabel("Logistic Regression coefficient")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_data_overview(df: pd.DataFrame, path):
    lengths = df["review"].str.split().str.len()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df["sentiment"].value_counts().reindex(LABELS).plot(
        kind="bar", ax=axes[0], color=["#dc2626", "#16a34a"], rot=0)
    axes[0].set_title("Class distribution")
    axes[0].set_ylabel("Number of reviews")
    for lab, color in zip(LABELS, ["#dc2626", "#16a34a"]):
        axes[1].hist(lengths[df["sentiment"] == lab].clip(upper=1000), bins=50,
                     alpha=0.6, label=lab, color=color)
    axes[1].set_title("Review length (words, clipped at 1000)")
    axes[1].set_xlabel("Words")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    plot_data_overview(df, REPORTS_DIR / "data_overview.png")
    y = (df["sentiment"] == "positive").astype(int).values

    print(f"[2/6] Splitting {len(df):,} reviews 80/20 (stratified)")
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    print("[3/6] Fitting TF-IDF (unigrams + bigrams) on the training set")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                                 max_features=200_000, sublinear_tf=True)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)
    print(f"      feature matrix: {Xtr.shape[0]:,} x {Xtr.shape[1]:,}")
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("[4/6] Training models")
    results, models = {}, build_models()
    for name, model in models.items():
        t = time.time()
        model.fit(Xtr, y_train)
        train_time = time.time() - t
        pred = model.predict(Xte)
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "train_time_sec": round(train_time, 2),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        }
        joblib.dump(model, MODEL_FILES[name])
        (REPORTS_DIR / f"classification_report_{MODEL_FILES[name].stem}.txt").write_text(
            classification_report(y_test, pred, target_names=LABELS, digits=4))
        print(f"      {name:<20} acc={results[name]['accuracy']:.4f}  "
              f"f1={results[name]['f1']:.4f}  ({train_time:.1f}s)")

    print("[5/6] Saving metrics and plots to reports/")
    best = max(results, key=lambda n: results[n]["f1"])
    BEST_MODEL_FILE.write_text(best)
    METRICS_JSON.write_text(json.dumps({
        "dataset_size": len(df), "train_size": len(X_train), "test_size": len(X_test),
        "num_features": Xtr.shape[1], "best_model": best, "models": results}, indent=2))
    table = pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1", "train_time_sec"]]
    table.to_csv(REPORTS_DIR / "model_comparison.csv", float_format="%.4f")
    plot_confusion_matrices(results, REPORTS_DIR / "confusion_matrices.png")
    plot_comparison(results, REPORTS_DIR / "model_comparison.png")
    plot_top_words(vectorizer, models["Logistic Regression"], REPORTS_DIR / "top_words.png")

    print("[6/6] Done.\n")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nBest model (by F1): {best}")


if __name__ == "__main__":
    main()
