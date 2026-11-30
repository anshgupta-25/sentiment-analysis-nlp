"""Central paths and settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_CSV = DATA_DIR / "IMDB_Dataset.csv"          # columns: review, sentiment
CLEAN_CSV = DATA_DIR / "IMDB_Dataset_clean.csv"  # adds: clean_review

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "Naive Bayes": MODELS_DIR / "naive_bayes.joblib",
    "Linear SVM": MODELS_DIR / "linear_svm.joblib",
}
BEST_MODEL_FILE = MODELS_DIR / "best_model.txt"
METRICS_JSON = REPORTS_DIR / "metrics.json"

TEST_SIZE = 0.20
RANDOM_STATE = 42
