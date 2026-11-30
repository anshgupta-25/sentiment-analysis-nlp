"""Load a saved model and predict the sentiment of new reviews.

Command line:
    python -m src.predict "This movie was absolutely wonderful!"
    python -m src.predict --model "Naive Bayes" "Boring and far too long."
"""
import argparse
from dataclasses import dataclass

import joblib
import numpy as np

from src.config import BEST_MODEL_FILE, MODEL_FILES, VECTORIZER_PATH
from src.preprocess import clean_text


@dataclass
class Prediction:
    label: str              # "positive" or "negative"
    confidence: float       # probability of the predicted label, 0-1
    positive_prob: float    # probability that the review is positive, 0-1
    clean_text: str         # the review after preprocessing


class SentimentPredictor:
    def __init__(self, model_name: str | None = None):
        if not VECTORIZER_PATH.exists():
            raise FileNotFoundError("No trained model found. Run:  python -m src.train")
        self.model_name = model_name or BEST_MODEL_FILE.read_text().strip()
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.model = joblib.load(MODEL_FILES[self.model_name])

    def predict_many(self, texts: list[str]) -> list[Prediction]:
        cleaned = [clean_text(t) for t in texts]
        probs = self.model.predict_proba(self.vectorizer.transform(cleaned))[:, 1]
        return [Prediction("positive" if p >= 0.5 else "negative",
                           float(max(p, 1 - p)), float(p), c)
                for p, c in zip(probs, cleaned)]

    def predict(self, text: str) -> Prediction:
        return self.predict_many([text])[0]

    def _weights(self) -> np.ndarray:
        """Per-feature weight of the linear model (positive => pushes towards 'positive')."""
        if not hasattr(self, "_w"):
            m = self.model
            if hasattr(m, "coef_"):                      # Logistic Regression
                w = m.coef_[0]
            elif hasattr(m, "feature_log_prob_"):        # Naive Bayes
                w = m.feature_log_prob_[1] - m.feature_log_prob_[0]
            else:                                        # calibrated Linear SVM
                w = np.mean([c.estimator.coef_[0] for c in m.calibrated_classifiers_], axis=0)
            self._w = np.asarray(w).ravel()
            self._names = self.vectorizer.get_feature_names_out()
        return self._w

    def explain(self, text: str) -> dict[str, float]:
        """Contribution of each word / bigram in the review = TF-IDF value x model weight."""
        w = self._weights()
        X = self.vectorizer.transform([clean_text(text)])
        contrib = X.data * w[X.indices]
        return dict(sorted(zip(self._names[X.indices], contrib.tolist()),
                           key=lambda kv: -abs(kv[1])))


def main():
    parser = argparse.ArgumentParser(description="Predict movie review sentiment")
    parser.add_argument("review", nargs="+", help="review text(s) to classify")
    parser.add_argument("--model", choices=list(MODEL_FILES), help="default: best model")
    args = parser.parse_args()
    predictor = SentimentPredictor(args.model)
    print(f"Model: {predictor.model_name}\n")
    for text, p in zip(args.review, predictor.predict_many(args.review)):
        print(f"{p.label.upper():<9} ({p.confidence:.1%})  {text}")


if __name__ == "__main__":
    main()
