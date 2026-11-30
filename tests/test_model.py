import pytest

from src.config import MODEL_FILES, VECTORIZER_PATH

pytestmark = pytest.mark.skipif(not VECTORIZER_PATH.exists(),
                                reason="models not trained yet (python -m src.train)")


@pytest.mark.parametrize("model_name", list(MODEL_FILES))
def test_clear_reviews_are_classified_correctly(model_name):
    from src.predict import SentimentPredictor
    p = SentimentPredictor(model_name)
    pos = p.predict("A brilliant, moving film with wonderful acting. Loved every minute.")
    neg = p.predict("Awful. The worst movie I have ever seen, a total waste of time.")
    assert pos.label == "positive" and pos.confidence > 0.5
    assert neg.label == "negative" and neg.confidence > 0.5
