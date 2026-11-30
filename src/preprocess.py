"""Text preprocessing: lowercasing, HTML/URL removal, negation handling,
tokenisation, stop-word removal and lemmatisation (NLTK + regex)."""
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer


def ensure_nltk_resources():
    """Download the NLTK corpora we need (only the first time)."""
    for resource, path in [("stopwords", "corpora/stopwords"),
                           ("wordnet", "corpora/wordnet"),
                           ("omw-1.4", "corpora/omw-1.4")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


ensure_nltk_resources()

# Negation words carry sentiment ("not good" != "good"), so we keep them even
# though NLTK lists them as stop-words.
NEGATIONS = {"no", "not", "nor", "never", "none", "nobody", "nothing",
             "neither", "nowhere", "cannot", "without"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS
# NLTK's list also contains contraction fragments such as "don", "isn", "wasn".
STOP_WORDS = {w for w in STOP_WORDS if "'" not in w}

_lemmatizer = WordNetLemmatizer()
_tokenizer = RegexpTokenizer(r"[a-z]+")

_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_CONTRACTIONS = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'d\b"), " would"),
]


@lru_cache(maxsize=200_000)
def lemmatize(word: str) -> str:
    # Lemmatise as a verb first ("loved" -> "love"), then as a noun ("movies" -> "movie").
    return _lemmatizer.lemmatize(_lemmatizer.lemmatize(word, pos="v"), pos="n")


def clean_text(text: str) -> str:
    """Turn a raw review into a cleaned, space-separated string of lemmas."""
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("’", "'")
    text = _HTML.sub(" ", text)          # IMDB reviews contain <br /> tags
    text = _URL.sub(" ", text)
    for pattern, repl in _CONTRACTIONS:  # "didn't" -> "did not"
        text = pattern.sub(repl, text)
    tokens = _tokenizer.tokenize(text)   # letters only: drops digits & punctuation
    tokens = [lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


if __name__ == "__main__":
    sample = "I didn't like this movie at ALL!<br /><br />The acting was terrible and the plot made no sense."
    print("Raw:  ", sample)
    print("Clean:", clean_text(sample))
