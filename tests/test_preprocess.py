from src.preprocess import clean_text


def test_lowercase_and_html_removed():
    assert clean_text("GREAT Movie<br /><br />") == "great movie"


def test_stopwords_removed_but_negations_kept():
    out = clean_text("This is not a good film").split()
    assert "not" in out and "good" in out
    assert "this" not in out and "is" not in out and "a" not in out


def test_contractions_expanded():
    assert clean_text("I didn't enjoy it") == "not enjoy"
    assert clean_text("It won't work") == "not work"  # "will" is a stop-word


def test_lemmatisation():
    assert clean_text("loved the movies") == "love movie"


def test_punctuation_digits_and_urls_removed():
    assert clean_text("10/10!!! see http://imdb.com now") == "see"


def test_non_string_input():
    assert clean_text(None) == ""
