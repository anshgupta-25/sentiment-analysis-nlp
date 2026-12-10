# 🎬 Sentiment Analysis of Movie Reviews using NLP

Classifies IMDB movie reviews as **positive** or **negative** using classical NLP
(text preprocessing + TF-IDF) and machine learning (Logistic Regression, Naive Bayes, Linear SVM),
with a **Streamlit** web app for live predictions.

**Author:** Ansh Gupta · **Domain:** Natural Language Processing (Text Classification)

---

## 📊 Results

Evaluated on a held-out **20% test set (9,917 reviews)**:

| Model | Accuracy | Precision | Recall | F1-score | Train time |
|---|---|---|---|---|---|
| Logistic Regression | 91.13% | 90.43% | 92.06% | 91.24% | 1.0 s |
| Naive Bayes | 88.78% | 88.23% | 89.59% | 88.90% | < 0.1 s |
| **Linear SVM** ⭐ | **91.19%** | **90.71%** | 91.84% | **91.27%** | 0.7 s |

All three models meet or exceed the 88–90% target from the project plan. **Linear SVM** is
the best model by F1-score, with Logistic Regression a very close second.

![Model comparison](reports/model_comparison.png)
![Confusion matrices](reports/confusion_matrices.png)

### What the model learned

The words and two-word phrases with the most influence on the Logistic Regression model.
Phrases such as *"not recommend"*, *"not worth"* and *"not disappoint"* appear because
negation words are **kept** during stop-word removal and bigrams are used:

![Top words](reports/top_words.png)

---

## 🏗️ Architecture

```
Raw Review → Preprocessing → TF-IDF → Classifier → Sentiment Label → Streamlit UI
```

| Stage | Description | Tools | Code |
|---|---|---|---|
| 1. Data Input | Load 50,000 IMDB reviews (25k pos / 25k neg) | pandas | [`src/download_data.py`](src/download_data.py) |
| 2. Preprocessing | Lowercase, strip HTML/URLs, expand contractions, tokenise, remove stop-words (keep negations), lemmatise | NLTK, regex | [`src/preprocess.py`](src/preprocess.py) |
| 3. Feature Extraction | TF-IDF, unigrams + bigrams, 200k features, sublinear TF | scikit-learn | [`src/train.py`](src/train.py) |
| 4. Model Training | Logistic Regression / Multinomial Naive Bayes / Linear SVM | scikit-learn | [`src/train.py`](src/train.py) |
| 5. Evaluation | Accuracy, precision, recall, F1, confusion matrix | scikit-learn, matplotlib | [`src/train.py`](src/train.py) |
| 6. Deployment | Web app for live and batch predictions | Streamlit, joblib | [`app.py`](app.py) |

### Preprocessing example

```
Raw:   I didn't like this movie at ALL!<br /><br />The acting was terrible and the plot made no sense.
Clean: not like movie act terrible plot make no sense
```

Design decisions:
- **Negations are kept.** NLTK's stop-word list includes *not*, *no*, *nor*, but removing them
  would turn "not good" into "good".
- **Contractions are expanded** ("didn't" → "did not") so the negation isn't lost with the apostrophe.
- **Lemmatisation as verb, then noun**: "loved" → "love", "movies" → "movie".
- **TF-IDF is fitted on the training set only** so no information leaks from the test set.
- **Duplicate reviews are removed** (418 in the dataset) before splitting, so the same review
  can't appear in both train and test.
- The Linear SVM is wrapped in `CalibratedClassifierCV` so it can output probabilities
  (confidence %) in the app.

---

## 🚀 How to run

The trained models are included in `models/`, so the app runs straight after cloning:

```bash
git clone https://github.com/anshgupta-25/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Open http://localhost:8501, then sign in with the demo account **`demo` / `demo123`** or create your own
account on the login page.

To retrain the models from scratch:

```bash
python -m src.download_data        # downloads the IMDB dataset (84 MB) to data/
python -m src.train                # preprocess, train and evaluate (~30 seconds)
```

A sample file, [`sample_data/movie_reviews_sample.csv`](sample_data/movie_reviews_sample.csv),
contains 50 test-set reviews with their true labels. Upload it on the **Batch analysis** page, or switch on *Use sample file*.

You can also predict from the command line:

```bash
python -m src.predict "An absolute masterpiece, the acting was brilliant."
python -m src.predict --model "Naive Bayes" "Boring and predictable."
```

Run the tests:

```bash
python -m pytest
```

### Web app features (CineSense)
- **Login and sign-up:** each user has their own account. Accounts are stored in a local SQLite database, with passwords salted and hashed (PBKDF2-SHA256)
- **Dashboard:** a personal overview with stat cards, positive/negative split, recent activity and analyses over the last 14 days
- **Analyse a review:** prediction with an animated confidence counter and a positive/negative meter. Every result is saved to your history
- **Which words mattered:** every word in the review is shaded by how much it pushed the decision, plus a chart of the strongest signals
- **Batch analysis:** upload a CSV (or use the sample file), see a summary and confidence distribution, download the predictions or save them to your history
- **History:** search, filter by sentiment or model, export to CSV, or clear
- **How it works:** the full pipeline, and each preprocessing step applied live to a review (tokens, removed stop-words, lemmas)
- **Model performance:** comparison table and chart, confusion matrices and the most influential words
- **Account:** edit your name and change your password
- **Design:** light theme with gradient banners, animated cards, a travelling highlight through the pipeline steps, and motion that switches off for users who prefer reduced motion

---

## 📁 Project structure

```
sentiment-analysis-nlp/
├── app.py                  # Streamlit entry point: login gate, sidebar, page navigation
├── views/                  # one module per page (login, dashboard, analyze, batch, history, ...)
├── assets/style.css        # light UI theme and animations
├── assets/logo.svg
├── .streamlit/config.toml  # light theme settings
├── requirements.txt
├── src/
│   ├── config.py           # paths and settings
│   ├── download_data.py    # fetch IMDB dataset → CSV
│   ├── preprocess.py       # text cleaning pipeline
│   ├── train.py            # TF-IDF + training + evaluation + plots
│   ├── predict.py          # load model and predict (CLI + used by the app)
│   ├── auth.py             # user accounts + saved history (SQLite, hashed passwords)
│   └── ui.py               # shared theme, charts and HTML helpers for the app
├── tests/                  # pytest unit tests
├── sample_data/            # 50 test reviews for the batch demo
├── data/                   # dataset + app.db user database (both git-ignored)
├── models/                 # trained TF-IDF vectorizer and classifiers (.joblib)
└── reports/                # metrics.json, comparison CSV, plots, classification reports
```

---

## ⚠️ Limitations

Bag-of-words models like TF-IDF ignore word order, so they struggle with:
- **Double negation and sarcasm:** *"It wasn't bad at all, I didn't regret watching it"* is
  predicted **negative**, because the words "bad" and "regret" dominate.
- **Mixed reviews:** the model has to choose one of two labels, so a review that praises the visuals
  but criticises the plot gets a low confidence score.

These are the main motivation for the future work below.

## 🔮 Future scope
- Add a **neutral** class (3-way classification)
- Try deep learning models such as **LSTM** or fine-tuned **BERT**, which model word order and context
- Support **multilingual** reviews

---

## 📚 Dataset

Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. (2011).
*Learning Word Vectors for Sentiment Analysis.* ACL 2011.
[ai.stanford.edu/~amaas/data/sentiment](https://ai.stanford.edu/~amaas/data/sentiment/)
