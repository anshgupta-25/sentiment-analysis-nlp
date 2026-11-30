"""CineSense - Streamlit web app for movie review sentiment analysis.

Run with:  streamlit run app.py
"""
import html
import json
import random
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import BEST_MODEL_FILE, METRICS_JSON, MODEL_FILES, RAW_CSV, ROOT
from src.predict import SentimentPredictor
from src.preprocess import (_CONTRACTIONS, _HTML, _URL, STOP_WORDS, _tokenizer, clean_text,
                            lemmatize)

st.set_page_config(page_title="CineSense · Movie Review Sentiment", page_icon="🎬",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{(ROOT / 'assets' / 'style.css').read_text()}</style>",
            unsafe_allow_html=True)

# Palette (matches assets/style.css)
TEXT, TEXT2, MUTED, GRID = "#1f1e1d", "#4b4a46", "#85837b", "#ebe8df"
ACCENT, POS, NEG = "#c96442", "#3f7d58", "#b5483b"
POS_RGB, NEG_RGB = "63,125,88", "181,72,59"
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Inter, sans-serif", color=TEXT2, size=13),
                   margin=dict(l=10, r=10, t=36, b=10),
                   hoverlabel=dict(bgcolor="white", bordercolor=GRID, font_color=TEXT))
PLOT_CFG = {"displayModeBar": False}

EXAMPLES = {
    "Positive": "This film was an absolute masterpiece. The performances were outstanding, "
                "the story kept me hooked from start to finish and the soundtrack was beautiful. "
                "I would happily watch it again.",
    "Negative": "What a waste of time. The plot made no sense, the acting was wooden and "
                "the dialogue was painfully bad. I nearly walked out halfway through.",
    "Mixed": "The visuals were stunning and the lead actor did a great job, but the second half "
             "dragged on far too long and the ending was disappointing.",
    "Negations": "I didn't expect much, but it wasn't boring at all. Honestly not a bad way "
                 "to spend an evening.",
}
MODEL_INFO = {
    "Logistic Regression": "Learns one weight per word and turns the weighted sum into a probability.",
    "Naive Bayes": "Compares how often each word appears in positive versus negative reviews.",
    "Linear SVM": "Finds the boundary that best separates positive from negative reviews.",
}


# ------------------------------------------------------------------ cached resources
@st.cache_resource
def load_predictor(name: str) -> SentimentPredictor:
    return SentimentPredictor(name)


@st.cache_data
def load_metrics() -> dict | None:
    return json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else None


@st.cache_data
def load_samples(n: int = 300) -> pd.DataFrame | None:
    if not RAW_CSV.exists():
        return None
    df = pd.read_csv(RAW_CSV, nrows=5000)
    df = df[df["review"].str.len().between(200, 900)]
    return df.sample(min(n, len(df)), random_state=7).reset_index(drop=True)


def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


# ------------------------------------------------------------------ html builders
def result_card(p, model_name: str) -> str:
    pct = round(p.confidence * 100)
    if p.confidence < 0.65:
        note = "The review mixes praise and criticism, so the model is unsure."
    elif p.label == "positive":
        note = "The reviewer enjoyed the film."
    else:
        note = "The reviewer did not enjoy the film."
    return (
        f'<div class="result {p.label}">'
        f'<div class="row"><div><div class="kicker">Predicted sentiment</div>'
        f'<div class="label">{p.label.capitalize()}</div>'
        f'<div class="note">{note}</div></div>'
        f'<div class="conf"><div class="kicker">Confidence</div>'
        f'<div class="counter" style="--target:{pct}"></div></div></div>'
        f'<div class="meter"><div class="marker" style="--pos-x:{p.positive_prob * 100:.1f}%"></div></div>'
        f'<div class="meter-l"><span>Negative</span><span>Positive</span></div>'
        f'</div>')


def highlighted_review(text: str, contrib: dict[str, float]) -> str:
    """Shade each word of the ORIGINAL review by how much it pushed the prediction."""
    word_score: dict[str, float] = {}
    for feat, val in contrib.items():           # share bigram scores between their words
        words = feat.split()
        for w in words:
            word_score[w] = word_score.get(w, 0.0) + val / len(words)
    parts = re.findall(r"[A-Za-z’']+|[^A-Za-z’']+", text)
    scores = []
    for tok in parts:
        lem = clean_text(tok) if tok[0].isalpha() else ""
        scores.append(sum(word_score.get(w, 0.0) for w in lem.split()) if lem else 0.0)
    peak = max((abs(s) for s in scores), default=0) or 1
    out, k = [], 0
    for tok, s in zip(parts, scores):
        esc = html.escape(tok)
        if abs(s) / peak < 0.15:
            out.append(esc)
            continue
        a = 0.12 + 0.43 * abs(s) / peak
        rgb = POS_RGB if s > 0 else NEG_RGB
        out.append(f'<span class="w" title="impact {s:+.3f}" style="background:rgba({rgb},{a:.2f});'
                   f'animation-delay:{min(k * 0.03, 1.2):.2f}s">{esc}</span>')
        k += 1
    return '<div class="hl-box">' + "".join(out) + "</div>"


def pipeline_steps(text: str) -> str:
    low = text.lower().replace("’", "'")
    no_html = _URL.sub(" ", _HTML.sub(" ", low))
    expanded = no_html
    for pat, rep in _CONTRACTIONS:
        expanded = pat.sub(rep, expanded)
    tokens = _tokenizer.tokenize(expanded)
    kept = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    lemmas = [lemmatize(t) for t in kept]

    def chips(words, cls=""):
        words = list(words)
        more = f'<span class="chip">+{len(words) - 60} more</span>' if len(words) > 60 else ""
        return "".join(f'<span class="chip {cls}">{html.escape(w)}</span>' for w in words[:60]) + more

    stop_chips = "".join(
        f'<span class="chip {"" if (t not in STOP_WORDS and len(t) > 1) else "gone"}">'
        f'{html.escape(t)}</span>' for t in tokens[:60])
    changed = [f"{a} → {b}" for a, b in zip(kept, lemmas) if a != b]
    steps = [
        ("Raw review", "The text exactly as it was entered.", html.escape(text[:600])),
        ("Lowercase and clean", "Convert to lower case and strip HTML tags such as &lt;br /&gt; and URLs.",
         html.escape(no_html[:600])),
        ("Expand contractions", "“didn't” becomes “did not”, so the negation is not lost.",
         html.escape(expanded[:600])),
        ("Tokenise", f"Split into {len(tokens)} word tokens, keeping letters only.", chips(tokens)),
        ("Remove stop-words", f"Drop common filler words but keep negations such as “not”. "
                              f"{len(tokens) - len(kept)} removed.", stop_chips),
        ("Lemmatise", f"Reduce each word to its dictionary form. {len(changed)} changed.",
         chips(changed, "keep") if changed else "<i>No words changed.</i>"),
        ("TF-IDF and classify", "The remaining words and word pairs become a weighted vector "
                               "of 200,000 features, which the classifier scores.", chips(lemmas)),
    ]
    return '<div class="steps">' + "".join(
        f'<div class="step" style="animation-delay:{i * 0.08:.2f}s"><div class="num">{i + 1}</div>'
        f'<div class="t">{t}</div><div class="d">{d}</div><div class="c">{c}</div></div>'
        for i, (t, d, c) in enumerate(steps)) + "</div>"


# ------------------------------------------------------------------ plotly figures
def axis(**kw):
    return {**dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)), **kw}


def contrib_chart(contrib: dict[str, float], n: int = 12) -> go.Figure:
    items = list(contrib.items())[:n][::-1]
    fig = go.Figure(go.Bar(
        x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
        marker=dict(color=[POS if v > 0 else NEG for _, v in items], line=dict(width=0)),
        hovertemplate="<b>%{y}</b><br>impact %{x:+.3f}<extra></extra>"))
    fig.update_layout(**PLOT_LAYOUT, height=max(240, 26 * len(items) + 50), bargap=.35,
                      xaxis=axis(zeroline=True, zerolinecolor="#cfcabd"), yaxis=dict(tickfont=dict(color=TEXT)))
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    return fig


# ------------------------------------------------------------------ app start
metrics = load_metrics()
if metrics is None:
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()
best_model = BEST_MODEL_FILE.read_text().strip()

for key, default in [("review", ""), ("analysed", None), ("history", []), ("fresh", False),
                     ("true_label", None)]:
    st.session_state.setdefault(key, default)


def set_review(text, true_label=None):
    st.session_state.review = text
    st.session_state.true_label = true_label


def analyse():
    text = st.session_state.review.strip()
    if text:
        st.session_state.analysed = text
        st.session_state.fresh = True


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    html_block('<div class="brand">CineSense</div>'
               '<div class="brand-sub">Movie review sentiment analysis</div>')
    names = list(MODEL_FILES)
    model_name = st.selectbox("Classifier", names, index=names.index(best_model),
                              format_func=lambda n: f"{n}  (best)" if n == best_model else n)
    st.caption(MODEL_INFO[model_name])
    m = metrics["models"][model_name]
    html_block('<div class="side-h">Test-set performance</div>' + "".join(
        f'<div class="kv"><span>{lab}</span><span>{m[k]:.1%}</span></div>'
        for k, lab in [("accuracy", "Accuracy"), ("precision", "Precision"),
                       ("recall", "Recall"), ("f1", "F1-score")]))
    history_box = st.container()  # filled at the end, after this run's analysis

predictor = load_predictor(model_name)

# ------------------------------------------------------------------ header
best = metrics["models"][best_model]
html_block(
    '<div class="rise">'
    '<div class="eyebrow">NLP project · Text classification</div>'
    '<h1 class="title">Did the critic <em>love it</em><br>or hate it?</h1>'
    '<p class="lede">A sentiment classifier trained on 50,000 IMDB movie reviews. Paste a review '
    'and see the prediction, how confident the model is, and which words influenced it.</p></div>'
    '<div class="stats">'
    + "".join(f'<div style="animation-delay:{0.1 + i * 0.06:.2f}s"><div class="v">{v}</div><div class="l">{lab}</div></div>'
              for i, (v, lab) in enumerate([
                  (f"{metrics['dataset_size']:,}", "reviews in the dataset"),
                  (f"{best['accuracy']:.1%}", f"accuracy ({best_model})"),
                  ("3", "classifiers compared"),
                  (f"{metrics['num_features'] // 1000}K", "TF-IDF features")]))
    + "</div>")

tab_single, tab_hood, tab_batch, tab_perf = st.tabs(
    ["Analyse a review", "How it works", "Batch analysis", "Model performance"])

# ------------------------------------------------------------------ analyse tab
with tab_single:
    st.caption("Start from an example or write your own review.")
    cols = st.columns([1, 1, 1, 1, 1.35])
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        col.button(label, on_click=set_review, args=(text,), width="stretch")
    samples = load_samples()
    if samples is not None:
        row = samples.iloc[random.randrange(len(samples))]
        cols[-1].button("Random IMDB review ↻", on_click=set_review,
                        args=(row["review"].replace("<br />", " "), row["sentiment"]),
                        width="stretch", help="Load a real review from the dataset, with its true label")

    st.text_area("Your review", key="review", height=160, label_visibility="collapsed",
                 placeholder="Write or paste a movie review…")
    st.button("Analyse sentiment", type="primary", on_click=analyse, width="stretch",
              disabled=not st.session_state.review.strip())

    text = st.session_state.analysed
    if text:
        p = predictor.predict(text)
        if not p.clean_text:
            st.warning("After preprocessing there are no meaningful words left. Try a longer review.")
        else:
            if st.session_state.fresh:
                st.session_state.fresh = False
                entry = {"text": text, "label": p.label, "conf": p.confidence}
                hist = st.session_state.history
                if not hist or hist[0] != entry:     # skip repeat clicks on the same review
                    hist.insert(0, entry)
            st.write("")
            html_block(result_card(p, model_name))
            if st.session_state.true_label and text == st.session_state.review.strip():
                ok = st.session_state.true_label == p.label
                html_block(f'<div class="verdict">The true IMDB label is <b>{st.session_state.true_label}</b>, '
                           f'so the model got this one <b>{"right" if ok else "wrong"}</b>.</div>')
            st.write("")
            contrib = predictor.explain(text)
            html_block('<div class="card" style="animation-delay:.1s">'
                       '<div class="card-title">Which words mattered</div>'
                       '<div class="legend">'
                       f'<span><i style="background:rgba({POS_RGB},.45)"></i>pushed towards positive</span>'
                       f'<span><i style="background:rgba({NEG_RGB},.45)"></i>pushed towards negative</span>'
                       '<span>Darker shading means a stronger effect. Hover over a word for its score.</span></div>'
                       + highlighted_review(text, contrib) + "</div>")
            st.write("")
            st.markdown("#### Strongest signals")
            st.caption(f"The words and word pairs that contributed most to the {model_name} decision.")
            st.plotly_chart(contrib_chart(contrib), width="stretch", config=PLOT_CFG)

# ------------------------------------------------------------------ how it works
with tab_hood:
    text = st.session_state.analysed or EXAMPLES["Negations"]
    st.markdown("### The preprocessing pipeline")
    st.caption("Each step applied to "
               + ("your last review" if st.session_state.analysed else "an example review")
               + " before the model sees it.")
    st.write("")
    html_block(pipeline_steps(text))

# ------------------------------------------------------------------ batch
with tab_batch:
    st.markdown("### Analyse many reviews at once")
    st.caption("Upload a CSV file with a column of reviews. Every row is classified, and you can "
               "download the results.")
    file = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
    if file is not None:
        df = pd.read_csv(file)
        # pandas 3 stores text as a "str" dtype, older versions as "object"
        text_cols = [c for c in df.columns
                     if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])]
        # put the column with the longest text first, so "review" wins over short label columns
        text_cols.sort(key=lambda c: -df[c].astype(str).str.len().mean())
        if not text_cols:
            st.error("No text column found in this file.")
        else:
            default = text_cols.index("review") if "review" in text_cols else 0
            col = st.selectbox("Column containing the reviews", text_cols, index=default)
            with st.spinner(f"Classifying {len(df):,} reviews…"):
                preds = predictor.predict_many(df[col].fillna("").astype(str).tolist())
            df["predicted_sentiment"] = [p.label for p in preds]
            df["confidence"] = [round(p.confidence, 4) for p in preds]
            counts = df["predicted_sentiment"].value_counts()
            npos, nneg = counts.get("positive", 0), counts.get("negative", 0)
            stat_items = [(f"{len(df):,}", "reviews"), (f"{npos:,}", f"positive ({npos / len(df):.0%})"),
                          (f"{nneg:,}", f"negative ({nneg / len(df):.0%})"),
                          (f"{df['confidence'].mean():.0%}", "average confidence")]
            # If the file already has true labels (positive/negative), score the model against them.
            label_col = next((c for c in df.columns if c not in (col, "predicted_sentiment")
                              and df[c].astype(str).str.lower().str.strip()
                              .isin(["positive", "negative"]).mean() > 0.9), None)
            if label_col:
                truth = df[label_col].astype(str).str.lower().str.strip()
                df["correct"] = (truth == df["predicted_sentiment"]).map({True: "✓", False: "✗"})
                n_ok = int((df["correct"] == "✓").sum())
                stat_items[3] = (f"{n_ok / len(df):.0%}", f"accuracy vs. “{label_col}” ({n_ok}/{len(df)})")
            html_block('<div class="stats" style="margin-top:.6rem">' + "".join(
                f'<div><div class="v">{v}</div><div class="l">{lab}</div></div>'
                for v, lab in stat_items) + "</div>")
            fig = go.Figure(go.Histogram(x=df["confidence"], nbinsx=20,
                                         marker=dict(color=ACCENT, line=dict(width=0))))
            fig.update_layout(**PLOT_LAYOUT, height=260, bargap=.12,
                              title=dict(text="Confidence distribution", font=dict(size=14, color=TEXT)),
                              xaxis=axis(tickformat=".0%"), yaxis=axis(title="reviews"))
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            st.dataframe(df, width="stretch", height=330, hide_index=True,
                         column_config={col: st.column_config.TextColumn(col, width="large"),
                                        "confidence": st.column_config.ProgressColumn(
                             "confidence", min_value=0.5, max_value=1.0, format="percent")})
            st.download_button("Download results (CSV)", df.to_csv(index=False),
                               "sentiment_predictions.csv", "text/csv", type="primary")

# ------------------------------------------------------------------ performance
with tab_perf:
    res = metrics["models"]
    names = list(res)
    st.markdown("### How the three models compare")
    st.caption(f"Scores on the {metrics['test_size']:,} held-out test reviews, which the models "
               "never saw during training.")
    table = pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1", "train_time_sec"]].astype(float)
    table.columns = ["Accuracy", "Precision", "Recall", "F1-score", "Training time (s)"]
    st.dataframe(table.style.format("{:.2%}", subset=table.columns[:4])
                 .format("{:.2f}", subset=["Training time (s)"]), width="stretch")

    fig = go.Figure()
    for metric, color in zip(["accuracy", "precision", "recall", "f1"],
                             [ACCENT, "#e3a688", "#7d8b9c", "#c5c0b1"]):
        fig.add_bar(name="F1-score" if metric == "f1" else metric.capitalize(), x=names,
                    y=[res[n][metric] for n in names], marker_color=color,
                    hovertemplate="%{x}<br>%{y:.2%}<extra></extra>")
    fig.update_layout(**PLOT_LAYOUT, barmode="group", height=360, bargap=.3, bargroupgap=.08,
                      yaxis=axis(range=[0.86, 0.93], tickformat=".0%"), xaxis=dict(tickfont=dict(color=TEXT)),
                      legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT2)))
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    st.markdown("#### Confusion matrices")
    st.caption("The diagonal shows correct predictions. The other two cells are mistakes.")
    for col, n in zip(st.columns(3, gap="medium"), names):
        cm = res[n]["confusion_matrix"]
        fig = go.Figure(go.Heatmap(
            z=cm, x=["negative", "positive"], y=["negative", "positive"],
            text=[[f"{v:,}" for v in r] for r in cm], texttemplate="%{text}",
            textfont=dict(size=16, color=TEXT), showscale=False, xgap=4, ygap=4,
            colorscale=[[0, "#f6f3ec"], [1, "#e9a58a"]],
            hovertemplate="actual %{y}, predicted %{x}<br>%{z:,} reviews<extra></extra>"))
        fig.update_layout(**PLOT_LAYOUT, height=270,
                          title=dict(text=f"{n} · {res[n]['accuracy']:.1%}", font=dict(size=14, color=TEXT),
                                     x=0.5, xanchor="center"),
                          xaxis=dict(title=dict(text="predicted", font=dict(color=MUTED)), showgrid=False),
                          yaxis=dict(title=dict(text="actual", font=dict(color=MUTED)),
                                     autorange="reversed", showgrid=False))
        col.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    st.markdown("#### What the model learned")
    st.caption("The 15 most negative and most positive words and word pairs, by Logistic Regression weight. "
               "Phrases like “not recommend” appear because negations are kept during preprocessing.")
    lr = load_predictor("Logistic Regression")
    w = pd.Series(lr._weights(), index=lr._names)
    top = pd.concat([w.nsmallest(15), w.nlargest(15)]).sort_values()
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                           marker_color=[POS if v > 0 else NEG for v in top.values],
                           hovertemplate="<b>%{y}</b><br>weight %{x:+.2f}<extra></extra>"))
    fig.update_layout(**PLOT_LAYOUT, height=680, bargap=.3,
                      xaxis=axis(title="weight"), yaxis=dict(tickfont=dict(color=TEXT)))
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

if st.session_state.history:
    with history_box:
        html_block('<div class="side-h">Recent analyses</div>' + "".join(
            f'<div class="hist"><span class="t">{html.escape(h["text"][:60])}</span>'
            f'<span class="tag {h["label"]}">{h["label"].capitalize()} · {h["conf"]:.0%}</span></div>'
            for h in st.session_state.history[:6]))

html_block('<div class="footer">Python · NLTK · scikit-learn · Streamlit · Plotly'
           '<br>Ansh Gupta · NLP project</div>')
