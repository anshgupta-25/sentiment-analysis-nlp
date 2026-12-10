"""Shared UI building blocks for the Streamlit app: theme, cached loaders, HTML snippets, charts."""
import html
import json
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import auth
from src.config import METRICS_JSON, RAW_CSV
from src.predict import SentimentPredictor
from src.preprocess import _CONTRACTIONS, _HTML, _URL, STOP_WORDS, _tokenizer, clean_text, lemmatize

# Palette (matches assets/style.css)
TEXT, TEXT2, MUTED, GRID = "#1d1c1a", "#57544e", "#8d8a82", "#efebe4"
ACCENT, POS, NEG = "#e0673f", "#2e8b5c", "#cc4b3b"
POS_RGB, NEG_RGB = "46,139,92", "204,75,59"
PLOT_LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                   font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT2, size=13),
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


# ------------------------------------------------------------------ session helpers
def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


def current_user() -> dict:
    return st.session_state["user"]


def current_model() -> str:
    return st.session_state["model_name"]


def user_history_df(limit: int | None = None) -> pd.DataFrame:
    rows = auth.get_history(current_user()["id"], limit)
    df = pd.DataFrame(rows, columns=["id", "user_id", "created_at", "review", "label",
                                     "confidence", "model", "source"])
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


# Small line icons (Lucide-style, MIT) used on KPI cards
_ICON_PATHS = {
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "smile": '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/>',
    "frown": '<circle cx="12" cy="12" r="10"/><path d="M16 16s-1.5-2-4-2-4 2-4 2"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
    "award": '<circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "trend": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
}


def icon(name: str) -> str:
    return ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round">{_ICON_PATHS.get(name, "")}</svg>')


def page_header(eyebrow: str, title: str, lede: str = ""):
    html_block(f'<div class="page-hero"><div class="eyebrow">{eyebrow}</div>'
               f'<h1 class="title page">{title}</h1>'
               + (f'<p class="lede">{lede}</p>' if lede else "") + "</div>")


def kpi_cards(items: list[tuple]):
    """items: (value, label, hint[, icon_name[, tone]]) tuples rendered as a row of cards.
    tone is one of: accent (default), blue, pos, neg, amber, violet."""
    out = []
    for i, it in enumerate(items):
        v, lab, hint = it[:3]
        ic = it[3] if len(it) > 3 else "activity"
        tone = it[4] if len(it) > 4 else ""
        out.append(f'<div class="kpi {tone}" style="animation-delay:{i * 0.06:.2f}s">'
                   f'<div class="top"><div class="l">{lab}</div><div class="ic">{icon(ic)}</div></div>'
                   f'<div class="v">{v}</div><div class="h">{hint}</div></div>')
    html_block('<div class="kpis">' + "".join(out) + "</div>")


def stats_row(items: list[tuple[str, str]]):
    html_block('<div class="stats">' + "".join(
        f'<div style="animation-delay:{0.1 + i * 0.06:.2f}s"><div class="v">{v}</div><div class="l">{lab}</div></div>'
        for i, (v, lab) in enumerate(items)) + "</div>")


def empty_state(title: str, body: str):
    html_block(f'<div class="empty"><div class="t">{title}</div><div class="b">{body}</div></div>')


def history_list(rows: list[dict]) -> str:
    return "".join(
        f'<div class="hist"><span class="t">{html.escape(r["review"][:90])}</span>'
        f'<span class="tag {r["label"]}">{r["label"].capitalize()} · {r["confidence"]:.0%}</span></div>'
        for r in rows)


# ------------------------------------------------------------------ html builders
def result_card(p) -> str:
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


def donut(npos: int, nneg: int, height: int = 260) -> go.Figure:
    fig = go.Figure(go.Pie(labels=["Positive", "Negative"], values=[npos, nneg], hole=.68, sort=False,
                           marker=dict(colors=[POS, NEG], line=dict(color="#ffffff", width=4)),
                           textinfo="none", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>"))
    total = npos + nneg
    fig.update_layout(**PLOT_LAYOUT, height=height, showlegend=True,
                      legend=dict(orientation="h", x=.5, xanchor="center", y=-.05),
                      annotations=[dict(text=f"<b>{npos / total:.0%}</b><br><span style='font-size:12px'>positive</span>",
                                        showarrow=False, font=dict(size=22, color=TEXT))])
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    return fig
