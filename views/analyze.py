"""Analyse a single review: prediction, confidence, and word-level explanation."""
import random

import streamlit as st

from src import auth
from src.ui import (EXAMPLES, NEG_RGB, PLOT_CFG, POS_RGB, contrib_chart, current_model, current_user,
                    highlighted_review, html_block, load_predictor, load_samples, page_header, result_card)


def _set_review(text, true_label=None):
    st.session_state.review = text
    st.session_state.true_label = true_label


def _analyse():
    text = st.session_state.review.strip()
    if text:
        st.session_state.analysed = text
        st.session_state.fresh = True


def render():
    model_name = current_model()
    predictor = load_predictor(model_name)
    page_header("Analyse", "Did the critic <em>love it</em> or hate it?",
                f"Paste a movie review and the <b>{model_name}</b> model will predict its sentiment, "
                "show how confident it is, and highlight the words that decided it.")
    st.write("")

    with st.container(border=True, key="card_analyze_1"):
        st.caption("Start from an example or write your own review.")
        cols = st.columns([1, 1, 1, 1, 1.35])
        for col, (label, text) in zip(cols, EXAMPLES.items()):
            col.button(label, on_click=_set_review, args=(text,), width="stretch")
        samples = load_samples()
        if samples is not None:
            row = samples.iloc[random.randrange(len(samples))]
            cols[-1].button("Random IMDB review ↻", on_click=_set_review,
                            args=(row["review"].replace("<br />", " "), row["sentiment"]),
                            width="stretch", help="Load a real review from the dataset, with its true label")
        st.text_area("Your review", key="review", height=170, label_visibility="collapsed",
                     placeholder="Write or paste a movie review…")
        st.button("Analyse sentiment", type="primary", on_click=_analyse, width="stretch",
                  disabled=not st.session_state.review.strip(), icon=":material/auto_awesome:")

    text = st.session_state.analysed
    if not text:
        return
    p = predictor.predict(text)
    if not p.clean_text:
        st.warning("After preprocessing there are no meaningful words left. Try a longer review.")
        return
    if st.session_state.fresh:
        st.session_state.fresh = False
        auth.add_prediction(current_user()["id"], text, p.label, p.confidence, model_name)
        st.toast("Saved to your history", icon=":material/check_circle:")

    st.write("")
    html_block(result_card(p))
    if st.session_state.true_label and text == st.session_state.review.strip():
        ok = st.session_state.true_label == p.label
        html_block(f'<div class="verdict">The true IMDB label is <b>{st.session_state.true_label}</b>, '
                   f'so the model got this one <b>{"right" if ok else "wrong"}</b>.</div>')
    st.write("")
    contrib = predictor.explain(text)
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        html_block('<div class="card" style="animation-delay:.1s">'
                   '<div class="card-title">Which words mattered</div>'
                   '<div class="legend">'
                   f'<span><i style="background:rgba({POS_RGB},.45)"></i>towards positive</span>'
                   f'<span><i style="background:rgba({NEG_RGB},.45)"></i>towards negative</span>'
                   '<span>Hover a word for its score.</span></div>'
                   + highlighted_review(text, contrib) + "</div>")
    with c2:
        with st.container(border=True, key="card_analyze_2"):
            st.markdown("#### Strongest signals")
            st.caption(f"Words and word pairs that contributed most to the {model_name} decision.")
            st.plotly_chart(contrib_chart(contrib), width="stretch", config=PLOT_CFG)
