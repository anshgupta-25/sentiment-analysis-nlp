"""How it works: the end-to-end pipeline and a live walk-through of the preprocessing steps."""
import streamlit as st

from src.config import REPORTS_DIR
from src.ui import EXAMPLES, html_block, page_header, pipeline_steps

STAGES = [
    ("Data", "50K IMDB reviews, duplicates removed"),
    ("Preprocess", "clean, tokenise, lemmatise (NLTK)"),
    ("Split", "80 / 20 stratified"),
    ("TF-IDF", "unigrams + bigrams, 200K features"),
    ("Train", "LR · Naive Bayes · Linear SVM"),
    ("Evaluate", "accuracy, precision, recall, F1"),
    ("Deploy", "this Streamlit app"),
]


def render():
    page_header("How it works", "From raw text to a <em>prediction</em>",
                "The whole machine-learning pipeline, then each preprocessing step applied live to a review.")
    st.write("")
    html_block('<div class="flow">' + "".join(
        f'<div class="stage" style="--i:{i}"><div class="n">{i + 1}</div>'
        f'<div class="t">{t}</div><div class="d">{d}</div></div>'
        for i, (t, d) in enumerate(STAGES)) + "</div>")

    img = REPORTS_DIR / "pipeline.png"
    if img.exists():
        with st.expander("View the full pipeline diagram", icon=":material/schema:"):
            st.image(str(img), width="stretch")

    st.write("")
    with st.container(border=True, key="card_pipeline_1"):
        st.markdown("#### The preprocessing pipeline, step by step")
        options = ["Your last review"] + list(EXAMPLES) if st.session_state.analysed else list(EXAMPLES)
        choice = st.segmented_control("Review", options, default=options[0], label_visibility="collapsed")
        text = st.session_state.analysed if choice == "Your last review" else EXAMPLES.get(choice, EXAMPLES["Negations"])
        st.write("")
        html_block(pipeline_steps(text))
