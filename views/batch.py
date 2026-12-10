"""Classify every review in an uploaded CSV file."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import auth
from src.config import ROOT
from src.ui import (ACCENT, PLOT_CFG, PLOT_LAYOUT, axis, current_model, current_user, donut, load_predictor,
                    page_header, stats_row)

SAMPLE_CSV = ROOT / "sample_data" / "movie_reviews_sample.csv"


def render():
    model_name = current_model()
    predictor = load_predictor(model_name)
    page_header("Batch analysis", "Analyse many reviews <em>at once</em>",
                "Upload a CSV file with a column of reviews. Every row is classified, and you can "
                "download the results.")
    st.write("")

    with st.container(border=True, key="card_batch_1"):
        file = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
        if SAMPLE_CSV.exists():
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.caption("No file to hand? Try the sample file of labelled IMDB reviews.")
            use_sample = c2.toggle("Use sample file", value=False)
        else:
            use_sample = False

    source = file if file is not None else (SAMPLE_CSV if use_sample else None)
    if source is None:
        return
    df = pd.read_csv(source)
    # pandas 3 stores text as a "str" dtype, older versions as "object"
    text_cols = [c for c in df.columns
                 if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])]
    # put the column with the longest text first, so "review" wins over short label columns
    text_cols.sort(key=lambda c: -df[c].astype(str).str.len().mean())
    if not text_cols:
        st.error("No text column found in this file.")
        return
    default = text_cols.index("review") if "review" in text_cols else 0
    col = st.selectbox("Column containing the reviews", text_cols, index=default)
    with st.spinner(f"Classifying {len(df):,} reviews…"):
        preds = predictor.predict_many(df[col].fillna("").astype(str).tolist())
    df["predicted_sentiment"] = [p.label for p in preds]
    df["confidence"] = [round(p.confidence, 4) for p in preds]
    counts = df["predicted_sentiment"].value_counts()
    npos, nneg = int(counts.get("positive", 0)), int(counts.get("negative", 0))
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
    stats_row(stat_items)

    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1, st.container(border=True, key="card_batch_2"):
        st.markdown("#### Sentiment split")
        st.plotly_chart(donut(npos, nneg, 250), width="stretch", config=PLOT_CFG)
    with c2, st.container(border=True, key="card_batch_3"):
        st.markdown("#### Confidence distribution")
        fig = go.Figure(go.Histogram(x=df["confidence"], nbinsx=20, marker=dict(color=ACCENT, line=dict(width=0))))
        fig.update_layout(**PLOT_LAYOUT, height=250, bargap=.12,
                          xaxis=axis(tickformat=".0%"), yaxis=axis(title="reviews"))
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    st.dataframe(df, width="stretch", height=330, hide_index=True,
                 column_config={col: st.column_config.TextColumn(col, width="large"),
                                "confidence": st.column_config.ProgressColumn(
                                    "confidence", min_value=0.5, max_value=1.0, format="percent")})
    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button("Download results (CSV)", df.to_csv(index=False), "sentiment_predictions.csv",
                       "text/csv", type="primary", width="stretch", icon=":material/download:")
    if b2.button("Save to my history", width="stretch", icon=":material/bookmark_add:"):
        uid = current_user()["id"]
        for text, p in zip(df[col].fillna("").astype(str), preds):
            if text.strip():
                auth.add_prediction(uid, text, p.label, p.confidence, model_name, source="batch")
        st.toast(f"Saved {len(df):,} predictions to your history", icon=":material/check_circle:")
