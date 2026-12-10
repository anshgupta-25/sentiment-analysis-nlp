"""Home page: a personal overview of the signed-in user's activity and the project at a glance."""
import html
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui import (ACCENT, PLOT_CFG, PLOT_LAYOUT, axis, current_user, donut, empty_state, history_list,
                    html_block, kpi_cards, load_metrics, user_history_df)


def _greeting() -> str:
    h = datetime.now().hour
    return "Good morning" if h < 12 else "Good afternoon" if h < 17 else "Good evening"


def render():
    user, metrics = current_user(), load_metrics()
    pages = st.session_state["pages"]
    first = html.escape(user["full_name"].split()[0])
    html_block(f'<div class="page-hero"><div class="eyebrow">{datetime.now():%A, %d %B %Y}</div>'
               f'<h1 class="title page">{_greeting()}, <em>{first}</em>.</h1>'
               '<p class="lede">Here is an overview of your sentiment analyses and the models behind them.</p></div>')

    df = user_history_df()
    n = len(df)
    npos = int((df["label"] == "positive").sum())
    best_name = metrics["best_model"]
    best = metrics["models"][best_name]
    today = int((df["created_at"].dt.date == datetime.now().date()).sum()) if n else 0
    kpi_cards([
        (f"{n:,}", "Your analyses", f"{today} today", "activity"),
        (f"{npos / n:.0%}" if n else "–", "Positive share", f"{npos} positive · {n - npos} negative" if n else "no data yet", "smile", "pos"),
        (f"{df['confidence'].mean():.0%}" if n else "–", "Avg. confidence", "across all your reviews", "gauge", "blue"),
        (f"{best['accuracy']:.1%}", "Best model accuracy", best_name, "award", "amber"),
    ])

    st.write("")
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        with st.container(border=True, key="card_dashboard_1"):
            st.markdown("#### Sentiment split")
            if n:
                st.plotly_chart(donut(npos, n - npos), width="stretch", config=PLOT_CFG)
            else:
                empty_state("Nothing here yet", "Analyse your first review to see the split.")
                st.page_link(pages["analyze"], label="Analyse a review", icon=":material/arrow_forward:")
    with c2:
        with st.container(border=True, key="card_dashboard_2"):
            st.markdown("#### Recent activity")
            if n:
                html_block(history_list(df.head(6).to_dict("records")))
                st.page_link(pages["history"], label="See full history", icon=":material/arrow_forward:")
            else:
                empty_state("No reviews analysed", "Your recent analyses will appear here.")

    if n:
        daily = df.set_index("created_at").resample("D")["label"].count()
        daily = daily.reindex(
            pd.date_range(end=datetime.now().date(), periods=14, freq="D"), fill_value=0)
        fig = go.Figure(go.Bar(x=daily.index, y=daily.values, marker=dict(color=ACCENT, line=dict(width=0)),
                               hovertemplate="%{x|%d %b}: %{y} analyses<extra></extra>"))
        fig.update_layout(**PLOT_LAYOUT, height=230, bargap=.35,
                          xaxis=axis(tickformat="%d %b"), yaxis=axis(title="analyses", rangemode="tozero", tickformat="d",
                                       dtick=1 if daily.max() <= 6 else None))
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
        with st.container(border=True, key="card_dashboard_3"):
            st.markdown("#### Last 14 days")
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    st.write("")
    st.markdown("#### Quick actions")
    actions = [("analyze", ":material/edit_note:", "Analyse a review", "Paste any review and get an instant, explained prediction."),
               ("batch", ":material/table_view:", "Batch analysis", "Upload a CSV and classify hundreds of reviews at once."),
               ("pipeline", ":material/account_tree:", "How it works", "Watch each preprocessing step transform the text."),
               ("performance", ":material/insights:", "Model performance", "Compare accuracy, F1 and confusion matrices.")]
    for col, (key, icon, title, desc) in zip(st.columns(4, gap="small"), actions):
        with col.container(border=True, key=f"card_quick_{key}", height="stretch"):
            st.page_link(pages[key], label=title, icon=icon)
            st.caption(desc)

    st.write("")
    with st.container(border=True, key="card_dashboard_4"):
        st.markdown("#### About the project")
        html_block(
            '<div class="about">'
            f'<div><b>{metrics["dataset_size"]:,}</b><span>IMDB reviews, balanced positive / negative</span></div>'
            f'<div><b>{metrics["train_size"]:,} / {metrics["test_size"]:,}</b><span>train / test split (80 / 20)</span></div>'
            f'<div><b>{metrics["num_features"] // 1000}K</b><span>TF-IDF features (unigrams + bigrams)</span></div>'
            '<div><b>3</b><span>Logistic Regression, Naive Bayes, Linear SVM</span></div>'
            '</div>')
