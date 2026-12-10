"""Compare the three trained classifiers on the held-out test set."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui import (ACCENT, MUTED, NEG, PLOT_CFG, PLOT_LAYOUT, POS, TEXT, TEXT2, axis, kpi_cards,
                    load_metrics, load_predictor, page_header)


def render():
    metrics = load_metrics()
    res = metrics["models"]
    names = list(res)
    best_name = metrics["best_model"]
    page_header("Model performance", "How the three models <em>compare</em>",
                f"Scores on the {metrics['test_size']:,} held-out test reviews, which the models never saw "
                "during training.")
    st.write("")
    b = res[best_name]
    kpi_cards([(f"{b['accuracy']:.2%}", "Accuracy", best_name, "check", "pos"), (f"{b['precision']:.2%}", "Precision", best_name, "target", "blue"),
               (f"{b['recall']:.2%}", "Recall", best_name, "search", "violet"), (f"{b['f1']:.2%}", "F1-score", best_name, "award", "amber")])
    st.write("")

    with st.container(border=True, key="card_performance_1"):
        st.markdown("#### Scores by model")
        table = pd.DataFrame(res).T[["accuracy", "precision", "recall", "f1", "train_time_sec"]].astype(float)
        table.columns = ["Accuracy", "Precision", "Recall", "F1-score", "Training time (s)"]
        st.dataframe(table.style.format("{:.2%}", subset=table.columns[:4])
                     .format("{:.2f}", subset=["Training time (s)"])
                     .highlight_max(subset=table.columns[:4], color="#fdefe8"), width="stretch")
        fig = go.Figure()
        for metric, color in zip(["accuracy", "precision", "recall", "f1"],
                                 [ACCENT, "#f5b48f", "#4a6fd6", "#a9bdf0"]):
            fig.add_bar(name="F1-score" if metric == "f1" else metric.capitalize(), x=names,
                        y=[res[n][metric] for n in names], marker_color=color,
                        hovertemplate="%{x}<br>%{y:.2%}<extra></extra>")
        fig.update_layout(**PLOT_LAYOUT, barmode="group", height=340, bargap=.3, bargroupgap=.08,
                          yaxis=axis(range=[0.86, 0.93], tickformat=".0%"), xaxis=dict(tickfont=dict(color=TEXT)),
                          legend=dict(orientation="h", y=1.12, x=0, font=dict(color=TEXT2)))
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    st.write("")
    with st.container(border=True, key="card_performance_2"):
        st.markdown("#### Confusion matrices")
        st.caption("The diagonal shows correct predictions. The other two cells are mistakes.")
        for col, n in zip(st.columns(3, gap="medium"), names):
            cm = res[n]["confusion_matrix"]
            fig = go.Figure(go.Heatmap(
                z=cm, x=["negative", "positive"], y=["negative", "positive"],
                text=[[f"{v:,}" for v in r] for r in cm], texttemplate="%{text}",
                textfont=dict(size=16, color=TEXT), showscale=False, xgap=4, ygap=4,
                colorscale=[[0, "#fbf8f4"], [1, "#f4a582"]],
                hovertemplate="actual %{y}, predicted %{x}<br>%{z:,} reviews<extra></extra>"))
            fig.update_layout(**PLOT_LAYOUT, height=270,
                              title=dict(text=f"{n} · {res[n]['accuracy']:.1%}", font=dict(size=14, color=TEXT),
                                         x=0.5, xanchor="center"),
                              xaxis=dict(title=dict(text="predicted", font=dict(color=MUTED)), showgrid=False),
                              yaxis=dict(title=dict(text="actual", font=dict(color=MUTED)),
                                         autorange="reversed", showgrid=False))
            col.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    st.write("")
    with st.container(border=True, key="card_performance_3"):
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
