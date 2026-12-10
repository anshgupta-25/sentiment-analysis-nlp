"""The signed-in user's saved predictions: search, filter, export, clear."""
import streamlit as st

from src import auth
from src.ui import current_user, empty_state, kpi_cards, page_header, user_history_df


@st.dialog("Clear your history?")
def _confirm_clear():
    st.write("This permanently deletes every saved analysis on your account.")
    c1, c2 = st.columns(2)
    if c1.button("Cancel", width="stretch"):
        st.rerun()
    if c2.button("Delete all", type="primary", width="stretch"):
        n = auth.clear_history(current_user()["id"])
        st.session_state["flash"] = f"Deleted {n:,} saved analyses."
        st.rerun()


def render():
    page_header("History", "Your saved <em>analyses</em>",
                "Every review you analyse is saved to your account. Search, filter and export them here.")
    if msg := st.session_state.pop("flash", None):
        st.success(msg)
    st.write("")
    df = user_history_df()
    if df.empty:
        empty_state("No saved analyses yet", "Analyse a review and it will appear here.")
        st.page_link(st.session_state["pages"]["analyze"], label="Analyse a review", icon=":material/arrow_forward:")
        return

    npos = int((df["label"] == "positive").sum())
    kpi_cards([(f"{len(df):,}", "Total", f"{(df['source'] == 'batch').sum():,} from batch files", "layers"),
               (f"{npos:,}", "Positive", f"{npos / len(df):.0%} of all", "smile", "pos"),
               (f"{len(df) - npos:,}", "Negative", f"{1 - npos / len(df):.0%} of all", "frown", "neg"),
               (f"{df['confidence'].mean():.0%}", "Avg. confidence", "how sure the model was", "gauge", "blue")])
    st.write("")

    with st.container(border=True, key="card_history_1"):
        c1, c2, c3 = st.columns([2, 1, 1.2])
        q = c1.text_input("Search", placeholder="Search review text…", label_visibility="collapsed",
                          icon=":material/search:")
        label = c2.segmented_control("Sentiment", ["All", "Positive", "Negative"], default="All",
                                     label_visibility="collapsed")
        models = c3.multiselect("Model", sorted(df["model"].unique()), placeholder="All models",
                                label_visibility="collapsed")
        view = df
        if q:
            view = view[view["review"].str.contains(q, case=False, regex=False)]
        if label and label != "All":
            view = view[view["label"] == label.lower()]
        if models:
            view = view[view["model"].isin(models)]

        out = view[["created_at", "review", "label", "confidence", "model", "source"]].rename(columns={
            "created_at": "When", "review": "Review", "label": "Sentiment", "confidence": "Confidence",
            "model": "Model", "source": "Source"})
        st.caption(f"Showing {len(out):,} of {len(df):,}")
        st.dataframe(out, width="stretch", height=min(420, 40 + 35 * max(len(out), 1)), hide_index=True, column_config={
            "When": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm"),
            "Review": st.column_config.TextColumn(width="large"),
            "Confidence": st.column_config.ProgressColumn(min_value=0.5, max_value=1.0, format="percent")})

    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button("Export CSV", out.to_csv(index=False), "my_sentiment_history.csv", "text/csv",
                       width="stretch", icon=":material/download:")
    if b2.button("Clear history", width="stretch", icon=":material/delete:"):
        _confirm_clear()
