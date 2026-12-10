"""CineSense - Streamlit web app for movie review sentiment analysis.

Run with:  streamlit run app.py
Demo login: demo / demo123

Structure
  app.py          entry point: sign-in gate, sidebar, page navigation
  views/*.py      one module per page (login, dashboard, analyze, batch, ...)
  src/ui.py       shared theme, charts and HTML helpers
  src/auth.py     user accounts + saved history (SQLite, hashed passwords)
"""
import html

import streamlit as st

from src import auth
from src.config import BEST_MODEL_FILE, MODEL_FILES, ROOT
from src.ui import MODEL_INFO, html_block, load_metrics
from views import account, analyze, batch, dashboard, history, login, performance, pipeline

st.set_page_config(page_title="CineSense · Movie Review Sentiment", page_icon="🎬", layout="wide",
                   initial_sidebar_state="expanded")
html_block(f"<style>{(ROOT / 'assets' / 'style.css').read_text()}</style>")


@st.cache_resource
def _init_db():
    auth.init_db()


_init_db()
metrics = load_metrics()
if metrics is None:
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()

for key, default in [("user", None), ("review", ""), ("analysed", None), ("fresh", False), ("true_label", None)]:
    st.session_state.setdefault(key, default)

# ------------------------------------------------------------------ signed out: login screen only
if st.session_state.user is None:
    html_block("<style>section[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'],"
               "[data-testid='stExpandSidebarButton'] {display:none !important}"
               ".block-container {max-width: 1360px; padding-top: 1.2rem}"
               "[data-testid='stHeader'] {display:none}</style>")
    st.navigation([st.Page(login.render, title="Sign in", icon=":material/login:", url_path="login")],
                  position="hidden").run()
    st.stop()


# ------------------------------------------------------------------ signed in
def _logout():
    for k in list(st.session_state):
        del st.session_state[k]
    st.session_state["signed_out"] = True


pages = {
    "dashboard": st.Page(dashboard.render, title="Dashboard", icon=":material/space_dashboard:",
                         url_path="dashboard", default=True),
    "analyze": st.Page(analyze.render, title="Analyse a review", icon=":material/edit_note:", url_path="analyze"),
    "batch": st.Page(batch.render, title="Batch analysis", icon=":material/table_view:", url_path="batch"),
    "history": st.Page(history.render, title="History", icon=":material/history:", url_path="history"),
    "pipeline": st.Page(pipeline.render, title="How it works", icon=":material/account_tree:", url_path="how-it-works"),
    "performance": st.Page(performance.render, title="Model performance", icon=":material/insights:",
                           url_path="performance"),
    "account": st.Page(account.render, title="Account", icon=":material/person:", url_path="account"),
}
st.session_state["pages"] = pages
nav = st.navigation({
    "Workspace": [pages["dashboard"], pages["analyze"], pages["batch"], pages["history"]],
    "Insights": [pages["pipeline"], pages["performance"]],
    "Settings": [pages["account"]],
})

st.logo(str(ROOT / "assets" / "logo.svg"), size="large")
best_model = BEST_MODEL_FILE.read_text().strip()
st.session_state.setdefault("model_name", best_model)

with st.sidebar:
    html_block('<div class="side-h">Classifier</div>')
    names = list(MODEL_FILES)
    st.selectbox("Classifier", names, key="model_name", label_visibility="collapsed",
                 format_func=lambda n: f"{n}  ★ best" if n == best_model else n)
    m = metrics["models"][st.session_state.model_name]
    st.caption(MODEL_INFO[st.session_state.model_name])
    html_block("".join(f'<div class="kv"><span>{lab}</span><span>{m[k]:.1%}</span></div>'
                       for k, lab in [("accuracy", "Accuracy"), ("f1", "F1-score")]))

    user = st.session_state.user
    initials = "".join(w[0] for w in user["full_name"].split()[:2]).upper()
    html_block(f'<div class="user-card"><div class="avatar">{html.escape(initials)}</div>'
               f'<div class="who"><div class="n">{html.escape(user["full_name"])}</div>'
               f'<div class="u">@{html.escape(user["username"])}</div></div></div>')
    st.button("Sign out", on_click=_logout, width="stretch", icon=":material/logout:")

if st.session_state.pop("just_signed_in", False):
    st.toast(f"Welcome, {user['full_name'].split()[0]}!", icon=":material/waving_hand:")

nav.run()

html_block('<div class="footer">Python · NLTK · scikit-learn · Streamlit · Plotly'
           '<br>Ansh Gupta · NLP project</div>')
