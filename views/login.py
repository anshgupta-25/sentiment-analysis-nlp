"""Sign-in / create-account screen shown before the main app."""
import random
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from src import auth
from src.config import BEST_MODEL_FILE, ROOT
from src.ui import html_block, load_predictor

SAMPLE_CSV = ROOT / "sample_data" / "movie_reviews_sample.csv"

LOGO = ('<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" '
        'stroke-linejoin="round"><polyline points="3 17 9 10 13 14 21 5"/></svg>')

# ---------------------------------------------------------------- collage artwork (inline SVG)
CINEMA_SVG = """
<svg viewBox="0 0 600 680" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#3b2620"/><stop offset=".55" stop-color="#6b3a2a"/><stop offset="1" stop-color="#2a1a16"/>
    </linearGradient>
    <linearGradient id="scr" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffd9b8"/><stop offset=".6" stop-color="#f6a777"/><stop offset="1" stop-color="#e0673f"/>
    </linearGradient>
    <linearGradient id="beam" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0" stop-color="#fff3e2" stop-opacity=".55"/><stop offset="1" stop-color="#fff3e2" stop-opacity="0"/>
    </linearGradient>
    <radialGradient id="glow" cx=".5" cy=".3" r=".6">
      <stop offset="0" stop-color="#ffb487" stop-opacity=".55"/><stop offset="1" stop-color="#ffb487" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="600" height="680" fill="url(#wall)"/>
  <rect width="600" height="680" fill="url(#glow)"/>
  <path d="M0 0 h70 v680 h-70z M530 0 h70 v680 h-70z" fill="#8f2f24" opacity=".85"/>
  <path d="M10 0 v680 M30 0 v680 M50 0 v680 M550 0 v680 M570 0 v680 M590 0 v680" stroke="#6e221b" stroke-width="6"/>
  <g class="screen">
    <rect x="95" y="70" width="410" height="235" rx="10" fill="url(#scr)"/>
    <circle cx="380" cy="160" r="38" fill="#fff4e0" opacity=".95"/>
    <path d="M95 250 Q170 185 245 232 T405 214 T505 228 V305 H95z" fill="#c4553a" opacity=".9"/>
    <path d="M95 275 Q200 230 300 262 T505 255 V305 H95z" fill="#8f3a2a"/>
  </g>
  <path class="beam" d="M300 640 L95 305 L505 305 Z" fill="url(#beam)"/>
  <g fill="#1c1210">
    <g class="row r1">
      <rect x="40" y="430" width="74" height="70" rx="22"/><rect x="124" y="430" width="74" height="70" rx="22"/>
      <rect x="208" y="430" width="74" height="70" rx="22"/><rect x="318" y="430" width="74" height="70" rx="22"/>
      <rect x="402" y="430" width="74" height="70" rx="22"/><rect x="486" y="430" width="74" height="70" rx="22"/>
    </g>
    <g class="row r2">
      <rect x="0" y="520" width="84" height="82" rx="26"/><rect x="94" y="520" width="84" height="82" rx="26"/>
      <rect x="188" y="520" width="84" height="82" rx="26"/><rect x="328" y="520" width="84" height="82" rx="26"/>
      <rect x="422" y="520" width="84" height="82" rx="26"/><rect x="516" y="520" width="84" height="82" rx="26"/>
    </g>
    <rect y="610" width="600" height="70"/>
  </g>
  <g fill="#ffcfae" opacity=".9">
    <circle cx="160" cy="418" r="15"/><circle cx="356" cy="418" r="15"/><circle cx="440" cy="418" r="13"/>
  </g>
</svg>"""

STILL_SVG = """
<svg viewBox="0 0 500 380" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#7a8fd6"/><stop offset=".45" stop-color="#f3b48c"/><stop offset=".75" stop-color="#ffd8a8"/>
    </linearGradient>
    <linearGradient id="sea" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#e98c63"/><stop offset="1" stop-color="#5b4a7a"/>
    </linearGradient>
  </defs>
  <rect width="500" height="380" fill="url(#sky)"/>
  <circle class="sun" cx="310" cy="205" r="46" fill="#fff1d6"/>
  <path d="M0 230 L80 160 L140 205 L220 120 L300 210 L360 170 L430 215 L500 175 V260 H0z" fill="#6d4f7d" opacity=".75"/>
  <path d="M0 250 L60 215 L150 245 L240 190 L330 248 L420 222 L500 245 V270 H0z" fill="#4c3a63"/>
  <rect y="262" width="500" height="118" fill="url(#sea)"/>
  <g stroke="#fff1d6" stroke-linecap="round" opacity=".7">
    <line x1="270" y1="285" x2="350" y2="285" stroke-width="4"/><line x1="285" y1="303" x2="335" y2="303" stroke-width="3"/>
    <line x1="296" y1="320" x2="324" y2="320" stroke-width="2"/>
  </g>
  <g fill="#1d1c1a"><rect width="500" height="34"/><rect y="346" width="500" height="34"/></g>
  <g fill="#f6efe6">
    <rect x="14" y="9" width="22" height="16" rx="4"/><rect x="62" y="9" width="22" height="16" rx="4"/>
    <rect x="110" y="9" width="22" height="16" rx="4"/><rect x="158" y="9" width="22" height="16" rx="4"/>
    <rect x="206" y="9" width="22" height="16" rx="4"/><rect x="254" y="9" width="22" height="16" rx="4"/>
    <rect x="302" y="9" width="22" height="16" rx="4"/><rect x="350" y="9" width="22" height="16" rx="4"/>
    <rect x="398" y="9" width="22" height="16" rx="4"/><rect x="446" y="9" width="22" height="16" rx="4"/>
    <rect x="14" y="355" width="22" height="16" rx="4"/><rect x="62" y="355" width="22" height="16" rx="4"/>
    <rect x="110" y="355" width="22" height="16" rx="4"/><rect x="158" y="355" width="22" height="16" rx="4"/>
    <rect x="206" y="355" width="22" height="16" rx="4"/><rect x="254" y="355" width="22" height="16" rx="4"/>
    <rect x="302" y="355" width="22" height="16" rx="4"/><rect x="350" y="355" width="22" height="16" rx="4"/>
    <rect x="398" y="355" width="22" height="16" rx="4"/><rect x="446" y="355" width="22" height="16" rx="4"/>
  </g>
</svg>"""


def _collage() -> str:
    return (
        '<div class="collage">'
        f'<div class="tile t-main">{CINEMA_SVG}</div>'
        '<div class="tile t-review"><div class="rv">'
        '<div class="rv-top"><span class="stars">★★★★★</span><span class="rv-src">IMDB review</span></div>'
        '<div class="rv-q">“An <mark>absolute masterpiece</mark>. The performances were <mark>outstanding</mark> '
        'and I was <mark>hooked</mark> from start to finish.”</div>'
        '<div class="rv-res"><span class="pill pos">● Positive</span><span class="pct">96%</span></div>'
        '<div class="rv-bar"><i></i></div>'
        '</div></div>'
        f'<div class="tile t-still">{STILL_SVG}'
        '<span class="still-chip">😴 “dragged on far too long” · <b>Negative 88%</b></span></div>'
        '<div class="collage-cap"><div class="spaced">CineSense · NLP project</div>'
        '<div class="cap-title">Every review, <em>decoded.</em></div></div>'
        '</div>')


# ---------------------------------------------------------------- auth helpers
def _sign_in(user: dict):
    st.session_state["user"] = user
    st.session_state["just_signed_in"] = True


def _seed_demo_history(user_id: int, n: int = 18):
    """Give a (nearly) empty demo account some real predictions spread over the last 10 days,
    so the dashboard has something to show."""
    if len(auth.get_history(user_id, limit=5)) >= 5 or not SAMPLE_CSV.exists():
        return
    rows = pd.read_csv(SAMPLE_CSV).head(n)
    model = BEST_MODEL_FILE.read_text().strip()
    preds = load_predictor(model).predict_many(rows["review"].astype(str).tolist())
    rng = random.Random(7)
    now = datetime.now()
    for text, p in zip(rows["review"], preds):
        when = now - timedelta(days=rng.randint(0, 9), hours=rng.randint(0, 10), minutes=rng.randint(0, 59))
        auth.add_prediction(user_id, str(text).replace("<br />", " "), p.label, p.confidence, model,
                            source=rng.choice(["single", "single", "batch"]),
                            created_at=when.isoformat(timespec="seconds"))


def _demo_login():
    user = auth.authenticate(*auth.DEMO_USER[:2])
    _seed_demo_history(user["id"])
    _sign_in(user)


def _set_mode(mode: str):
    st.session_state["auth_mode"] = mode


# ---------------------------------------------------------------- page
def render():
    st.session_state.setdefault("auth_mode", "signin")
    if st.session_state.pop("signed_out", False):
        st.toast("You've signed out. See you at the next screening!", icon=":material/check_circle:")
    mode = st.session_state["auth_mode"]

    # ---- top navigation bar
    with st.container(key="topnav", horizontal=True, vertical_alignment="center"):
        html_block(f'<div class="nav-brand"><span class="logo-dot">{LOGO}</span>'
                   '<div><div class="nb-name">CineSense</div><div class="nb-sub">SENTIMENT · NLP</div></div></div>')
        html_block('<div class="nav-links"><span>Instant analysis</span><span>Word-level insights</span>'
                   '<span>Batch mode</span><span>3 ML models</span></div>')
        st.button("Login", key="nav_login", on_click=_set_mode, args=("signin",))
        st.button("Sign up", key="nav_signup", on_click=_set_mode, args=("signup",))
        st.button("Try the demo", key="nav_demo", on_click=_demo_login, icon=":material/bolt:")

    st.write("")
    left, _, right = st.columns([1.2, .12, 1], vertical_alignment="center")
    with left:
        html_block(_collage())

    with right, st.container(key="login_form"):
        if mode == "signin":
            html_block('<div class="spaced accent">Your workspace</div>'
                       '<h1 class="welcome">Welcome back,<br><em>critic.</em></h1>'
                       '<p class="welcome-sub">Sign in to your dashboard, saved analyses and model insights.</p>')
            st.button("Continue with the demo account", key="demo_login", on_click=_demo_login,
                      icon=":material/movie:", width="stretch")
            html_block('<div class="or-line"><span>or with your username</span></div>')
            with st.form("signin", border=False):
                u = st.text_input("Username", placeholder="your username")
                p = st.text_input("Password", type="password", placeholder="••••••••")
                submitted = st.form_submit_button("Sign in  →", width="stretch")
            if submitted:
                try:
                    _sign_in(auth.authenticate(u, p))
                    st.rerun()
                except auth.AuthError as e:
                    st.error(str(e))
            with st.container(horizontal=True, horizontal_alignment="center", key="switch_row"):
                html_block('<span class="switch-txt">New to CineSense?</span>')
                st.button("Create an account", key="to_signup", on_click=_set_mode, args=("signup",), type="tertiary")
        else:
            html_block('<div class="spaced accent">Join CineSense</div>'
                       '<h1 class="welcome">Your seat is<br><em>waiting.</em></h1>'
                       '<p class="welcome-sub">Create a free account to save every analysis to your own dashboard.</p>')
            with st.form("signup", border=False):
                name = st.text_input("Full name", placeholder="e.g. Ansh Gupta")
                u2 = st.text_input("Username", placeholder="3–20 letters, numbers or _")
                c1, c2 = st.columns(2)
                p1 = c1.text_input("Password", type="password", placeholder="min. 6 characters")
                p2 = c2.text_input("Confirm password", type="password", placeholder="repeat it")
                submitted = st.form_submit_button("Create account  →", width="stretch")
            if submitted:
                if p1 != p2:
                    st.error("The two passwords do not match.")
                else:
                    try:
                        _sign_in(auth.create_user(u2, p1, name))
                        st.rerun()
                    except auth.AuthError as e:
                        st.error(str(e))
            html_block('<div class="secure-note">🔒 Passwords are salted and hashed (PBKDF2-SHA256) before storage.</div>')
            with st.container(horizontal=True, horizontal_alignment="center", key="switch_row"):
                html_block('<span class="switch-txt">Already have an account?</span>')
                st.button("Sign in", key="to_signin", on_click=_set_mode, args=("signin",), type="tertiary")
