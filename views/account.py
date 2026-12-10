"""Account settings: profile details and password change."""
import html
from datetime import datetime

import streamlit as st

from src import auth
from src.ui import current_user, html_block, page_header, user_history_df


def render():
    user = current_user()
    page_header("Account", "Your <em>profile</em>")
    st.write("")
    initials = "".join(w[0] for w in user["full_name"].split()[:2]).upper()
    since = datetime.fromisoformat(user["created_at"])
    n = len(user_history_df())
    html_block(f'<div class="profile"><div class="avatar lg">{html.escape(initials)}</div><div>'
               f'<div class="pname">{html.escape(user["full_name"])}</div>'
               f'<div class="pmeta">@{html.escape(user["username"])} · member since {since:%d %B %Y} · {n:,} analyses</div>'
               '</div></div>')
    st.write("")

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True, key="card_account_1"):
        st.markdown("#### Profile")
        with st.form("profile", border=False):
            name = st.text_input("Full name", value=user["full_name"])
            st.text_input("Username", value=user["username"], disabled=True)
            if st.form_submit_button("Save changes", type="primary"):
                try:
                    auth.update_name(user["id"], name)
                    st.session_state["user"] = auth.get_user(user["id"])
                    st.toast("Profile updated", icon=":material/check_circle:")
                    st.rerun()
                except auth.AuthError as e:
                    st.error(str(e))
    with c2, st.container(border=True, key="card_account_2"):
        st.markdown("#### Change password")
        with st.form("password", border=False, clear_on_submit=True):
            old = st.text_input("Current password", type="password")
            new = st.text_input("New password", type="password")
            new2 = st.text_input("Confirm new password", type="password")
            if st.form_submit_button("Update password", type="primary"):
                if new != new2:
                    st.error("The new passwords do not match.")
                else:
                    try:
                        auth.change_password(user["id"], old, new)
                        st.success("Password updated.")
                    except auth.AuthError as e:
                        st.error(str(e))
