"""Streamlit entrypoint: login, then role-filtered navigation between views."""
import streamlit as st

import api

st.set_page_config(page_title="Assistant", page_icon="💬")

# Each screen and the permission needed to see it (None = every signed-in user).
# The backend enforces the same permissions; hiding pages here is just UX.
SCREENS = [
    ("views/chat.py", "Chat", "💬", "chat"),
    ("views/search.py", "Knowledge Search", "🔎", "search"),
    ("views/analytics.py", "Analytics", "📊", "analytics"),
    ("views/mcp.py", "Enterprise Data (MCP)", "🔌", "mcp"),
    ("views/admin.py", "Admin Console", "🛠️", "admin"),
    ("views/access.py", "My Access", "🔐", None),
]


def login_page() -> None:
    st.title("Sign in")
    if reason := st.session_state.pop("logout_reason", None):
        st.warning(reason)
    with st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", width="stretch")
    if submitted:
        error = api.login(email, password)
        if error:
            st.error(error)
        else:
            st.rerun()


def user_sidebar() -> None:
    user = st.session_state.user
    with st.sidebar:
        st.write(f"Signed in as **{user['name']}** · `{user['role']}`")
        st.caption(user["email"])
        if limit := api.rate_limit_status():
            st.caption(
                f"Requests left: {limit['remaining']} / {limit['capacity']} "
                f"(+{limit['refill_per_minute']:g}/min)"
            )
        if st.button("Log out"):
            api.logout()
            st.rerun()


with st.sidebar:
    st.caption(f"Backend: `{api.BACKEND_URL}`")
    if not api.backend_healthy():
        st.error("Backend is unreachable — start it with `uvicorn app.main:app --reload`")

if "token" not in st.session_state:
    login_page()
else:
    allowed = set(st.session_state.get("permissions") or [])
    pages = [
        st.Page(path, title=title, icon=icon)
        for path, title, icon, permission in SCREENS
        if permission is None or permission in allowed
    ]
    nav = st.navigation(pages)
    user_sidebar()
    nav.run()
