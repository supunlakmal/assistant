import os
from collections.abc import Iterator

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Assistant", page_icon="💬")


def backend_healthy() -> bool:
    try:
        return httpx.get(f"{BACKEND_URL}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {st.session_state.token}"}


def login(email: str, password: str) -> str | None:
    """Log in and store the session. Returns an error message on failure."""
    try:
        resp = httpx.post(
            f"{BACKEND_URL}/auth/login",
            json={"email": email, "password": password},
            timeout=10,
        )
    except httpx.HTTPError:
        return "Cannot reach the backend."
    if resp.status_code == 401:
        return "Invalid email or password."
    if resp.status_code != 200:
        return f"Login failed ({resp.status_code})."
    data = resp.json()
    st.session_state.token = data["access_token"]
    st.session_state.user = data["user"]
    st.session_state.permissions = fetch_permissions()
    return None


def fetch_permissions() -> list[str]:
    try:
        resp = httpx.get(f"{BACKEND_URL}/auth/permissions", headers=auth_headers(), timeout=5)
        resp.raise_for_status()
        return resp.json()["permissions"]
    except httpx.HTTPError:
        return []


def logout(reason: str | None = None) -> None:
    """JWTs are stateless, so logging out just means forgetting the token."""
    for key in ("token", "user", "permissions"):
        st.session_state.pop(key, None)
    if reason:
        st.session_state.logout_reason = reason


def sse_stream(path: str) -> Iterator[str]:
    """Yield the `data:` payloads of an SSE stream until a [DONE] message."""
    with httpx.stream(
        "GET", f"{BACKEND_URL}{path}", headers=auth_headers(), timeout=None
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            yield data + "\n\n"


def login_page() -> None:
    st.title("Sign in")
    if reason := st.session_state.pop("logout_reason", None):
        st.warning(reason)
    with st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", use_container_width=True)
    if submitted:
        error = login(email, password)
        if error:
            st.error(error)
        else:
            st.rerun()


def main_page() -> None:
    user = st.session_state.user
    with st.sidebar:
        st.write(f"Signed in as **{user['name']}** · `{user['role']}`")
        st.caption(user["email"])
        perms = st.session_state.get("permissions") or []
        st.caption("Permissions: " + (", ".join(perms) or "none"))
        if st.button("Log out"):
            logout()
            st.rerun()

    st.title("Assistant")
    if st.button("Test stream"):
        try:
            st.write_stream(sse_stream("/stream"))
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                logout("Your session has expired. Please sign in again.")
                st.rerun()
            st.error(f"Stream failed: {exc}")
        except httpx.HTTPError as exc:
            st.error(f"Stream failed: {exc}")


with st.sidebar:
    st.caption(f"Backend: `{BACKEND_URL}`")
    if not backend_healthy():
        st.error("Backend is unreachable — start it with `uvicorn app.main:app --reload`")

if "token" in st.session_state:
    main_page()
else:
    login_page()
