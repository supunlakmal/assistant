"""Backend client and session helpers shared by the entrypoint and all views."""
import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
SESSION_EXPIRED = "Your session has expired. Please sign in again."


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
    # Also forget the chat on screen and cached data, so the next person to sign in
    # on this browser sees nothing of the previous session.
    for key in ("token", "user", "permissions", "chat_messages", "conversation_id",
                "analytics_datasets"):
        st.session_state.pop(key, None)
    if reason:
        st.session_state.logout_reason = reason


def get(path: str) -> tuple[int, Any]:
    """GET an authenticated endpoint; returns (status_code, json body).

    Status 0 means the backend could not be reached. A 401 logs the user out
    and reruns the app, so callers never see it.
    """
    try:
        resp = httpx.get(f"{BACKEND_URL}{path}", headers=auth_headers(), timeout=10)
    except httpx.HTTPError as exc:
        return 0, {"detail": f"Backend unreachable: {exc}"}
    if resp.status_code == 401:
        logout(SESSION_EXPIRED)
        st.rerun()
    return resp.status_code, resp.json()


def post(path: str, payload: dict, timeout: float = 30) -> tuple[int, Any]:
    """POST JSON to an authenticated endpoint; same conventions as `get`."""
    try:
        resp = httpx.post(f"{BACKEND_URL}{path}", json=payload, headers=auth_headers(), timeout=timeout)
    except httpx.HTTPError as exc:
        return 0, {"detail": f"Backend unreachable: {exc}"}
    if resp.status_code == 401:
        logout(SESSION_EXPIRED)
        st.rerun()
    return resp.status_code, resp.json()


def delete(path: str) -> int:
    """DELETE an authenticated endpoint; returns the status code (0 = unreachable)."""
    try:
        return httpx.delete(f"{BACKEND_URL}{path}", headers=auth_headers(), timeout=10).status_code
    except httpx.HTTPError:
        return 0


def rate_limit_status() -> dict | None:
    """The user's remaining requests (reading it doesn't use one up)."""
    status, body = get("/auth/rate-limit")
    return body if status == 200 else None


def sse_events(path: str, payload: dict) -> Iterator[tuple[str, dict]]:
    """POST and yield (event, data) pairs from a Server-Sent Events response.

    Errors before the stream starts are yielded as an ("http_error", {...}) event
    with the status code and the backend's error body, so callers handle every
    outcome in one loop. A 401 logs the user out and reruns the app.
    """
    timeout = httpx.Timeout(10.0, read=180.0)  # agents can take a while between events
    try:
        with httpx.stream("POST", f"{BACKEND_URL}{path}", json=payload,
                          headers=auth_headers(), timeout=timeout) as resp:
            if resp.status_code == 401:
                logout(SESSION_EXPIRED)
                st.rerun()
            if resp.status_code != 200:
                resp.read()
                try:
                    body = resp.json()
                except ValueError:
                    body = {"detail": resp.text[:200]}
                yield "http_error", {"status": resp.status_code, **body}
                return
            event = "message"
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    event = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    yield event, json.loads(line[len("data:"):].strip())
    except httpx.HTTPError as exc:
        yield "error", {"detail": f"Backend unreachable: {exc}"}


def show_screen_data(path: str) -> None:
    """Render a placeholder screen's backend payload, or the access error."""
    status, body = get(path)
    if status == 200:
        st.success(f"Backend allowed `GET {path}`")
        st.info(f"Placeholder for: **{body.pop('feature')}** (coming soon)")
        for key, value in body.items():
            st.subheader(key.replace("_", " ").capitalize())
            if isinstance(value, list):
                st.dataframe(value, width="stretch")
            else:
                st.json(value)
    elif status == 403:
        st.error(f"⛔ Backend refused `GET {path}`: {describe_error(body)}")
    elif status == 429:
        st.warning(f"⏳ {describe_error(body)}")
    else:
        st.error(f"Request failed ({status}): {describe_error(body)}")


def describe_error(body: Any) -> str:
    """Backend error message plus its reference id, which matches the server logs."""
    if not isinstance(body, dict):
        return str(body)
    message = str(body.get("detail", "Unknown error"))
    if ref := body.get("request_id"):
        message += f" (ref: {ref})"
    return message
