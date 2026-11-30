import os
from collections.abc import Iterator

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Assistant", page_icon="💬")
st.title("Assistant")


def backend_healthy() -> bool:
    try:
        return httpx.get(f"{BACKEND_URL}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def sse_stream(path: str) -> Iterator[str]:
    """Yield the `data:` payloads of an SSE stream until a [DONE] message."""
    with httpx.stream("GET", f"{BACKEND_URL}{path}", timeout=None) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            yield data + "\n\n"


with st.sidebar:
    st.caption(f"Backend: `{BACKEND_URL}`")
    if backend_healthy():
        st.success("Backend is up")
    else:
        st.error("Backend is unreachable — start it with `uvicorn app.main:app --reload`")

if st.button("Test stream"):
    try:
        st.write_stream(sse_stream("/stream"))
    except httpx.HTTPError as exc:
        st.error(f"Stream failed: {exc}")
