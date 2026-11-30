"""Chat screen (all roles). Placeholder: streams the backend's demo SSE events."""
import httpx
import streamlit as st

import api

st.title("💬 Chat")
st.info("Placeholder for: **multi-turn chat with the LangGraph agents** (coming soon)")

if st.button("Test stream"):
    try:
        st.write_stream(api.sse_stream("/stream"))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            api.logout(api.SESSION_EXPIRED)
            st.rerun()
        st.error(f"Stream failed: {exc}")
    except httpx.HTTPError as exc:
        st.error(f"Stream failed: {exc}")
