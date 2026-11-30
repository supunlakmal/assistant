"""My Access (all roles): asks the backend for every screen, showing what it allows.

Pages a role can't use are already hidden from the navigation. This screen calls
the hidden ones anyway, to show that the backend refuses them too.
"""
import streamlit as st

import api

st.title("🔐 My Access")
user = st.session_state.user
st.write(f"Role: `{user['role']}` · Permissions: {', '.join(st.session_state.permissions) or 'none'}")
st.caption(
    "Each row is a live request to the backend with your token. Hiding a page in "
    "the UI is only convenience; these responses are the real access control."
)

rows = []
for screen, permission in [("search", "search"), ("analytics", "analytics"),
                           ("mcp", "mcp"), ("admin", "admin")]:
    path = f"/screens/{screen}"
    status, body = api.get(path)
    if status == 200:
        result = "✅ allowed (200)"
    elif status == 403:
        result = "⛔ forbidden (403)"
    elif status == 429:
        result = "⏳ rate limited (429)"
    else:
        result = f"⚠️ error ({status})"
    rows.append({"endpoint": f"GET {path}", "needs permission": permission, "backend response": result})

st.dataframe(rows, width="stretch", hide_index=True)
