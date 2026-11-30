"""Enterprise Data (MCP) screen (analyst, admin). Placeholder backed by GET /screens/mcp."""
import streamlit as st

import api

st.title("🔌 Enterprise Data (MCP)")
api.show_screen_data("/screens/mcp")
