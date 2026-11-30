"""Knowledge Search screen (viewer, analyst, admin). Placeholder backed by GET /screens/search."""
import streamlit as st

import api

st.title("🔎 Knowledge Search")
api.show_screen_data("/screens/search")
