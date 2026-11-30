"""Admin Console screen (admin only). Placeholder backed by GET /screens/admin."""
import streamlit as st

import api

st.title("🛠️ Admin Console")
api.show_screen_data("/screens/admin")
