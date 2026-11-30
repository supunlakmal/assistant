"""Analytics screen (analyst, admin). Placeholder backed by GET /screens/analytics."""
import streamlit as st

import api

st.title("📊 Analytics")
api.show_screen_data("/screens/analytics")
