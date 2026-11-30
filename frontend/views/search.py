"""Knowledge Search screen (viewer, analyst, admin), backed by POST /search."""
from datetime import date

import streamlit as st

import api

DOCUMENT_TYPES = ["incident", "runbook", "architecture", "policy", "product_spec", "meeting_notes"]
DEPARTMENTS = ["payments", "digital_banking", "infrastructure", "core_banking",
               "cards", "compliance", "customer_service", "security"]
LEVEL_BADGE = {"public": "🟢 public", "internal": "🔵 internal", "confidential": "🔴 confidential"}

st.title("🔎 Knowledge Search")
st.caption("Hybrid search over the bank's documents: meaning (dense) + keywords (sparse/BM25).")

with st.form("search"):
    query = st.text_input("Search", placeholder="e.g. what to do when the connection pool is full")
    with st.expander("Filters and options"):
        col1, col2 = st.columns(2)
        types = col1.multiselect("Document type", DOCUMENT_TYPES)
        departments = col2.multiselect("Department", DEPARTMENTS)
        use_date = col1.checkbox("Only documents created on or after")
        created_after = col1.date_input("Created after", value=date(2025, 11, 30), label_visibility="collapsed")
        top_k = col2.slider("Results", 1, 20, 5)
        alpha = st.slider(
            "Keywords ↔ meaning (alpha)", 0.0, 1.0, 0.7, 0.05,
            help="0 = keyword match only, 1 = meaning only. Try 'pg_stat_activity' at both ends.",
        )
    submitted = st.form_submit_button("Search", type="primary", width="stretch")

if submitted:
    payload = {"query": query, "top_k": top_k, "alpha": alpha}
    if types:
        payload["document_types"] = types
    if departments:
        payload["departments"] = departments
    if use_date:
        payload["created_after"] = created_after.isoformat()

    with st.spinner("Searching..."):
        status, body = api.post("/search", payload)

    if status == 200:
        results = body["results"]
        levels = ", ".join(body["access_levels"])
        st.caption(f"Your role can see: **{levels}** documents · {len(results)} result(s)")
        if not results:
            st.info("No matching documents.")
        for r in results:
            with st.container(border=True):
                st.markdown(f"**{r['doc_id']} › {r['section']}** — {r['title']}")
                st.caption(
                    f"score {r['score']:.3f} · {r['document_type']} · {r['department']} · "
                    f"{LEVEL_BADGE.get(r['access_level'], r['access_level'])} · "
                    f"{r['created_date']} · `{r['source_path']}`"
                )
                # The first line repeats doc id/title/section, already shown above.
                st.markdown(r["text"].split("\n", 1)[-1])
    elif status == 422:
        problems = "; ".join(f"{e['field']}: {e['message']}" for e in body.get("errors", []))
        st.warning(f"Please check your search: {problems or api.describe_error(body)}")
    elif status == 429:
        st.warning(f"⏳ {api.describe_error(body)}")
    elif status == 503:
        st.error(f"🔌 {api.describe_error(body)}")
    else:
        st.error(f"Search failed ({status}): {api.describe_error(body)}")
