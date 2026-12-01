"""Analytics screen (analyst, admin): the sandboxed Python analysis tool.

Code runs on the backend in an isolated process (POST /analytics/run); the
`incidents` dataset is limited to what the user's role may see.
"""
import pandas as pd
import streamlit as st

import api

PRESETS = {
    "Failed transactions by root cause": (
        "result = (incidents.groupby('root_cause_category')['failed_transactions']\n"
        "          .sum().sort_values(ascending=False))"
    ),
    "Payment incidents in the last year, by root cause": (
        "recent = incidents[incidents.payment_related & (incidents.created_date >= '2025-11-30')]\n"
        "print(f'{len(recent)} payment incidents since 2025-11-30')\n"
        "result = recent.root_cause_category.value_counts()"
    ),
    "Incidents per month": (
        "result = (incidents.set_index('created_date')\n"
        "          .resample('MS').size().rename('incidents'))"
    ),
    "Average outage length by service (minutes)": (
        "result = (incidents.groupby('service')['duration_minutes']\n"
        "          .mean().round(1).sort_values(ascending=False))"
    ),
    "Largest incidents": (
        "cols = ['incident_id', 'service', 'severity', 'duration_minutes', 'failed_transactions']\n"
        "result = incidents.sort_values('failed_transactions', ascending=False)[cols].head(5)"
    ),
    "Blocked example: read a file": "result = open('../.env').read()",
    "Blocked example: endless loop": "while True:\n    pass",
}

st.title("📊 Analytics")
st.caption(
    "Run pandas over the incident data in a sandbox on the server. "
    "Assign your answer to `result`; `incidents`, `pd` and `np` are ready to use."
)

with st.expander("📋 Dataset: `incidents`"):
    # Fetched once per session: every widget click reruns this page, and each
    # backend call counts against the user's rate limit.
    if "analytics_datasets" not in st.session_state:
        status, body = api.get("/analytics/datasets")
        if status == 200:
            st.session_state.analytics_datasets = body
    else:
        status, body = 200, st.session_state.analytics_datasets
    if status == 200:
        info = body[0]
        st.caption(f"{info['rows']} rows visible to your role")
        st.dataframe(
            [{"column": k, "description": v} for k, v in info["columns"].items()],
            width="stretch", hide_index=True,
        )
    else:
        st.error(api.describe_error(body))

preset = st.selectbox("Start from an example", list(PRESETS))
if st.session_state.get("analytics_preset") != preset:
    st.session_state.analytics_preset = preset
    st.session_state.analytics_code = PRESETS[preset]

code = st.text_area("Python (pandas)", key="analytics_code", height=160)

if st.button("Run", type="primary"):
    with st.spinner("Running in the sandbox..."):
        status, body = api.post("/analytics/run", {"code": code})

    if status == 200 and body["ok"]:
        if body["stdout"]:
            st.code(body["stdout"], language="text")
        result = body["result"]
        if result is None:
            st.info("The code ran but did not set `result`.")
        elif result["type"] == "value":
            st.metric("result", result["value"])
        else:
            df = pd.DataFrame(result["rows"], columns=result["columns"])
            if result["truncated"]:
                st.caption(f"Showing the first {len(df)} of {result['total_rows']} rows")
            st.dataframe(df, width="stretch", hide_index=True)
            # Two columns with a numeric second one: show a bar chart too.
            if len(df.columns) == 2 and pd.api.types.is_numeric_dtype(df[df.columns[1]]):
                st.bar_chart(df.set_index(df.columns[0]))
    elif status == 200:
        st.error(f"🐍 Your code raised an error: {body['error']}")
        if body["stdout"]:
            st.code(body["stdout"], language="text")
    elif status == 400:
        st.error(f"🛡️ {api.describe_error(body)}")
    elif status == 504:
        st.warning(f"⌛ {api.describe_error(body)}")
    elif status == 429:
        st.warning(f"⏳ {api.describe_error(body)}")
    else:
        st.error(f"Analysis failed ({status}): {api.describe_error(body)}")
