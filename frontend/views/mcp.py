"""Enterprise Data (MCP) screen (analyst, admin), backed by /mcp/tools on the backend.

The backend checks the `mcp` permission and forwards the call to the MCP
enterprise-data server; this page never talks to the MCP server directly.
"""
import streamlit as st

import api

STATUS_BADGE = {"operational": "🟢 operational", "degraded": "🟠 degraded",
                "maintenance": "🔧 maintenance", "outage": "🔴 outage"}
SERVICES = ["payment-switch", "card-auth-service", "instapay-gateway", "qr-pay-service",
            "fraud-engine", "mobile-api", "integration-hub", "core-ledger", "identity-provider"]

st.title("🔌 Enterprise Data (MCP)")
st.caption("Live data from the bank's MCP server: people, on-call, services and tickets.")


def call(tool: str, arguments: dict) -> dict | None:
    """Call a tool through the backend; show errors and return None on failure."""
    with st.spinner(f"Calling `{tool}`..."):
        status, body = api.post(f"/mcp/tools/{tool}", arguments)
    if status == 200:
        return body["result"]
    icon = {400: "⚠️", 403: "⛔", 429: "⏳", 502: "🔌", 504: "⌛"}.get(status, "❌")
    st.error(f"{icon} {api.describe_error(body)}")
    return None


def person(p: dict | None) -> str:
    return f"{p['name']} ({p['title']})" if p else "—"


on_call_tab, services_tab, tickets_tab, people_tab, tools_tab = st.tabs(
    ["📟 On call", "🖥️ Services", "🎫 Tickets", "👥 People", "🧰 Tools"]
)

with on_call_tab:
    with st.form("on_call"):
        target = st.text_input("Team or service", "payment-switch",
                               help="e.g. payment-switch, Site Reliability, Digital Banking")
        submitted = st.form_submit_button("Who is on call?")
    if submitted and (r := call("who_is_on_call", {"team_or_service": target})):
        st.subheader(r["team"])
        col1, col2 = st.columns(2)
        col1.metric("Primary", r["primary"]["name"])
        col1.caption(f"{r['primary']['title']} · {r['primary']['email']}")
        col2.metric("Secondary", r["secondary"]["name"])
        col2.caption(f"{r['secondary']['title']} · {r['secondary']['email']}")
        st.caption(f"Rota until {r['until']}")

with services_tab:
    with st.form("services"):
        col1, col2 = st.columns(2)
        status_filter = col1.selectbox("Status", ["any", *STATUS_BADGE])
        tier_filter = col2.selectbox("Tier", ["any", 1, 2, 3])
        submitted = st.form_submit_button("List services")
    if submitted:
        args = {}
        if status_filter != "any":
            args["status"] = status_filter
        if tier_filter != "any":
            args["tier"] = tier_filter
        if r := call("list_services", args):
            st.dataframe(
                [{**s, "status": STATUS_BADGE.get(s["status"], s["status"])} for s in r["services"]],
                width="stretch", hide_index=True,
            )

    st.divider()
    name = st.selectbox("Service details", SERVICES)
    if st.button("Get service") and (s := call("get_service", {"name": name})):
        st.subheader(f"{s['name']} · tier {s['tier']} · {STATUS_BADGE.get(s['status'], s['status'])}")
        st.write(s["description"])
        if s["status_note"]:
            st.warning(s["status_note"])
        st.write(f"**Owner:** {s['owner_team']} · **Tech lead:** {person(s['tech_lead'])}")
        st.write(f"**Depends on:** {', '.join(s['depends_on']) or '—'}")
        st.write(f"**Used by:** {', '.join(s['used_by']) or '—'}")
        st.write(f"**Runbooks:** {', '.join(s['runbooks']) or '—'}")
        if s["open_tickets"]:
            st.dataframe(s["open_tickets"], width="stretch", hide_index=True)

with tickets_tab:
    with st.form("tickets"):
        col1, col2 = st.columns(2)
        t_status = col1.selectbox("Status", ["active", "all", "open", "investigating", "resolved", "closed"])
        t_service = col2.selectbox("Service", ["any", *SERVICES])
        submitted = st.form_submit_button("Get tickets")
    if submitted:
        args = {"status": t_status}
        if t_service != "any":
            args["service"] = t_service
        if r := call("get_tickets", args):
            st.caption(f"{r['count']} ticket(s)")
            for t in r["tickets"]:
                sev = f" · {t['severity']}" if t["severity"] else ""
                with st.expander(f"{t['id']} · {t['status']}{sev} — {t['title']}"):
                    st.write(f"**Service:** {t['service']} · **Opened:** {t['opened']} · "
                             f"**Assignee:** {person(t['assignee'])}")
                    if t["actions"]:
                        st.dataframe(
                            [{"action": a["action"], "owner": a["owner"]["name"] if a["owner"] else "—",
                              "due": a["due"], "status": a["status"]} for a in t["actions"]],
                            width="stretch", hide_index=True,
                        )
                    else:
                        st.caption("No action items.")

with people_tab:
    with st.form("people"):
        query = st.text_input("Name, title, team or email", "payments")
        submitted = st.form_submit_button("Find")
    if submitted and (r := call("find_employee", {"query": query})):
        st.caption(f"{r['count']} match(es)")
        st.dataframe(
            [{"name": e["name"], "title": e["title"], "team": e["team"], "email": e["email"],
              "manager": e["manager"]["name"] if e["manager"] else "—"} for e in r["employees"]],
            width="stretch", hide_index=True,
        )

with tools_tab:
    st.caption("The tools the MCP server offers (the agents will use the same list).")
    if st.button("Load tool list"):
        status, body = api.get("/mcp/tools")
        if status == 200:
            for t in body:
                with st.expander(f"`{t['name']}`"):
                    st.write(t["description"])
                    st.json(t["input_schema"], expanded=False)
        else:
            st.error(api.describe_error(body))
