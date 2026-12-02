"""Chat screen (all roles): talk to the LangGraph agents through POST /chat (SSE).

While an answer is being prepared, the agent activity panel shows each step live
(guard -> supervisor -> retrieval / research / tools / analysis -> response -> validator), and
the answer streams in as it is written. Sources, and the code and result of a
Python analysis, are shown under the answer, with 👍/👎 buttons that send feedback
to the answer's LangSmith trace.

Memory lives on the backend: this page only keeps the `conversation_id` it got
from the first answer and sends it with every follow-up, plus a copy of the
messages to display.
"""
import pandas as pd
import streamlit as st

import api

AGENT_ICONS = {"guard": "🛡️", "supervisor": "🧭", "retrieval": "🔎", "research": "🔬",
               "tools": "🔌", "analysis": "📊", "response": "✍️",
               "validator": "✅", "memory": "🧠"}
LEVEL_BADGE = {"public": "🟢", "internal": "🔵", "confidential": "🔴"}
EXAMPLES = [
    "What should I do if the payment-switch connection pool is full?",
    "How do I fail over card processing to the secondary processor?",
    "How long do we keep transaction records?",
    "Why did the QR payments certificate expire if renewal was automated?",
    "Summarize all payment outages in the last year and identify recurring root causes.",
    "Compare the incidents caused by certificate expiry: what went wrong each time?",
    "Who is on call for card-auth-service, and is it healthy right now?",
    "Which root cause led to the most failed transactions? Show totals per cause.",
]

st.title("💬 Chat")
messages: list[dict] = st.session_state.setdefault("chat_messages", [])


def show_activity(steps: list[str], expanded: bool = False) -> None:
    with st.expander(f"🤖 Agent activity ({len(steps)} steps)", expanded=expanded):
        for step in steps:
            st.markdown(step)


def show_sources(sources: list[dict], answer: str) -> None:
    """Sources the answer actually cites come first, marked 📌; the rest were
    retrieved but not used."""
    cited = [s for s in sources if s["ref"] in answer]
    other = [s for s in sources if s["ref"] not in answer]
    with st.expander(f"📚 Sources: {len(cited)} cited, {len(sources)} retrieved"):
        for s in cited + other:
            badge = LEVEL_BADGE.get(s["access_level"], "")
            pin = "📌 " if s in cited else ""
            st.markdown(f"{pin}**[{s['ref']}]** {s['title']}")
            st.caption(f"{badge} {s['access_level']} · {s['document_type']} · {s['created_date']} · "
                       f"`{s['source_path']}` · score {s['score']:.2f}")


def show_analysis(analysis: dict) -> None:
    """Code the analysis agent ran in the sandbox, and its result (with a chart
    for two-column tables with numbers)."""
    with st.expander("📊 Analysis: code and result"):
        st.code(analysis["code"], language="python")
        result = analysis.get("result")
        if not result:
            return
        if result["type"] == "value":
            st.metric("result", result["value"])
            return
        df = pd.DataFrame(result["rows"], columns=result["columns"])
        st.dataframe(df, width="stretch", hide_index=True)
        if len(df.columns) == 2 and pd.api.types.is_numeric_dtype(df[df.columns[1]]):
            st.bar_chart(df.set_index(df.columns[0]))


def show_feedback(m: dict) -> None:
    """👍/👎 under an answer, sent to its LangSmith trace (POST /chat/feedback).
    Only shown when the backend sent a run id (tracing on)."""
    run_id = m.get("run_id")
    if not run_id:
        return
    if m.get("feedback_sent") is not None:
        st.caption(("👍" if m["feedback_sent"] else "👎") + " Thanks, your feedback was recorded.")
        return
    score = st.feedback("thumbs", key=f"feedback_{run_id}")
    if score is None:
        return
    label = "What was wrong? (optional)" if score == 0 else "Any comment? (optional)"
    comment = st.text_input(label, key=f"feedback_comment_{run_id}", max_chars=1000)
    if st.button("Send feedback", key=f"feedback_send_{run_id}"):
        status, body = api.post("/chat/feedback", {
            "run_id": run_id, "feedback_token": m["feedback_token"], "score": score,
            "comment": comment or None})
        if status == 202:
            m["feedback_sent"] = score
            st.rerun()
        else:
            st.error(f"Feedback not sent: {api.describe_error(body)}")


def activity_line(event: dict) -> str:
    icon = AGENT_ICONS.get(event["agent"], "•")
    status = {"start": "started", "progress": "…", "done": "✓", "error": "⚠️"}.get(event["status"], "")
    return f"{icon} **{event['agent'].capitalize()}** {status} {event.get('detail', '')}"


# --- conversation so far ---------------------------------------------------------

for m in messages:
    with st.chat_message(m["role"]):
        if m.get("activity"):
            show_activity(m["activity"])
        st.markdown(m["content"])
        if m.get("analysis"):
            show_analysis(m["analysis"])
        if m.get("sources"):
            show_sources(m["sources"], m["content"])
        if m.get("error"):
            st.error(m["error"])
        if m["role"] == "assistant":
            show_feedback(m)

if not messages:
    st.caption("Ask about incidents, runbooks, architecture, policies or products, live system "
               "status and on-call (analyst/admin), or numbers from the incident data "
               "(analyst/admin). For example:")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"example_{i}", width="stretch"):
            st.session_state.pending_question = example
            st.rerun()

question = st.chat_input("Ask Mahaweli Assistant…") or st.session_state.pop("pending_question", None)

# --- new question -------------------------------------------------------------------

if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("🤖 Agents are working…", expanded=True)
        answer_box = st.empty()
        answer, steps, sources, error, analysis, done = "", [], [], None, None, {}

        payload = {"message": question}
        if st.session_state.get("conversation_id"):
            payload["conversation_id"] = st.session_state.conversation_id
        for event, data in api.sse_events("/chat", payload):
            if event == "agent":
                line = activity_line(data)
                steps.append(line)
                status.markdown(line)
                status.update(label=f"🤖 {line}")
            elif event == "token":
                answer += data["text"]
                answer_box.markdown(answer + " ▌")
            elif event == "sources":
                sources = data["sources"]
            elif event == "analysis":
                analysis = data
            elif event == "error":
                error = api.describe_error(data)
            elif event == "done":
                done = data
                st.session_state.conversation_id = data.get("conversation_id")
            elif event == "http_error":
                if data["status"] == 429:
                    error = f"⏳ {api.describe_error(data)}"
                elif data["status"] == 422:
                    error = "Please enter a question (up to 2,000 characters)."
                else:
                    error = f"Request failed ({data['status']}): {api.describe_error(data)}"

        status.update(label=f"🤖 Agent activity ({len(steps)} steps)",
                      state="error" if error else "complete", expanded=False)
        answer_box.markdown(answer)
        if analysis:
            show_analysis(analysis)
        if sources:
            show_sources(sources, answer)
        if error:
            st.error(error)

        entry = {"role": "assistant", "content": answer, "activity": steps, "sources": sources,
                 "error": error, "analysis": analysis,
                 # Rating needs an answer and the trace id (sent only when LangSmith is on).
                 "run_id": done.get("run_id") if answer and not error else None,
                 "feedback_token": done.get("feedback_token")}
        show_feedback(entry)
    messages.append(entry)

if messages:
    col1, col2 = st.columns(2)
    if col1.button("➕ New conversation", width="stretch"):
        st.session_state.chat_messages = []
        st.session_state.pop("conversation_id", None)
        st.rerun()
    if col2.button("🗑️ Delete this conversation", width="stretch",
                   help="Removes it from the assistant's memory on the server"):
        if conv := st.session_state.pop("conversation_id", None):
            api.delete(f"/chat/{conv}")
        st.session_state.chat_messages = []
        st.rerun()
