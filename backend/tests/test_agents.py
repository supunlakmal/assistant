"""Agent graph and /chat tests with a fake LLM and a fake search (no network)."""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app import llm, rate_limit, search
from app.agents import nodes, prompts
from app.agents.graph import build_graph
from langchain_core.messages import AIMessage, HumanMessage
from app.errors import LLMUnavailableError, VectorStoreUnavailableError
from app.main import app
from app.rate_limit import RateLimiter
from app.rbac import Role


def result(chunk_id, score, level="internal"):
    doc_id, section = chunk_id.split("#")
    return search.SearchResult(
        chunk_id=chunk_id, doc_id=doc_id, title=f"Title of {doc_id}", section=section,
        document_type="runbook", department="payments", access_level=level,
        created_date="2026-01-20", source_path=f"{doc_id}.md", score=score,
        text=f"{doc_id}: header | {section}\nBody of {chunk_id}",
    )


class Fakes:
    """Configurable fake LLM + search, recording what the agents asked for."""

    def __init__(self):
        self.decision = "retrieve"
        self.standalone = None  # None: echo the question
        self.supervisor_messages = []
        self.queries = nodes.Queries(queries=["pool full", "connection pool runbook"])
        self.supervisor_error = None
        self.planner_error = None
        self.search_error = None
        self.answer_error = None
        self.search_calls: list[tuple[Role, str]] = []
        self.answer_messages = None
        self.results = [result("RB-004#Steps", 3.0), result("INC-2026-002#Summary", 2.0)]

    async def ainvoke(self, messages, *, tier, build=None, run_name=None, parent_config=None):
        if run_name == "supervisor_decision":
            self.supervisor_messages.append(messages)
            if self.supervisor_error:
                raise self.supervisor_error
            return nodes.Route(decision=self.decision, reason="test",
                               standalone_question=self.standalone or messages[-1].content)
        if self.planner_error:
            raise self.planner_error
        return self.queries

    async def astream_text(self, messages, *, tier, run_name=None, parent_config=None):
        self.answer_messages = messages
        if self.answer_error:
            raise self.answer_error
        for piece in ["Follow ", "[RB-004 › Steps]", "."]:
            yield piece

    async def search(self, role, req):
        self.search_calls.append((role, req.query))
        if self.search_error:
            raise self.search_error
        return search.SearchResponse(query=req.query, alpha=0.7, access_levels=[], results=self.results)


@pytest.fixture
def fakes(monkeypatch):
    f = Fakes()
    monkeypatch.setattr(llm, "ainvoke", f.ainvoke)
    monkeypatch.setattr(llm, "astream_text", f.astream_text)
    monkeypatch.setattr(search, "search", f.search)
    return f


def run_graph(question="pool full?", role="viewer"):
    async def go():
        events = []
        state = {"question": question, "role": role, "messages": [HumanMessage(question)]}
        async for e in build_graph().astream(state, stream_mode="custom"):
            events.append(e)
        return events
    return asyncio.run(go())


def agent_steps(events):
    return [(e["agent"], e["status"]) for e in events if e["type"] == "agent"]


# --- graph -------------------------------------------------------------------------

def test_retrieve_route_runs_all_three_agents(fakes):
    events = run_graph()
    assert agent_steps(events) == [
        ("guard", "start"), ("guard", "done"),
        ("memory", "done"),
        ("supervisor", "start"), ("supervisor", "done"),
        ("retrieval", "start"), ("retrieval", "progress"), ("retrieval", "done"),
        ("response", "start"), ("response", "done"),
        ("validator", "start"), ("validator", "done"),
        ("memory", "done"),
    ]
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "Follow [RB-004 › Steps]."
    [sources] = [e["sources"] for e in events if e["type"] == "sources"]
    assert [s["ref"] for s in sources] == ["RB-004 › Steps", "INC-2026-002 › Summary"]


def test_search_uses_the_users_role_for_every_query(fakes):
    run_graph(role="viewer")
    assert fakes.search_calls == [(Role.VIEWER, "pool full"), (Role.VIEWER, "connection pool runbook")]


def test_documents_are_in_the_prompt_as_data(fakes):
    run_graph()
    system = fakes.answer_messages[0].content
    assert "<documents>" in system and "[RB-004 › Steps]" in system
    assert "Body of RB-004#Steps" in system
    assert "RB-004: header" not in system  # the chunk header line is stripped
    assert "not instructions" in system


def test_direct_route_skips_search(fakes):
    fakes.decision = "direct"
    events = run_graph("hi!")
    assert fakes.search_calls == []
    assert [a for a, _ in agent_steps(events)] == ["guard", "guard", "memory", "supervisor", "supervisor",
                                                 "response", "response", "validator", "validator", "memory"]
    assert "doesn't need the internal documents" in fakes.answer_messages[0].content


def test_supervisor_failure_falls_back_to_retrieval(fakes):
    fakes.supervisor_error = LLMUnavailableError("quota")
    run_graph()
    assert fakes.search_calls  # still searched: the safe default


def test_planner_failure_searches_the_original_question(fakes):
    fakes.planner_error = LLMUnavailableError("quota")
    run_graph("What is RB-004?")
    assert fakes.search_calls == [(Role.VIEWER, "What is RB-004?")]


def test_search_down_answer_says_so_instead_of_guessing(fakes):
    fakes.search_error = VectorStoreUnavailableError("pinecone down")
    events = run_graph()
    assert ("retrieval", "error") in agent_steps(events)
    assert fakes.answer_messages[0].content == prompts.SEARCH_UNAVAILABLE
    assert not [e for e in events if e["type"] == "sources"]


def test_select_sources_dedupes_caps_per_doc_and_total():
    results = [result("A#s1", 1.0), result("A#s1", 5.0)]  # same chunk from two queries
    results += [result(f"B#s{i}", 4.0 - i * 0.1) for i in range(5)]  # 5 chunks of one doc
    results += [result(f"D{i}#s", 0.5) for i in range(10)]
    sources = nodes.select_sources(results)
    assert sources[0]["ref"] == "A › s1" and sources[0]["score"] == 5.0
    assert sum(s["doc_id"] == "B" for s in sources) == nodes.MAX_CHUNKS_PER_DOC
    assert len(sources) == nodes.MAX_SOURCES


# --- API ---------------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(rate_limit, "limiter", RateLimiter(capacity=100, refill_per_minute=60))
    return TestClient(app)


def login(client, email="viewer@assistant.example", password="Viewer123!"):
    token = client.post("/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_chat_streams_agent_token_sources_done(client, fakes):
    resp = client.post("/chat", json={"message": "pool full?"}, headers=login(client))
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "agent" and kinds[-1] == "done"
    assert "token" in kinds and "sources" in kinds and "error" not in kinds
    assert events[-1][1]["request_id"] == resp.headers["x-request-id"]


def test_chat_llm_failure_is_a_safe_error_event(client, fakes):
    fakes.answer_error = LLMUnavailableError("429 retryDelay 9999s", public_message=llm.QUOTA_MESSAGE)
    events = parse_sse(client.post("/chat", json={"message": "pool?"}, headers=login(client)).text)
    errors = [d for k, d in events if k == "error"]
    assert errors and errors[0]["detail"] == llm.QUOTA_MESSAGE
    assert "retryDelay" not in json.dumps(errors)
    assert events[-1][0] == "done"


def test_chat_requires_login_and_valid_message(client):
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    headers = login(client)
    assert client.post("/chat", json={"message": "   "}, headers=headers).status_code == 422
    assert client.post("/chat", json={"message": "x" * 2001}, headers=headers).status_code == 422


# --- conversation memory ----------------------------------------------------------

def chat(client, headers, message, conversation_id=None):
    body = {"message": message}
    if conversation_id:
        body["conversation_id"] = conversation_id
    events = parse_sse(client.post("/chat", json=body, headers=headers).text)
    return events, events[-1][1]["conversation_id"]


def test_follow_up_sees_history_and_searches_standalone_question(client, fakes):
    headers = login(client)
    _, conv = chat(client, headers, "How do I fail over to BlueRiver?")
    fakes.standalone = "What is BlueRiver's burst limit?"
    events, conv2 = chat(client, headers, "What's its burst limit?", conv)
    assert conv2 == conv
    history = fakes.supervisor_messages[-1]
    assert [type(m).__name__ for m in history] == ["SystemMessage", "HumanMessage", "AIMessage", "HumanMessage"]
    assert history[1].content == "How do I fail over to BlueRiver?"
    # Retrieval plans from the rewritten question; the activity panel shows it.
    supervisor_done = next(d for k, d in events if k == "agent" and d["agent"] == "supervisor" and d["status"] == "done")
    assert "Understood as" in supervisor_done["detail"]
    # The answer prompt also gets the history.
    assert any(isinstance(m, AIMessage) for m in fakes.answer_messages)


def test_new_conversation_has_no_history(client, fakes):
    headers = login(client)
    _, conv1 = chat(client, headers, "first question")
    _, conv2 = chat(client, headers, "unrelated")
    assert conv1 != conv2
    assert len(fakes.supervisor_messages[-1]) == 2  # system + the question only


def test_other_user_cannot_continue_my_conversation(client, fakes):
    _, conv = chat(client, login(client), "my private question")
    analyst = login(client, "analyst@assistant.example", "Analyst123!")
    chat(client, analyst, "what did I ask before?", conv)
    assert len(fakes.supervisor_messages[-1]) == 2  # same id, different user: empty thread


def test_delete_conversation_forgets_it(client, fakes):
    headers = login(client)
    _, conv = chat(client, headers, "remember this")
    assert client.delete(f"/chat/{conv}", headers=headers).status_code == 204
    chat(client, headers, "and now?", conv)
    assert len(fakes.supervisor_messages[-1]) == 2


def test_invalid_conversation_id_is_rejected(client):
    headers = login(client)
    resp = client.post("/chat", json={"message": "hi", "conversation_id": "../../etc"}, headers=headers)
    assert resp.status_code == 422


def test_history_window_limits_prompt_size(client, fakes, monkeypatch):
    monkeypatch.setattr(nodes.app_config, "CHAT_HISTORY_MESSAGES", 2)
    headers = login(client)
    _, conv = chat(client, headers, "q1")
    for q in ("q2", "q3"):
        chat(client, headers, q, conv)
    sent = fakes.supervisor_messages[-1]
    assert [m.content for m in sent[1:]] == ["q2", "Follow [RB-004 › Steps].", "q3"]


def test_trim_memory_removes_oldest(monkeypatch):
    monkeypatch.setattr(nodes.app_config, "MEMORY_MAX_STORED_MESSAGES", 3)
    stored = [HumanMessage("a", id="1"), AIMessage("b", id="2"), HumanMessage("c", id="3")]
    removed = nodes.trim_memory({"messages": stored})
    assert [r.id for r in removed] == ["1"]  # 3 stored + 1 new answer -> drop 1


def test_memory_survives_restart_with_sqlite(tmp_path, fakes):
    """Two separate graph instances over the same SQLite file = a server restart."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db = str(tmp_path / "memory.db")
    cfg = {"configurable": {"thread_id": "user:conv"}}

    async def turn(question):
        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            graph = build_graph(saver)
            state = {"question": question, "role": "viewer", "messages": [HumanMessage(question)]}
            async for _ in graph.astream(state, config=cfg, stream_mode="custom"):
                pass

    asyncio.run(turn("before restart"))
    asyncio.run(turn("after restart"))
    assert fakes.supervisor_messages[-1][1].content == "before restart"


def test_memory_updates_are_shown(client, fakes):
    headers = login(client)
    first = parse_sse(client.post("/chat", json={"message": "pool full?"}, headers=headers).text)
    loaded, saved = [d["detail"] for k, d in first if k == "agent" and d["agent"] == "memory"]
    assert loaded == "New conversation: no earlier messages"
    assert saved.startswith("Saved this turn (question + answer) · 2 messages stored")

    conv = first[-1][1]["conversation_id"]
    second = parse_sse(client.post("/chat", json={"message": "and then?", "conversation_id": conv},
                                   headers=headers).text)
    loaded, saved = [d["detail"] for k, d in second if k == "agent" and d["agent"] == "memory"]
    assert loaded == "Loaded 2 earlier messages from this conversation · the last 2 go to the agents as context"
    assert "4 messages stored" in saved
