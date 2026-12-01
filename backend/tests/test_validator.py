"""Validator agent: hallucinated citations and invalid responses (fake LLM, no network)."""
import asyncio

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app import llm, search
from app.agents import nodes, validator
from app.agents.graph import build_graph


def source(ref):
    doc_id = ref.split(" › ")[0]
    return {"ref": ref, "doc_id": doc_id, "section": ref.split(" › ")[-1], "title": doc_id,
            "document_type": "runbook", "access_level": "internal", "created_date": "2026-01-20",
            "source_path": f"{doc_id}.md", "score": 1.0, "text": "..."}


def state(answer, route="retrieve", sources=(), tools=()):
    return {"answer": answer, "route": route, "role": "analyst",
            "sources": [source(s) for s in sources], "tool_results": list(tools)}


def tool(kind, name):
    return {"kind": kind, "name": name, "arguments": {}, "ok": True, "output": "{}"}


# --- the check itself -----------------------------------------------------------------

def test_valid_citations_pass():
    r = validator.check(state("Do this [RB-004 › Steps] and see [INC-2026-002 › Summary].",
                              sources=["RB-004 › Steps", "INC-2026-002 › Summary"]))
    assert r["unknown"] == [] and r["problems"] == [] and len(r["cited"]) == 2


def test_several_citations_in_one_bracket_and_spacing_variants():
    r = validator.check(state("Steps [RB-004 › Symptoms, RB-001>Before you start].",
                              sources=["RB-004 › Symptoms", "RB-001 › Before you start"]))
    assert r["unknown"] == [] and len(r["cited"]) == 2


def test_invented_citation_is_flagged():
    r = validator.check(state("Restart it [RB-999 › Steps], see [RB-004 › Steps].", sources=["RB-004 › Steps"]))
    assert r["unknown"] == ["RB-999 › Steps"]
    assert any("not found" in p for p in r["problems"])


def test_section_that_was_not_retrieved_is_flagged():
    r = validator.check(state("See [RB-004 › Rollback].", sources=["RB-004 › Steps"]))
    assert r["unknown"] == ["RB-004 › Rollback"]


def test_bare_doc_id_of_a_retrieved_document_is_accepted():
    r = validator.check(state("8 incidents, e.g. [INC-2026-017].", route="research", sources=["INC-2026-017"]))
    assert r["problems"] == []


def test_tool_and_analysis_labels():
    tools = [tool("mcp", "get_service"), tool("analysis", "python_analysis")]
    ok = validator.check(state("Degraded [live: get_service]; total 143300 [analysis].", route="tools", tools=tools))
    assert ok["problems"] == []
    bad = validator.check(state("On call: Lahiru [live: who_is_on_call].", route="tools", tools=tools))
    assert bad["unknown"] == ["live: who_is_on_call"]  # that tool was never called


def test_citation_in_a_direct_answer_is_flagged():
    r = validator.check(state("Hello! As [POL-001] says...", route="direct"))
    assert r["unknown"] == ["POL-001"]


def test_ordinary_brackets_and_links_are_not_citations():
    r = validator.check(state("Use [this link](https://x.example) and tick [x]. [note: 5 steps]",
                              route="direct"))
    assert r["cited"] == [] and r["problems"] == []


def test_answer_without_citations_is_reported_as_ungrounded():
    r = validator.check(state("Just restart the service.", sources=["RB-004 › Steps"]))
    assert r["problems"] == ["answer cites none of the retrieved sources"]


def test_no_citations_needed_when_search_failed_or_direct():
    assert validator.check({**state("Search is unavailable.", sources=["RB-004 › Steps"]),
                            "retrieval_error": "down"})["problems"] == []
    assert validator.check(state("Hi, how can I help?", route="direct"))["problems"] == []


def test_empty_answer_is_invalid():
    assert "empty answer" in validator.check(state("", route="direct"))["problems"]


# --- in the graph ---------------------------------------------------------------------------

class Fakes:
    def __init__(self, answer_pieces):
        self.answer_pieces = answer_pieces

    async def ainvoke(self, messages, *, tier, build=None, run_name=None, parent_config=None):
        if run_name == "supervisor_decision":
            return nodes.Route(decision="retrieve", reason="t", standalone_question=messages[-1].content)
        return nodes.Queries(queries=["pool full"])

    async def astream_text(self, messages, *, tier, run_name=None, parent_config=None):
        for p in self.answer_pieces:
            yield p

    async def search(self, role, req):
        return search.SearchResponse(query=req.query, alpha=0.7, access_levels=[], results=[
            search.SearchResult(
                chunk_id="RB-004#Steps", doc_id="RB-004", title="Pool", section="Steps",
                document_type="runbook", department="payments", access_level="internal",
                created_date="2026-01-20", source_path="RB-004.md", score=1.0,
                text="RB-004: h | Steps\nCheck pg_stat_activity.")])


def run(monkeypatch, pieces):
    f = Fakes(pieces)
    monkeypatch.setattr(llm, "ainvoke", f.ainvoke)
    monkeypatch.setattr(llm, "astream_text", f.astream_text)
    monkeypatch.setattr(search, "search", f.search)
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}}

    async def go():
        st = {"question": "pool full?", "role": "viewer", "messages": [HumanMessage("pool full?", id="h1")]}
        return [e async for e in graph.astream(st, config=cfg, stream_mode="custom")]
    events = asyncio.run(go())
    return events, graph.get_state(cfg).values


def validator_events(events):
    return [(e["status"], e["detail"]) for e in events if e["type"] == "agent" and e["agent"] == "validator"]


def test_graph_verifies_good_citations(monkeypatch):
    events, _ = run(monkeypatch, ["Check ", "[RB-004 › Steps]", "."])
    assert validator_events(events)[-1] == ("done", "Citations verified: 1 of 1 match the gathered sources")


def test_graph_flags_invented_citation_and_stores_the_note(monkeypatch):
    events, values = run(monkeypatch, ["Check [RB-004 › Steps], then reboot [RB-777 › Reboot]."])
    status, detail = validator_events(events)[-1]
    assert status == "error" and "RB-777 › Reboot" in detail
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert "could not be matched" in streamed and "[RB-777 › Reboot]" in streamed
    stored = values["messages"]
    assert len(stored) == 2 and "could not be matched" in stored[-1].content  # replaced, not added
    assert values["answer"] == stored[-1].content


def test_graph_replaces_empty_answer(monkeypatch):
    events, values = run(monkeypatch, ["   "])
    assert values["answer"] == validator.FALLBACK_ANSWER
    assert validator.FALLBACK_ANSWER in "".join(e["text"] for e in events if e["type"] == "token")


@pytest.mark.parametrize("label", ["[RB-004 › Steps]", "[RB-004>Steps]", "[rb-004 › steps]"])
def test_normalised_matching(label):
    assert validator.check(state(f"See {label}.", sources=["RB-004 › Steps"]))["problems"] == []
