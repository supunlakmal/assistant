"""Research agent (RLM) tests. The LLM and search are faked; the documents are the
real corpus, so access control and date filtering are tested on real data."""
import asyncio
import re
from datetime import date

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app import corpus, llm, search
from app.agents import nodes, prompts, research
from app.agents.graph import build_graph
from app.agents.research import BatchFindings, DocFinding, ResearchPlan
from app.errors import LLMUnavailableError
from app.rbac import Role

PAYMENT_PLAN = ResearchPlan(
    sub_questions=["Which payment outages happened?", "What were their root causes?"],
    document_types=["incident"], created_after="2025-11-30",
    extraction_goal="date, service, root cause, failed transactions",
)
NON_PAYMENT = {"INC-2026-006", "INC-2026-015"}  # mobile login, core banking batch


class Fakes:
    def __init__(self):
        self.plan = PAYMENT_PLAN
        self.plan_error = None
        self.failing_batches: set[int] = set()
        self.calls: list[str] = []
        self.answer_messages = None

    async def ainvoke(self, messages, *, tier, build=None, run_name=None, parent_config=None):
        self.calls.append(run_name)
        if run_name == "supervisor_decision":
            return nodes.Route(decision="research", reason="many documents",
                               standalone_question=messages[-1].content)
        if run_name == "rlm_decompose":
            if self.plan_error:
                raise self.plan_error
            return self.plan
        if run_name.startswith("rlm_subagent_batch_"):
            n = int(run_name.rsplit("_", 1)[1])
            if n in self.failing_batches:
                raise LLMUnavailableError("quota")
            ids = re.findall(r"=== \[([A-Z0-9-]+)\]", messages[-1].content)
            findings = [DocFinding(doc_id=i, relevant=i not in NON_PAYMENT, summary=f"summary {i}",
                                   facts=[f"fact {i}"], category="cat") for i in ids]
            findings.append(DocFinding(doc_id="INC-9999-999", relevant=True, summary="invented"))
            return BatchFindings(findings=findings)
        if run_name.startswith("rlm_aggregate"):
            return AIMessage("MERGED: " + " ".join(re.findall(r"\[[A-Z0-9-]+\]", messages[-1].content)))
        raise AssertionError(run_name)

    async def astream_text(self, messages, *, tier, run_name=None, parent_config=None):
        self.answer_messages = messages
        yield "report"

    async def search(self, role, req):
        return search.SearchResponse(query=req.query, alpha=0.7, access_levels=[], results=[])


@pytest.fixture
def fakes(monkeypatch):
    f = Fakes()
    monkeypatch.setattr(llm, "ainvoke", f.ainvoke)
    monkeypatch.setattr(llm, "astream_text", f.astream_text)
    monkeypatch.setattr(search, "search", f.search)
    return f


def run(question="Summarize payment outages last year", role="analyst"):
    async def go():
        events = []
        state = {"question": question, "role": role, "messages": [HumanMessage(question)]}
        async for e in build_graph().astream(state, stream_mode="custom"):
            events.append(e)
        return events
    return asyncio.run(go())


def sources_of(events):
    return [s["doc_id"] for e in events if e["type"] == "sources" for s in e["sources"]]


# --- end to end over the real corpus ----------------------------------------------------

def test_finds_the_eight_payment_incidents_of_the_last_year(fakes):
    events = run(role="analyst")
    assert sorted(sources_of(events)) == [
        "INC-2025-021", "INC-2026-002", "INC-2026-005", "INC-2026-008",
        "INC-2026-011", "INC-2026-014", "INC-2026-017", "INC-2026-020",
    ]
    system = fakes.answer_messages[0].content
    assert "<research_notes>" in system and "Reviewed 10 documents; 8 relevant." in system


def test_viewer_never_gets_confidential_documents(fakes):
    events = run(role="viewer")
    assert "INC-2026-011" not in sources_of(events)
    assert len(sources_of(events)) == 7
    assert "INC-2026-011" not in fakes.answer_messages[0].content


def test_invented_doc_ids_from_subagents_are_dropped(fakes):
    events = run()
    assert "INC-9999-999" not in sources_of(events)
    assert "INC-9999-999" not in fakes.answer_messages[0].content


def test_rlm_steps_are_reported_and_traced(fakes):
    events = run()
    details = [e["detail"] for e in events if e["type"] == "agent" and e["agent"] == "research"]
    assert details[1].startswith("Plan: 2 sub-questions · filters: types: incident; since 2025-11-30")
    assert any(d.startswith("Reading 10 documents in 3 batches") for d in details)
    assert any(d.startswith("Sub-agent 1/3:") for d in details)
    # One LLM run per sub-agent batch, then recursive aggregation (8 notes > fan-in 6).
    assert [c for c in fakes.calls if c.startswith("rlm_subagent")] == [
        "rlm_subagent_batch_1", "rlm_subagent_batch_2", "rlm_subagent_batch_3"]
    assert any(c.startswith("rlm_aggregate_l1") for c in fakes.calls)


def test_failed_batch_is_reported_not_fatal(fakes):
    fakes.failing_batches = {2}
    events = run()
    done = [e for e in events if e["type"] == "agent" and e["agent"] == "research" and e["status"] == "done"]
    assert "could not read" in done[0]["detail"]
    assert any(e["type"] == "token" for e in events)  # an answer is still written


def test_planner_failure_still_researches(fakes):
    fakes.plan_error = LLMUnavailableError("quota")
    events = run()
    assert any(e["type"] == "token" for e in events)


def test_answer_uses_research_prompt(fakes):
    run()
    assert fakes.answer_messages[0].content.startswith(prompts.BANK_CONTEXT)
    assert "Group findings into themes" in fakes.answer_messages[0].content


# --- pure helpers --------------------------------------------------------------------------

def test_parse_date():
    assert research.parse_date("2025-11-30") == date(2025, 11, 30)
    assert research.parse_date("last year") is None
    assert research.parse_date(None) is None


def test_choose_documents_prefers_complete_filtered_set():
    docs = corpus.select(Role.ADMIN, ["incident"])
    hits = corpus.by_ids(Role.ADMIN, ["RB-004"])
    assert research.choose_documents(docs, hits, True, 50) == docs  # all incidents, not the hit
    limited = research.choose_documents(docs, corpus.by_ids(Role.ADMIN, ["INC-2025-003"]), True, 3)
    assert limited[0].doc_id == "INC-2025-003" and len(limited) == 3  # ranked hits first
    assert research.choose_documents([], hits, False, 5) == hits  # no filters: search decides


def test_make_batches_respects_doc_and_size_limits():
    docs = corpus.select(Role.ADMIN, ["incident"])
    batches = research.make_batches(docs, max_docs=4, max_chars=10_000)
    assert [len(b) for b in batches] == [4, 4, 4]
    small = research.make_batches(docs[:3], max_docs=10, max_chars=1)  # each doc exceeds the budget
    assert [len(b) for b in small] == [1, 1, 1]


def test_aggregate_recurses_until_fan_in(monkeypatch):
    levels = []

    async def fake_ainvoke(messages, *, tier, build=None, run_name=None, parent_config=None):
        levels.append(run_name)
        return AIMessage("merged")

    monkeypatch.setattr(llm, "ainvoke", fake_ainvoke)
    monkeypatch.setattr(research.app_config, "RLM_FAN_IN", 2)
    notes = [f"[D{i}] note" for i in range(7)]
    out = asyncio.run(research.aggregate(notes, "q", {}, lambda e: None))
    assert len(out) <= 2
    # 7 notes -> 4 merged (level 1) -> 2 merged (level 2): a tree reduction.
    assert sorted({n.split("_g")[0] for n in levels}) == ["rlm_aggregate_l1", "rlm_aggregate_l2"]


def test_corpus_select_filters_and_role():
    viewer = {d.doc_id for d in corpus.select(Role.VIEWER)}
    admin = {d.doc_id for d in corpus.select(Role.ADMIN)}
    assert admin - viewer == {"POL-001", "ARCH-003", "INC-2026-011", "MTG-001"}
    recent = corpus.select(Role.ADMIN, ["incident"], date(2025, 11, 30))
    assert len(recent) == 10 and all(d.created_date >= date(2025, 11, 30) for d in recent)


# --- Python search plan (runs in the real sandbox) -----------------------------------------

PAYMENT_CODE = ('result = documents[(documents.document_type == "incident") & (documents.payment_related)'
                ' & (documents.created_date >= "2025-11-30")]')


def research_details(events):
    return [e["detail"] for e in events if e["type"] == "agent" and e["agent"] == "research"]


def test_python_plan_selects_the_payment_incidents(fakes):
    fakes.plan = PAYMENT_PLAN.model_copy(update={"selection_code": PAYMENT_CODE})
    events = run(role="analyst")
    [detail] = [d for d in research_details(events) if d.startswith("🐍")]
    assert detail.startswith("🐍 Python search plan selected 8 documents")
    assert PAYMENT_CODE in detail  # the code is shown in the activity panel
    assert len(sources_of(events)) == 8
    # Only the 8 selected documents were read (not the 2 non-payment incidents).
    assert any(d.startswith("Reading 8 documents") for d in research_details(events))


def test_python_plan_only_sees_the_roles_documents(fakes):
    fakes.plan = PAYMENT_PLAN.model_copy(update={"selection_code": PAYMENT_CODE})
    events = run(role="viewer")
    assert any(d.startswith("🐍 Python search plan selected 7 documents") for d in research_details(events))
    assert "INC-2026-011" not in sources_of(events)


def test_python_plan_cannot_pick_documents_outside_the_role(fakes):
    fakes.plan = PAYMENT_PLAN.model_copy(update={"selection_code": 'result = ["INC-2026-011", "POL-001"]'})
    events = run(role="viewer")
    assert any("failed (the code selected no documents)" in d for d in research_details(events))
    assert "INC-2026-011" not in sources_of(events)


@pytest.mark.parametrize("code", [
    "import os\nresult = os.listdir('.')",       # rejected by the sandbox
    "result = documents['no_such_column']",      # fails when run
    "result = documents[documents.doc_id == 'nothing']",  # selects nothing
])
def test_failed_python_plan_falls_back_to_metadata_filters(fakes, code):
    fakes.plan = PAYMENT_PLAN.model_copy(update={"selection_code": code})
    events = run(role="analyst")
    assert any("Python search plan failed" in d and "using the metadata filters" in d
               for d in research_details(events))
    assert len(sources_of(events)) == 8  # same result as before, via the filters


def test_selected_ids_shapes():
    table = {"type": "table", "columns": ["doc_id", "title"], "rows": [["A-001", "x"], ["B-002", "y"]]}
    assert research.selected_ids(table) == ["A-001", "B-002"]
    assert research.selected_ids({"type": "table", "columns": ["title"], "rows": [["x"]]}) == []
    assert research.selected_ids({"type": "value", "value": ["A-001", 3]}) == ["A-001"]
    assert research.selected_ids({"type": "value", "value": 5}) == []
    assert research.selected_ids(None) == []


def test_metadata_rows_have_no_document_text_and_respect_role():
    viewer = corpus.metadata_rows(Role.VIEWER)
    assert {r["doc_id"] for r in viewer} == {d.doc_id for d in corpus.visible(Role.VIEWER)}
    assert all("body" not in r and "text" not in r for r in viewer)
    assert set(viewer[0]) == set(corpus.METADATA_COLUMNS)
