"""Research agent: the Recursive Language Model (RLM) pattern for questions that
span many documents, e.g. "Summarize all payment outages in the last year and
identify recurring root causes".

A single LLM call over every relevant document would be slow, expensive and
lose detail ("lost in the middle"). Instead the corpus is treated as data that
smaller LLM calls work through, and their results are combined recursively:

1. Decompose  (fast model)  The question becomes a plan: sub-questions, metadata
                            filters (document types, date range, departments), an
                            extraction goal for the sub-agents, and a Python
                            (pandas) search plan.
2. Explore + gather         The Python search plan runs in the sandbox over a table
                            of document metadata (only the documents the user's role
                            may see, no text) and selects the candidates: complete
                            coverage, e.g. every payment incident since a date. If
                            it fails, the metadata filters are used instead. Hybrid-
                            search hits for each sub-question are added. Documents
                            are read whole.
3. Batch                    Documents are split into small batches (size budget).
4. Sub-agents (fast model)  One call per batch, in parallel, extracts structured
                            findings per document: relevant or not, a summary,
                            key facts with numbers and dates, a category label.
5. Aggregate (recursive)    If there are more relevant findings than one call
                            should combine (RLM_FAN_IN), they are merged in groups
                            by further sub-calls, and those results again, until
                            they fit: a tree reduction.
6. Synthesize               The response agent (main model) writes the final
                            answer from the aggregated research notes, citing
                            documents as [DOC-ID].

Every step is reported to the activity panel and traced in LangSmith (each
sub-agent and aggregation call is its own run). Failures degrade: a failed
batch is reported as unread instead of stopping the research.

Design patterns:
- Orchestrator-workers: a planner splits the task, sub-agents do the parts.
- Plan-and-execute: the plan (including a Python search plan) is made first.
- Parallelization: sub-agents run on batches at the same time (asyncio.gather).
- Map-reduce / tree aggregation: findings are merged in groups, then the
  merged results are merged again, until one report remains.
"""
import asyncio
import logging
from datetime import date
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import StreamWriter
from pydantic import BaseModel, Field

from app import config as app_config
from app import corpus, guardrails, llm, sandbox, search
from app.agents import prompts
from app.agents.nodes import emit, node
from app.agents.state import ChatState, Source
from app.documents import Document
from app.errors import AppError, VectorStoreUnavailableError
from app.rbac import Role

log = logging.getLogger(__name__)

DocumentType = Literal["incident", "runbook", "architecture", "policy", "product_spec", "meeting_notes"]


# --- structured outputs ---------------------------------------------------------------

class ResearchPlan(BaseModel):
    sub_questions: list[str] = Field(min_length=1, max_length=5,
                                     description="2-5 focused questions that together answer the request")
    document_types: list[DocumentType] = Field(default_factory=list,
                                               description="Only these document types; empty = any")
    created_after: str | None = Field(default=None, description="YYYY-MM-DD lower date bound, if the request implies one")
    departments: list[str] = Field(default_factory=list, description="Only these departments; empty = any")
    extraction_goal: str = Field(description="What each sub-agent must extract from every document")
    selection_code: str | None = Field(
        default=None, description="pandas code over `documents` that assigns the selected rows to `result`")


class DocFinding(BaseModel):
    doc_id: str
    relevant: bool = Field(description="Does this document help answer the request?")
    summary: str = Field(default="", description="1-2 sentences, relevant content only")
    facts: list[str] = Field(default_factory=list, description="Key facts with exact numbers, dates, names")
    category: str | None = Field(default=None, description="Short label for grouping, e.g. a root-cause type")


class BatchFindings(BaseModel):
    findings: list[DocFinding]


# --- pure helpers (unit-tested) ---------------------------------------------------------

def parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def choose_documents(filtered: list[Document], hits: list[Document],
                     has_filters: bool, limit: int) -> list[Document]:
    """Filters give complete coverage when they narrow the corpus enough; search hits
    decide what matters most otherwise."""
    if has_filters and filtered:
        if len(filtered) <= limit:
            return filtered
        allowed = {d.doc_id for d in filtered}
        ranked = [d for d in hits if d.doc_id in allowed]
        rest = [d for d in filtered if d.doc_id not in {r.doc_id for r in ranked}]
        return (ranked + rest)[:limit]
    return hits[:limit]


def make_batches(docs: list[Document], max_docs: int, max_chars: int) -> list[list[Document]]:
    batches: list[list[Document]] = []
    current: list[Document] = []
    size = 0
    for doc in docs:
        length = len(corpus.render(doc))
        if current and (len(current) >= max_docs or size + length > max_chars):
            batches.append(current)
            current, size = [], 0
        current.append(doc)
        size += length
    if current:
        batches.append(current)
    return batches


def format_finding(f: DocFinding, doc: Document) -> str:
    meta = [doc.created_date.isoformat(), doc.document_type]
    meta += [f"{k}: {v}" for k, v in doc.extra.items()]
    facts = "; ".join(f.facts)
    category = f" | category: {f.category}" if f.category else ""
    return f"[{doc.doc_id}] ({', '.join(meta)}){category}\n{f.summary}" + (f"\nFacts: {facts}" if facts else "")


def chunked(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


# --- steps ----------------------------------------------------------------------------------

async def plan(state: ChatState, config: RunnableConfig) -> ResearchPlan:
    question = state.get("standalone_question") or state["question"]
    try:
        return await llm.ainvoke(
            [SystemMessage(prompts.RESEARCH_PLANNER.format(
                today=date.today().isoformat(),
                columns="\n".join(f"- {k}: {v}" for k, v in corpus.METADATA_COLUMNS.items()))),
             HumanMessage(question)],
            tier="fast", build=lambda m: m.with_structured_output(ResearchPlan),
            run_name="rlm_decompose", parent_config=config,
        )
    except AppError:
        return ResearchPlan(sub_questions=[question], extraction_goal=question)


def selected_ids(result: dict | None) -> list[str]:
    """Document ids from the Python plan's `result`: a table with a doc_id column
    (DataFrame or Series of rows), or a list of ids."""
    if not result:
        return []
    if result["type"] == "table":
        if "doc_id" not in result["columns"]:
            return []
        i = result["columns"].index("doc_id")
        return [str(row[i]) for row in result["rows"]]
    value = result.get("value")
    if isinstance(value, list):
        return [str(v) for v in value if isinstance(v, str)]
    return []


async def run_python_plan(role: Role, code: str) -> tuple[list[Document], str | None]:
    """Run the planner's pandas search plan in the sandbox over the metadata of the
    documents this role may see. Returns (selected documents, error or None)."""
    try:
        response = await sandbox.run_analysis(code, {"documents": corpus.metadata_rows(role)})
    except AppError as exc:  # rejected by the sandbox's checks, or too slow
        return [], exc.public_message
    if not response["ok"]:
        return [], response.get("error") or "the code failed"
    docs = corpus.by_ids(role, selected_ids(response.get("result")))  # ids are re-checked for the role
    if not docs:
        return [], "the code selected no documents"
    return sorted(docs, key=lambda d: d.created_date, reverse=True), None


async def gather(role: Role, research_plan: ResearchPlan,
                 python_docs: list[Document] | None = None) -> tuple[list[Document], bool]:
    """Returns (documents to read, whether search was available). `python_docs` are
    the Python plan's selection; without them, the metadata filters are used."""
    created_after = parse_date(research_plan.created_after)
    types = list(research_plan.document_types) or None
    departments = research_plan.departments or None
    if python_docs:
        filtered, has_filters = python_docs, True
    else:
        filtered = corpus.select(role, types, created_after, departments)
        has_filters = bool(types or created_after or departments)

    search_ok = True
    hit_ids: list[str] = []
    try:
        responses = await asyncio.gather(*(
            search.search(role, search.SearchRequest(
                query=q[:500], top_k=10, document_types=types, departments=departments,
                created_after=created_after))
            for q in research_plan.sub_questions
        ))
        ranked = sorted((r for resp in responses for r in resp.results), key=lambda r: r.score, reverse=True)
        hit_ids = [r.doc_id for r in ranked]
    except VectorStoreUnavailableError:
        search_ok = False
    hits = corpus.by_ids(role, hit_ids)
    docs = choose_documents(filtered, hits, has_filters, app_config.RLM_MAX_DOCUMENTS)
    return docs, search_ok


async def read_batch(index: int, batch: list[Document], goal: str, question: str,
                     config: RunnableConfig) -> list[DocFinding] | None:
    """One sub-agent call. None if it failed (the batch is reported as unread)."""
    text = "\n\n".join(corpus.render(d) for d in batch)
    try:
        result: BatchFindings = await llm.ainvoke(
            [SystemMessage(prompts.RESEARCH_SUBAGENT.format(question=question, goal=goal)),
             HumanMessage(f"<documents>\n{text}\n</documents>")],
            tier="fast", build=lambda m: m.with_structured_output(BatchFindings),
            run_name=f"rlm_subagent_batch_{index + 1}", parent_config=config,
        )
    except AppError as exc:
        log.warning("rlm_batch_failed", extra={"batch": index + 1, "error": exc.internal_detail[:200]})
        return None
    allowed = {d.doc_id for d in batch}
    return [f for f in result.findings if f.doc_id in allowed]  # ignore invented ids


async def aggregate(notes: list[str], question: str, config: RunnableConfig,
                    writer: StreamWriter, level: int = 1) -> list[str]:
    """Recursive tree reduction: merge groups of RLM_FAN_IN notes with sub-calls
    until at most RLM_FAN_IN remain."""
    fan_in = app_config.RLM_FAN_IN
    if len(notes) <= fan_in:
        return notes
    groups = chunked(notes, fan_in)
    emit(writer, "research", "progress",
         f"Aggregation level {level}: merging {len(notes)} notes in {len(groups)} groups")

    async def merge(i: int, group: list[str]) -> str:
        try:
            out = await llm.ainvoke(
                [SystemMessage(prompts.RESEARCH_AGGREGATOR.format(question=question)),
                 HumanMessage("\n\n".join(group))],
                tier="fast", run_name=f"rlm_aggregate_l{level}_g{i + 1}", parent_config=config,
            )
            return llm.text_of(out).strip()
        except AppError:
            return "\n\n".join(group)  # keep the raw notes rather than lose them

    merged = list(await asyncio.gather(*(merge(i, g) for i, g in enumerate(groups))))
    if len(merged) >= len(notes):  # no progress (e.g. all merges failed): stop recursing
        return merged
    return await aggregate(merged, question, config, writer, level + 1)


# --- the node --------------------------------------------------------------------------------

@node
async def research(state: ChatState, config: RunnableConfig, writer: StreamWriter) -> dict:
    question = state.get("standalone_question") or state["question"]
    role = Role(state["role"])  # from the authenticated user, never from the LLM

    # 1. Decompose
    emit(writer, "research", "start", "Breaking the question into sub-questions")
    research_plan = await plan(state, config)
    filters = []
    if research_plan.document_types:
        filters.append("types: " + ", ".join(research_plan.document_types))
    if parse_date(research_plan.created_after):
        filters.append(f"since {research_plan.created_after}")
    if research_plan.departments:
        filters.append("departments: " + ", ".join(research_plan.departments))
    emit(writer, "research", "progress",
         f"Plan: {len(research_plan.sub_questions)} sub-questions"
         + (f" · filters: {'; '.join(filters)}" if filters else "")
         + " · " + " | ".join(research_plan.sub_questions),
         sub_questions=research_plan.sub_questions)

    # 2. Explore the collection with a Python search plan (in the sandbox), then gather
    python_docs = None
    code = (research_plan.selection_code or "").strip()
    if code:
        python_docs, error = await run_python_plan(role, code)
        shown = f"\n```python\n{code[:800]}\n```"
        if error:
            emit(writer, "research", "progress",
                 f"🐍 Python search plan failed ({error[:150]}); using the metadata filters instead{shown}",
                 code=code)
        else:
            emit(writer, "research", "progress",
                 f"🐍 Python search plan selected {len(python_docs)} documents: "
                 f"{', '.join(d.doc_id for d in python_docs)}{shown}", code=code)
    docs, search_ok = await gather(role, research_plan, python_docs)
    injected = [d.doc_id for d in docs if guardrails.scan_document(d.body)]
    if injected:  # indirect prompt injection: never shown to a sub-agent
        log.warning("guardrail_document", extra={"doc_ids": injected})
        emit(writer, "research", "progress",
             f"🛡️ Skipped {len(injected)} document(s) containing instructions: {', '.join(injected)}")
        docs = [d for d in docs if d.doc_id not in injected]
    if not docs:
        detail = "No documents found" + ("" if search_ok else " (search unavailable)")
        emit(writer, "research", "done", detail)
        return {"sources": [], "research_notes": "", "retrieval_error": None if search_ok
                else "Document search is temporarily unavailable."}

    # 3 + 4. Batch and read with parallel sub-agents
    batches = make_batches(docs, app_config.RLM_BATCH_DOCS, app_config.RLM_BATCH_CHARS)
    emit(writer, "research", "progress",
         f"Reading {len(docs)} documents in {len(batches)} batches with parallel sub-agents",
         documents=[d.doc_id for d in docs])

    async def run_batch(i: int, batch: list[Document]):
        found = await read_batch(i, batch, research_plan.extraction_goal, question, config)
        if found is None:
            emit(writer, "research", "progress", f"Sub-agent {i + 1}/{len(batches)}: failed, batch skipped")
        else:
            relevant = [f.doc_id for f in found if f.relevant]
            emit(writer, "research", "progress",
                 f"Sub-agent {i + 1}/{len(batches)}: {len(relevant)} of {len(batch)} relevant"
                 + (f" ({', '.join(relevant)})" if relevant else ""))
        return batch, found

    results = await asyncio.gather(*(run_batch(i, b) for i, b in enumerate(batches)))

    doc_by_id = {d.doc_id: d for d in docs}
    findings: list[DocFinding] = []
    unread: list[str] = []
    for batch, found in results:
        if found is None:
            unread += [d.doc_id for d in batch]
        else:
            findings += [f for f in found if f.relevant]
    findings.sort(key=lambda f: doc_by_id[f.doc_id].created_date)
    notes = [format_finding(f, doc_by_id[f.doc_id]) for f in findings]

    # 5. Aggregate recursively
    notes = await aggregate(notes, question, config, writer)

    header = (f"Reviewed {len(docs)} documents; {len(findings)} relevant"
              + (f"; could not read: {', '.join(unread)}" if unread else "") + ".")
    sources = [
        Source(ref=f.doc_id, doc_id=f.doc_id, section="whole document", title=doc_by_id[f.doc_id].title,
               document_type=doc_by_id[f.doc_id].document_type, access_level=doc_by_id[f.doc_id].access_level,
               created_date=doc_by_id[f.doc_id].created_date.isoformat(),
               source_path=doc_by_id[f.doc_id].source_path, score=1.0, text=f.summary)
        for f in findings
    ]
    emit(writer, "research", "done", header, relevant=len(findings))
    return {"sources": sources, "research_notes": header + "\n\n" + "\n\n".join(notes),
            "retrieval_error": None}
