"""Hybrid knowledge search over PostgreSQL + pgvector, with role-based access filtering.

How one search works:
1. Two searches run in parallel over the same `chunks` table, with the same filter:
   - meaning: the query is embedded (app/vector_store.py) and pgvector returns the
     chunks with the closest embeddings (cosine distance, `<=>`, HNSW index);
   - keywords: PostgreSQL full-text search returns the chunks that share words
     with the query, ranked by `ts_rank_cd`. Words are combined with OR, so a
     chunk does not need every word of a long question to be found.
2. The two ranked lists are merged with weighted Reciprocal Rank Fusion (RRF):
       score = alpha / (K + rank_meaning) + (1 - alpha) / (K + rank_keywords)
   RRF uses positions, not raw scores, so the two very different score scales
   (cosine similarity vs. text rank) never need to be compared. alpha=1 is pure
   meaning search, alpha=0 pure keyword search; the side with weight 0 is skipped.
   Scores are scaled so that rank 1 in both lists gives 1.0.
   Documents named in the question by id ("What happened in INC-2026-011?") are
   also looked up exactly (`doc_id = ANY(...)`, same filter) and placed first, with
   1.0 added to their score. Keyword search alone can't do this reliably: it splits
   "INC-2026-011" into "inc", "2026", "011", which every 2026 incident shares.
3. The filter always restricts `access_level` to what the user's role may see
   (rbac.ROLE_ACCESS_LEVELS). It is built here from the authenticated user, never
   from the request, so no client or agent can widen it. Values are passed as
   query parameters, never pasted into the SQL text (no SQL injection).

psycopg is used synchronously, so its calls run in worker threads
(asyncio.to_thread) to keep the event loop free, under an overall timeout.

Design patterns:
- RAG retrieval with hybrid search (meaning + keywords, merged with RRF).
- Scatter-gather: the retrievers run in parallel, then their results are merged.
- Security in the data layer: the access filter is part of the SQL query itself.
- Adapter: synchronous database calls are wrapped for async code
  (asyncio.to_thread + timeout).
"""
import asyncio
import logging
import re
import time
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends
from langsmith import traceable
from pydantic import BaseModel, Field, field_validator

from app import config, vector_store
from app.auth import User
from app.documents import DOCUMENT_TYPES
from app.errors import VectorStoreUnavailableError
from app.rate_limit import rate_limited
from app.rbac import ROLE_ACCESS_LEVELS, Permission, Role
from app.tracing import redact, request_metadata

log = logging.getLogger(__name__)

RRF_K = 60  # the usual constant: dampens the gap between rank 1 and rank 2

# Document ids such as INC-2026-011, RB-004, POL-001, ARCH-002.
DOC_ID_PATTERN = re.compile(r"\b[A-Za-z]{2,6}-\d{3,4}(?:-\d{2,4})?\b")


# --- request / response models -------------------------------------------

class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    alpha: float = Field(default=config.SEARCH_DEFAULT_ALPHA, ge=0.0, le=1.0)
    document_types: list[str] | None = None
    departments: list[str] | None = None
    created_after: date | None = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("query must have at least 2 characters")
        return v

    @field_validator("document_types")
    @classmethod
    def known_types(cls, v: list[str] | None) -> list[str] | None:
        unknown = sorted(set(v or []) - DOCUMENT_TYPES)
        if unknown:
            raise ValueError(f"unknown document_types {unknown}; use {sorted(DOCUMENT_TYPES)}")
        return v


class SearchResult(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    document_type: str
    department: str
    access_level: str
    created_date: str
    source_path: str
    score: float
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc_id} › {self.section}"


class SearchResponse(BaseModel):
    query: str
    alpha: float
    access_levels: list[str]  # what the user's role was allowed to see
    results: list[SearchResult]


# --- pure helpers (unit-tested) -------------------------------------------

def build_filter(role: Role, req: SearchRequest) -> tuple[str, dict[str, Any]]:
    """SQL WHERE clause and its parameters. The access-level clause is always present.

    Only fixed SQL text is written here; every value goes in `params` and is sent
    separately by the driver, so nothing in the request can change the query."""
    clauses = ["access_level = ANY(%(access_levels)s)"]
    params: dict[str, Any] = {"access_levels": list(ROLE_ACCESS_LEVELS[role])}
    if req.document_types:
        clauses.append("document_type = ANY(%(document_types)s)")
        params["document_types"] = req.document_types
    if req.departments:
        clauses.append("department = ANY(%(departments)s)")
        params["departments"] = req.departments
    if req.created_after:
        clauses.append("created_date >= %(created_after)s")
        params["created_after"] = req.created_after
    return " AND ".join(clauses), params


def named_doc_ids(query: str) -> list[str]:
    """Document ids written in the query, upper-cased, without duplicates."""
    return list(dict.fromkeys(m.upper() for m in DOC_ID_PATTERN.findall(query)))


def fuse(meaning: list[dict], keywords: list[dict], alpha: float, top_k: int,
         named: list[dict] | None = None) -> list[SearchResult]:
    """Weighted Reciprocal Rank Fusion of two ranked lists of rows (best first).
    Rows in `named` (documents the question names by id) get a bonus that puts
    them above every other row; among themselves they keep their RRF order."""
    scores: dict[str, float] = {}
    rows: dict[str, dict] = {}
    for weight, ranked in ((alpha, meaning), (1 - alpha, keywords)):
        if weight <= 0:
            continue
        for rank, row in enumerate(ranked, start=1):
            scores[row["chunk_id"]] = scores.get(row["chunk_id"], 0.0) + weight / (RRF_K + rank)
            rows[row["chunk_id"]] = row
    named_ids = {row["chunk_id"] for row in named or []}
    for row in named or []:  # +1.0 after scaling: the largest possible RRF score
        scores[row["chunk_id"]] = scores.get(row["chunk_id"], 0.0) + 1 / (RRF_K + 1)
        rows[row["chunk_id"]] = row
    # Named rows first, then by score.
    best = sorted(scores, key=lambda cid: (cid in named_ids, scores[cid]), reverse=True)[:top_k]
    return [_to_result(rows[cid], scores[cid] * (RRF_K + 1)) for cid in best]


def _to_result(row: dict, score: float) -> SearchResult:
    created = row["created_date"]
    return SearchResult(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        title=row["title"],
        section=row["section"],
        document_type=row["document_type"],
        department=row["department"],
        access_level=row["access_level"],
        created_date=created.isoformat() if isinstance(created, date) else str(created),
        source_path=row["source_path"],
        score=round(score, 4),
        text=row["text"],
    )


# --- SQL ---------------------------------------------------------------------

_SELECT = ("chunk_id, doc_id, title, section, document_type, department, access_level, "
           "created_date, source_path, text")


def meaning_sql(where: str) -> str:
    # `<=>` is cosine distance (0 = same direction). ORDER BY distance + LIMIT lets
    # Postgres use the HNSW index. With a selective filter, an HNSW scan could stop
    # before it finds enough allowed rows; iterative scans (pgvector 0.8) keep going.
    return (f"SELECT {_SELECT}, 1 - (embedding <=> %(vector)s) AS similarity FROM chunks "
            f"WHERE {where} ORDER BY embedding <=> %(vector)s LIMIT %(limit)s")


def keyword_sql(where: str) -> str:
    # plainto_tsquery joins the query's words with AND (&); replacing & with OR (|)
    # finds chunks that share any of the words, and ts_rank_cd ranks the ones that
    # share more of them higher. The words are already normalised (stemmed, stop
    # words removed), so the rebuilt query uses the plain 'simple' configuration.
    return (f"SELECT {_SELECT}, ts_rank_cd(tsv, q) AS rank FROM chunks, "
            "to_tsquery('simple', replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | ')) AS q "
            f"WHERE {where} AND tsv @@ q ORDER BY rank DESC LIMIT %(limit)s")


def id_lookup_sql(where: str) -> str:
    return f"SELECT {_SELECT} FROM chunks WHERE {where} AND doc_id = ANY(%(doc_ids)s) LIMIT %(limit)s"


def _fetch(action: str, sql: str, params: dict[str, Any], iterative_scan: bool = False) -> list[dict]:
    with vector_store.connection(action) as conn:
        if iterative_scan:  # SET LOCAL: only for this transaction
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        return conn.execute(sql, params).fetchall()


def _rows_summary(rows: list[dict]) -> dict:
    return {"rows": [{"id": r["chunk_id"], "access_level": r["access_level"]} for r in rows]}


@traceable(name="pgvector_meaning_search", run_type="retriever",
           process_inputs=lambda i: {"where": i["where"], "limit": i["limit"]},
           process_outputs=_rows_summary)
def _meaning_search(where: str, params: dict, vector: list[float], limit: int) -> list[dict]:
    import numpy as np

    return _fetch("meaning_search", meaning_sql(where),
                  {**params, "vector": np.array(vector, dtype=np.float32), "limit": limit},
                  iterative_scan=True)


@traceable(name="postgres_keyword_search", run_type="retriever",
           process_inputs=lambda i: {"where": i["where"], "limit": i["limit"]},
           process_outputs=_rows_summary)
def _keyword_search(where: str, params: dict, text: str, limit: int) -> list[dict]:
    return _fetch("keyword_search", keyword_sql(where), {**params, "text": text, "limit": limit})


@traceable(name="postgres_id_lookup", run_type="retriever",
           process_inputs=lambda i: {"where": i["where"], "doc_ids": i["doc_ids"]},
           process_outputs=_rows_summary)
def _id_lookup(where: str, params: dict, doc_ids: list[str], limit: int) -> list[dict]:
    return _fetch("id_lookup", id_lookup_sql(where), {**params, "doc_ids": doc_ids, "limit": limit})


async def _search(role: Role, req: SearchRequest) -> list[SearchResult]:
    where, params = build_filter(role, req)
    limit = max(config.SEARCH_CANDIDATES, req.top_k)

    async def meaning() -> list[dict]:
        if req.alpha <= 0:
            return []
        vector = (await asyncio.to_thread(vector_store.embed, [req.query], "query"))[0]
        return await asyncio.to_thread(_meaning_search, where, params, vector, limit)

    async def keywords() -> list[dict]:
        if req.alpha >= 1:
            return []
        return await asyncio.to_thread(_keyword_search, where, params, req.query, limit)

    async def named() -> list[dict]:
        doc_ids = named_doc_ids(req.query)
        if not doc_ids:
            return []
        return await asyncio.to_thread(_id_lookup, where, params, doc_ids, limit)

    meaning_rows, keyword_rows, named_rows = await asyncio.gather(meaning(), keywords(), named())
    return fuse(meaning_rows, keyword_rows, req.alpha, req.top_k, named_rows)


def _trace_search_output(resp: SearchResponse) -> dict:
    """Results in LangSmith's document format, so the retriever view renders them."""
    return redact({
        "access_levels": resp.access_levels,
        "documents": [
            {"type": "Document", "page_content": r.text,
             "metadata": {"chunk_id": r.chunk_id, "score": r.score, "access_level": r.access_level,
                          "source_path": r.source_path}}
            for r in resp.results
        ],
    })


@traceable(
    name="knowledge_search",
    run_type="retriever",
    process_inputs=lambda inputs: redact({"role": inputs["role"], **inputs["req"].model_dump(mode="json")}),
    process_outputs=_trace_search_output,
)
async def search(role: Role, req: SearchRequest) -> SearchResponse:
    """Run a search for a user with `role`. Raises VectorStoreUnavailableError on
    any database failure or when it takes longer than SEARCH_TIMEOUT_SECONDS."""
    start = time.perf_counter()
    try:
        results = await asyncio.wait_for(_search(role, req), config.SEARCH_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:  # not the builtin TimeoutError on Python 3.10
        raise VectorStoreUnavailableError(
            f"search timed out after {config.SEARCH_TIMEOUT_SECONDS}s"
        ) from None
    log.info(
        "search",
        extra={
            "query_chars": len(req.query),  # length only: queries may contain customer data
            "alpha": req.alpha,
            "role": role.value,
            "results": len(results),
            "top_doc": results[0].doc_id if results else None,
            "duration_ms": round((time.perf_counter() - start) * 1000),
        },
    )
    return SearchResponse(
        query=req.query,
        alpha=req.alpha,
        access_levels=list(ROLE_ACCESS_LEVELS[role]),
        results=results,
    )


# --- API -------------------------------------------------------------------

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def search_endpoint(
    body: SearchRequest, user: User = Depends(rate_limited(Permission.SEARCH))
) -> SearchResponse:
    """Hybrid (meaning + keyword) search over the knowledge base. Results are limited
    to the access levels the caller's role may see."""
    return await search(user.role, body, langsmith_extra=request_metadata(user))
