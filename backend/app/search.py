"""Hybrid knowledge search over Pinecone, with role-based access filtering.

How one search works:
1. The query gets the same two embeddings as the documents: dense (meaning) and
   sparse (keywords).
2. They are weighted by `alpha`: dense * alpha, sparse * (1 - alpha). With the
   dotproduct metric this makes the score a blend of both, so alpha=1 is pure
   semantic search and alpha=0 pure keyword (BM25-style) search.
3. Every department namespace is queried in parallel with the same metadata
   filter, and the results are merged by score.
4. The filter always restricts `access_level` to what the user's role may see
   (rbac.ROLE_ACCESS_LEVELS). It is built here from the authenticated user, never
   from the request, so no client or agent can widen it.

The Pinecone SDK is synchronous, so its calls run in worker threads
(asyncio.to_thread) to keep the event loop free, under an overall timeout.

Design patterns:
- RAG retrieval with hybrid search (dense + sparse, weighted by alpha).
- Scatter-gather: all namespaces are queried in parallel and merged by score.
- Security in the data layer: the access filter is part of the query itself.
- Adapter: a sync SDK is wrapped for async code (asyncio.to_thread + timeout).
"""
import asyncio
import logging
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
from app.tracing import redact, request_metadata, without

log = logging.getLogger(__name__)

NAMESPACE_CACHE_SECONDS = 300
_namespaces: tuple[float, list[str]] | None = None  # (fetched_at, names)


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

def build_filter(role: Role, req: SearchRequest) -> dict[str, Any]:
    """Pinecone metadata filter. The access-level clause is always present."""
    clauses: list[dict[str, Any]] = [{"access_level": {"$in": list(ROLE_ACCESS_LEVELS[role])}}]
    if req.document_types:
        clauses.append({"document_type": {"$in": req.document_types}})
    if req.created_after:
        clauses.append({"created_date_num": {"$gte": int(req.created_after.strftime("%Y%m%d"))}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def weight_vectors(dense: list[float], sparse: dict, alpha: float) -> tuple[list[float], dict]:
    """Convex combination of dense and sparse scores (Pinecone's hybrid recipe)."""
    return (
        [v * alpha for v in dense],
        {"indices": sparse["indices"], "values": [v * (1 - alpha) for v in sparse["values"]]},
    )


def select_namespaces(available: list[str], departments: list[str] | None) -> list[str]:
    if not departments:
        return available
    return [ns for ns in available if ns in set(departments)]


def merge_matches(per_namespace: list[list[Any]], top_k: int) -> list[SearchResult]:
    """Merge results from all namespaces, best score first."""
    matches = sorted(
        # A score of 0 means no overlap at all (e.g. keyword-only search with no
        # matching terms), so those are padding, not results.
        (m for ms in per_namespace for m in ms if m["score"] > 0),
        key=lambda m: m["score"],
        reverse=True,
    )[:top_k]
    results = []
    for m in matches:
        md = m["metadata"] or {}
        results.append(
            SearchResult(
                chunk_id=m["id"],
                doc_id=md.get("doc_id", ""),
                title=md.get("title", ""),
                section=md.get("section", ""),
                document_type=md.get("document_type", ""),
                department=md.get("department", ""),
                access_level=md.get("access_level", ""),
                created_date=md.get("created_date", ""),
                source_path=md.get("source_path", ""),
                score=round(float(m["score"]), 4),
                text=md.get("text", ""),
            )
        )
    return results


# --- Pinecone calls --------------------------------------------------------

def _list_namespaces(index) -> list[str]:
    """Department namespaces, cached for a few minutes (they change only on ingest)."""
    global _namespaces
    now = time.monotonic()
    if _namespaces is None or now - _namespaces[0] > NAMESPACE_CACHE_SECONDS:
        with vector_store.pinecone_errors("list_namespaces"):
            names = sorted((index.describe_index_stats().namespaces or {}).keys())
        _namespaces = (now, names)
    return _namespaces[1]


def _matches_summary(matches: list[Any]) -> dict:
    return {"matches": [{"id": m["id"], "score": round(float(m["score"]), 4)} for m in matches]}


@traceable(
    name="pinecone_query",
    run_type="retriever",
    process_inputs=without("index", "dense", "sparse"),
    process_outputs=_matches_summary,
)
def _query_namespace(index, namespace: str, dense, sparse, top_k: int, flt: dict) -> list[Any]:
    with vector_store.pinecone_errors("query"):
        resp = index.query(
            namespace=namespace,
            vector=dense,
            sparse_vector=sparse,
            top_k=top_k,
            filter=flt,
            include_metadata=True,
        )
    return list(resp["matches"])


async def _search(role: Role, req: SearchRequest) -> list[SearchResult]:
    pc, index = await asyncio.to_thread(vector_store.get_client_and_index)
    namespaces = select_namespaces(await asyncio.to_thread(_list_namespaces, index), req.departments)
    if not namespaces:
        return []
    dense, sparse = await asyncio.to_thread(vector_store.embed, pc, [req.query], "query")
    dense_w, sparse_w = weight_vectors(dense[0], sparse[0], req.alpha)
    flt = build_filter(role, req)
    per_namespace = await asyncio.gather(
        *(
            asyncio.to_thread(_query_namespace, index, ns, dense_w, sparse_w, req.top_k, flt)
            for ns in namespaces
        )
    )
    return merge_matches(per_namespace, req.top_k)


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
    any Pinecone failure or when it takes longer than SEARCH_TIMEOUT_SECONDS."""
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
    """Hybrid (dense + keyword) search over the knowledge base. Results are limited
    to the access levels the caller's role may see."""
    return await search(user.role, body, langsmith_extra=request_metadata(user))
