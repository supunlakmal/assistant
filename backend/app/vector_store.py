"""PostgreSQL + pgvector vector store: schema, local embeddings and ingestion.

One table, `chunks`, holds every chunk with two searchable representations:
- `embedding`  vector(EMBEDDING_DIMENSION): the meaning of the text, made by a
               local embedding model (fastembed, default BAAI/bge-small-en-v1.5,
               384 numbers). It runs on this machine: documents never leave it.
- `tsv`        tsvector: the words of the document id and the text, for PostgreSQL
               full-text search (keywords, e.g. "INC-2026-011" or "connection
               pool"). The id gets the highest weight (A), so asking about a
               document by its id finds that document's chunks first. Postgres
               builds it itself (a generated column), so it is always in sync.

Indexes: HNSW on `embedding` (fast approximate nearest-neighbour search, cosine
distance), GIN on `tsv` (fast keyword lookup), and B-tree on the columns that
search filters on (access_level, department, document_type, created_date).

Metadata is stored as real columns, so filters are plain SQL (`WHERE
access_level = ANY(...)`). Extra document fields (severity, service, ...) go in a
JSONB column.

Every database failure is raised as VectorStoreUnavailableError: the details go
to the log, and API users get a safe 503.

Design patterns:
- Repository: the rest of the app reads and writes chunks only through this
  module and app/search.py, never with its own SQL.
- Upsert by stable id (`ON CONFLICT ... DO UPDATE`): re-running ingest
  overwrites instead of duplicating.
- Connection pool: connections are opened once and reused by requests.
- Cached singleton: the embedding model is loaded once (`@lru_cache`).
"""
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from langsmith import traceable
from psycopg.types.json import Jsonb

from app import config
from app.chunking import Chunk
from app.errors import VectorStoreUnavailableError

log = logging.getLogger(__name__)

EMBED_BATCH = 64

# Columns that are stored as real columns; every other metadata field goes in `extra`.
COLUMNS = ("doc_id", "title", "section", "document_type", "department", "access_level",
           "created_date", "source_path")


def schema_sql(dimension: int) -> list[str]:
    """CREATE statements for the extension, table and indexes (safe to run again)."""
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id      text PRIMARY KEY,
            doc_id        text NOT NULL,
            title         text NOT NULL,
            section       text NOT NULL,
            document_type text NOT NULL,
            department    text NOT NULL,
            access_level  text NOT NULL,
            created_date  date NOT NULL,
            source_path   text NOT NULL,
            extra         jsonb NOT NULL DEFAULT '{{}}',
            text          text NOT NULL,
            embedding     vector({dimension}) NOT NULL,
            tsv           tsvector GENERATED ALWAYS AS (
                              setweight(to_tsvector('english', doc_id), 'A')
                              || to_tsvector('english', text)) STORED
        )""",
        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)",
        "CREATE INDEX IF NOT EXISTS chunks_access_level ON chunks (access_level)",
        "CREATE INDEX IF NOT EXISTS chunks_department ON chunks (department)",
        "CREATE INDEX IF NOT EXISTS chunks_document_type ON chunks (document_type)",
        "CREATE INDEX IF NOT EXISTS chunks_created_date ON chunks (created_date)",
    ]


@contextmanager
def db_errors(action: str) -> Iterator[None]:
    """Turn any database, pool or embedding failure into VectorStoreUnavailableError."""
    try:
        yield
    except VectorStoreUnavailableError:
        raise
    except Exception as exc:  # driver, pool and network errors have no common base
        log.error("vector_store_error", extra={"action": action, "error": repr(exc)})
        raise VectorStoreUnavailableError(f"{action}: {exc!r}") from exc


# --- connections ------------------------------------------------------------

def _conninfo() -> str:
    from psycopg.conninfo import make_conninfo

    return make_conninfo(
        host=config.POSTGRES_HOST, port=config.POSTGRES_PORT, dbname=config.POSTGRES_DB,
        user=config.POSTGRES_USER, password=config.POSTGRES_PASSWORD,
        connect_timeout=int(config.POSTGRES_CONNECT_TIMEOUT),
    )


def _configure(conn) -> None:
    """Called for every new pooled connection: teach psycopg the `vector` type.
    The extension must exist first; on a fresh database it is created here."""
    from pgvector.psycopg import register_vector

    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.commit()  # leave the connection idle, as the pool requires


_pool = None


def get_pool():
    """The shared connection pool, opened on first use (the API starts without a database)."""
    global _pool
    if _pool is None:
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        with db_errors("open_pool"):
            pool = ConnectionPool(
                _conninfo(), min_size=1, max_size=config.POSTGRES_POOL_SIZE,
                kwargs={"row_factory": dict_row}, configure=_configure, open=False,
            )
            pool.open(wait=True, timeout=config.POSTGRES_CONNECT_TIMEOUT)
        _pool = pool
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def connection(action: str) -> Iterator[Any]:
    """A pooled connection inside a transaction (committed on success)."""
    with db_errors(action):
        with get_pool().connection(timeout=config.POSTGRES_CONNECT_TIMEOUT) as conn:
            yield conn


# --- embeddings ---------------------------------------------------------------

@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding  # imported lazily: loading the model takes a moment

    return TextEmbedding(config.EMBEDDING_MODEL, cache_dir=config.EMBEDDING_CACHE_DIR)


def _batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _embedding_summary(vectors: list) -> dict:
    return {"count": len(vectors), "dimension": len(vectors[0]) if vectors else 0}


@traceable(name="embed", run_type="embedding", process_outputs=_embedding_summary)
def embed(texts: Sequence[str], input_type: str) -> list[list[float]]:
    """Embeddings for `texts`. input_type is "passage" when indexing and "query" when
    searching: the model adds a different instruction for each, which improves matching."""
    model = _model()
    vectors: list[list[float]] = []
    with db_errors("embed"):
        for batch in _batches(list(texts), EMBED_BATCH):
            out = model.query_embed(list(batch)) if input_type == "query" else model.passage_embed(list(batch))
            vectors.extend([float(x) for x in v] for v in out)
    return vectors


# --- ingestion --------------------------------------------------------------------

def build_row(chunk: Chunk, embedding: list[float]) -> dict:
    """The table row for one chunk (pure function, unit-tested)."""
    md = chunk.metadata
    row = {col: str(md[col]) for col in COLUMNS}
    row["extra"] = {k: v for k, v in md.items() if k not in COLUMNS}
    row["chunk_id"] = chunk.chunk_id
    row["text"] = chunk.text
    row["embedding"] = embedding
    return row


def group_by_department(chunks: Sequence[Chunk]) -> dict[str, list[Chunk]]:
    groups: dict[str, list[Chunk]] = {}
    for c in chunks:
        groups.setdefault(str(c.metadata["department"]), []).append(c)
    return groups


UPSERT_SQL = """
    INSERT INTO chunks (chunk_id, doc_id, title, section, document_type, department,
                        access_level, created_date, source_path, extra, text, embedding)
    VALUES (%(chunk_id)s, %(doc_id)s, %(title)s, %(section)s, %(document_type)s, %(department)s,
            %(access_level)s, %(created_date)s, %(source_path)s, %(extra)s, %(text)s, %(embedding)s)
    ON CONFLICT (chunk_id) DO UPDATE SET
        doc_id = EXCLUDED.doc_id, title = EXCLUDED.title, section = EXCLUDED.section,
        document_type = EXCLUDED.document_type, department = EXCLUDED.department,
        access_level = EXCLUDED.access_level, created_date = EXCLUDED.created_date,
        source_path = EXCLUDED.source_path, extra = EXCLUDED.extra, text = EXCLUDED.text,
        embedding = EXCLUDED.embedding
"""


def ensure_schema() -> None:
    with connection("ensure_schema") as conn:
        for statement in schema_sql(config.EMBEDDING_DIMENSION):
            conn.execute(statement)


def ingest(chunks: Sequence[Chunk], prune: bool = True) -> dict[str, dict[str, int]]:
    """Embed and upsert all chunks in one transaction.

    Upserting by stable chunk id makes re-runs overwrite, not duplicate. With
    `prune`, rows whose ids are no longer produced (a section was renamed or a
    document deleted) are removed. If anything fails, the transaction is rolled
    back, so search never sees a half-finished ingest.
    Returns per-department counts: {"payments": {"upserted": 40, "deleted": 0}, ...}.
    """
    import numpy as np

    ensure_schema()
    embeddings = embed([c.text for c in chunks], "passage")
    rows = [build_row(c, e) for c, e in zip(chunks, embeddings)]
    report = {dept: {"upserted": len(group), "deleted": 0}
              for dept, group in sorted(group_by_department(chunks).items())}

    with connection("ingest") as conn:
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, [
                {**r, "extra": Jsonb(r["extra"]), "embedding": np.array(r["embedding"], dtype=np.float32)}
                for r in rows
            ])
            if prune:
                cur.execute(
                    "DELETE FROM chunks WHERE NOT (chunk_id = ANY(%(keep)s)) RETURNING department",
                    {"keep": [r["chunk_id"] for r in rows]},
                )
                for deleted in cur.fetchall():
                    counts = report.setdefault(deleted["department"], {"upserted": 0, "deleted": 0})
                    counts["deleted"] += 1
    for dept, counts in report.items():
        log.info("ingest_department", extra={"department": dept, **counts})
    return report


def stats() -> dict[str, int]:
    """Row count per department (empty if the table does not exist yet)."""
    with connection("stats") as conn:
        exists = conn.execute("SELECT to_regclass('chunks') IS NOT NULL AS ok").fetchone()["ok"]
        if not exists:
            return {}
        rows = conn.execute(
            "SELECT department, count(*) AS n FROM chunks GROUP BY department ORDER BY department"
        ).fetchall()
    return {r["department"]: r["n"] for r in rows}
