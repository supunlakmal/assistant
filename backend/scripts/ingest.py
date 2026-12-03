"""Load, chunk, embed and store the knowledge-base documents in PostgreSQL (pgvector).

Usage (from backend/):
    python scripts/ingest.py              # create the table if needed, upsert, prune stale rows
    python scripts/ingest.py --dry-run    # show what would be stored, no database or model
    python scripts/ingest.py --stats      # just print row counts per department
    python scripts/ingest.py --if-empty   # ingest only if the table has no rows yet
                                          # (the Docker backend runs this on start)

Safe to run again: rows are keyed by stable chunk ids, so re-runs overwrite.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.chunking import chunk_documents  # noqa: E402
from app.documents import load_documents  # noqa: E402
from app.errors import VectorStoreUnavailableError  # noqa: E402
from app.vector_store import group_by_department, ingest, stats  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="chunk only, no database or model")
    parser.add_argument("--stats", action="store_true", help="print row counts and exit")
    parser.add_argument("--if-empty", action="store_true", help="skip if the table already has rows")
    parser.add_argument("--no-prune", action="store_true", help="keep rows that are no longer produced")
    args = parser.parse_args()

    try:
        if args.stats:
            print_stats()
            return 0

        docs = load_documents(config.DOCUMENTS_DIR)
        chunks = chunk_documents(docs)
        print(f"{len(docs)} documents -> {len(chunks)} chunks")

        if args.dry_run:
            for department, group in sorted(group_by_department(chunks).items()):
                print(f"  {department:<18} {len(group):>4} chunks")
            return 0

        if args.if_empty and sum(stats().values()) > 0:
            print("The knowledge base already has rows; skipping (run without --if-empty to refresh).")
            return 0

        print(f"Embedding with {config.EMBEDDING_MODEL} and storing in "
              f"{config.POSTGRES_HOST}:{config.POSTGRES_PORT}/{config.POSTGRES_DB}...")
        start = time.perf_counter()
        report = ingest(chunks, prune=not args.no_prune)
        for department, counts in report.items():
            print(f"  {department:<18} {counts['upserted']:>4} upserted, {counts['deleted']} stale deleted")
        print(f"Done in {time.perf_counter() - start:.1f}s.")
        return 0
    except VectorStoreUnavailableError as exc:
        print(f"Database error: {exc.internal_detail}", file=sys.stderr)
        print("Is the database running? Start it with: docker compose up -d db", file=sys.stderr)
        return 1


def print_stats() -> None:
    counts = stats()
    for department, n in counts.items():
        print(f"  {department:<18} {n:>4} rows")
    print(f"  {'total':<18} {sum(counts.values()):>4} rows")


if __name__ == "__main__":
    sys.exit(main())
