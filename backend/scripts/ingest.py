"""Load, chunk and upload the knowledge-base documents to Pinecone.

Usage (from backend/):
    python scripts/ingest.py              # create the index if needed, upsert, prune stale records
    python scripts/ingest.py --dry-run    # show what would be uploaded, no Pinecone calls
    python scripts/ingest.py --stats      # just print record counts per namespace

Safe to run again: records are keyed by stable chunk ids, so re-runs overwrite.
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
from app.vector_store import group_by_namespace, index_stats, ingest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="chunk only, no Pinecone calls")
    parser.add_argument("--stats", action="store_true", help="print record counts and exit")
    parser.add_argument("--no-prune", action="store_true", help="keep records that are no longer produced")
    args = parser.parse_args()

    try:
        if args.stats:
            print_stats()
            return 0

        docs = load_documents(config.DOCUMENTS_DIR)
        chunks = chunk_documents(docs)
        print(f"{len(docs)} documents -> {len(chunks)} chunks")

        if args.dry_run:
            for namespace, group in sorted(group_by_namespace(chunks).items()):
                print(f"  {namespace:<18} {len(group):>4} chunks")
            return 0

        print(f"Uploading to index '{config.PINECONE_INDEX_NAME}' (creates it on first run)...")
        start = time.perf_counter()
        report = ingest(chunks, prune=not args.no_prune)
        for namespace, counts in report.items():
            if counts["deleted"] == -1:
                print(f"  {namespace:<18} removed (no documents left)")
            else:
                print(f"  {namespace:<18} {counts['upserted']:>4} upserted, {counts['deleted']} stale deleted")
        print(f"Done in {time.perf_counter() - start:.1f}s.")
        print("Record counts can lag a few seconds behind; check with --stats.")
        return 0
    except VectorStoreUnavailableError as exc:
        print(f"Pinecone error: {exc.internal_detail}", file=sys.stderr)
        return 1


def print_stats() -> None:
    counts = index_stats()
    for namespace, n in counts.items():
        print(f"  {namespace:<18} {n:>4} records")
    print(f"  {'total':<18} {sum(counts.values()):>4} records")


if __name__ == "__main__":
    sys.exit(main())
