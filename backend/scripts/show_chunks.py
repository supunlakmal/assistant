"""Print how the documents are chunked.

Usage (from backend/):
    python scripts/show_chunks.py                 # summary of all documents
    python scripts/show_chunks.py INC-2026-017    # full chunks for some documents
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chunking import chunk_document, chunk_documents  # noqa: E402
from app.config import DOCUMENTS_DIR  # noqa: E402
from app.documents import load_documents  # noqa: E402


def main() -> None:
    docs = load_documents(DOCUMENTS_DIR)
    wanted = {a.upper() for a in sys.argv[1:]}

    if wanted:
        for doc in docs:
            if doc.doc_id in wanted:
                for c in chunk_document(doc):
                    print(f"=== {c.chunk_id}  ({c.word_count()} words)")
                    print(c.text)
                    print(f"--- metadata: {c.metadata}\n")
        missing = wanted - {d.doc_id for d in docs}
        if missing:
            print(f"Unknown doc_id(s): {', '.join(sorted(missing))}")
        return

    chunks = chunk_documents(docs)
    sizes = [c.word_count() for c in chunks]
    for doc in docs:
        ids = [c.chunk_id.split("#", 1)[1] for c in chunks if c.doc_id == doc.doc_id]
        print(f"{doc.doc_id:<14} {len(ids):>2} chunks  {', '.join(ids)}")
    print(
        f"\n{len(docs)} documents -> {len(chunks)} chunks; "
        f"words per chunk min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}"
    )


if __name__ == "__main__":
    main()
