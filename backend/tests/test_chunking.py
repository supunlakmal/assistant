from datetime import date

import pytest

from app.chunking import (
    DEFAULT_MAX_WORDS,
    chunk_document,
    chunk_documents,
    slugify,
    split_sections,
    split_text,
)
from app.config import DOCUMENTS_DIR
from app.documents import Document, load_documents


def make_doc(body: str, **overrides) -> Document:
    fields = dict(
        doc_id="TST-001",
        title="Test document",
        document_type="runbook",
        department="payments",
        access_level="internal",
        created_date=date(2026, 1, 1),
        body=body,
        source_path="runbooks/TST-001.md",
        extra={"service": "payment-switch"},
    )
    fields.update(overrides)
    return Document(**fields)


@pytest.fixture(scope="module")
def corpus():
    docs = load_documents(DOCUMENTS_DIR)
    return docs, chunk_documents(docs)


# --- sections -------------------------------------------------------------

def test_split_sections_uses_headings_and_drops_title():
    body = "# Big title\n\nIntro line.\n\n## Steps\n1. Do it.\n\n## Prevention\n- Alert."
    assert split_sections(body) == [
        ("Overview", "Intro line."),
        ("Steps", "1. Do it."),
        ("Prevention", "- Alert."),
    ]


def test_split_sections_skips_empty_overview():
    assert [name for name, _ in split_sections("# Title\n\n## Summary\nText")] == ["Summary"]


def test_slugify():
    assert slugify("Root cause") == "root-cause"
    assert slugify("Q&A / Notes!") == "q-a-notes"
    assert slugify("???") == "section"


# --- splitting long text --------------------------------------------------

def test_short_text_is_one_piece():
    assert split_text("one two three", max_words=10, overlap_words=2) == ["one two three"]


def test_long_text_splits_on_lines_with_overlap():
    lines = [f"line{i} a b c d" for i in range(10)]  # 5 words each
    pieces = split_text("\n".join(lines), max_words=15, overlap_words=5)
    assert len(pieces) > 1
    assert all(len(p.split()) <= 15 for p in pieces)
    # Each later piece starts with the last line of the previous one.
    for prev, nxt in zip(pieces, pieces[1:]):
        assert nxt.splitlines()[0] == prev.splitlines()[-1]
    # Nothing is lost.
    joined = "\n".join(pieces)
    assert all(line in joined for line in lines)


def test_single_very_long_line_is_split_by_words():
    pieces = split_text(" ".join(f"w{i}" for i in range(25)), max_words=10, overlap_words=0)
    assert [len(p.split()) for p in pieces] == [10, 10, 5]


def test_overlap_must_be_smaller_than_max():
    with pytest.raises(ValueError):
        split_text("a b c", max_words=5, overlap_words=5)


# --- chunks ---------------------------------------------------------------

def test_chunk_has_header_metadata_and_stable_id():
    doc = make_doc("# T\n\n## Root cause\nThe pool was too small.")
    [chunk] = chunk_document(doc)
    assert chunk.chunk_id == "TST-001#root-cause-0"
    assert chunk.text == "TST-001: Test document | Root cause\nThe pool was too small."
    assert chunk.metadata["section"] == "Root cause"
    assert chunk.metadata["chunk_index"] == 0
    assert chunk.metadata["access_level"] == "internal"
    assert chunk.metadata["created_date"] == "2026-01-01"
    assert chunk.metadata["service"] == "payment-switch"


def test_repeated_headings_get_unique_ids():
    doc = make_doc("## Notes\na\n\n## Notes\nb")
    assert [c.chunk_id for c in chunk_document(doc)] == ["TST-001#notes-0", "TST-001#notes-2-0"]


def test_long_section_respects_max_words_including_header():
    body = "## Steps\n" + "\n".join(f"{i}. do step number {i} carefully now" for i in range(60))
    chunks = chunk_document(make_doc(body), max_words=50, overlap_words=10)
    assert len(chunks) > 1
    assert all(c.word_count() <= 50 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


# --- the real corpus ------------------------------------------------------

def test_every_document_has_chunks(corpus):
    docs, chunks = corpus
    assert {c.doc_id for c in chunks} == {d.doc_id for d in docs}


def test_corpus_chunk_ids_are_unique(corpus):
    _, chunks = corpus
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_corpus_chunks_are_non_empty_and_within_limit(corpus):
    _, chunks = corpus
    for c in chunks:
        assert len(c.text.splitlines()) >= 2, c.chunk_id  # header + content
        assert c.word_count() <= DEFAULT_MAX_WORDS, c.chunk_id


def test_chunking_is_deterministic(corpus):
    docs, chunks = corpus
    assert [c.chunk_id for c in chunk_documents(docs)] == [c.chunk_id for c in chunks]


def test_root_cause_section_is_its_own_chunk(corpus):
    _, chunks = corpus
    [chunk] = [c for c in chunks if c.chunk_id == "INC-2026-017#root-cause-0"]
    assert "retries" in chunk.text
    assert chunk.metadata["severity"] == "SEV1"
