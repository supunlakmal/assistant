"""Split documents into chunks for the vector store.

Strategy:
- Split at `## ` headings, so each chunk is one meaningful section (Timeline,
  Root cause, Steps, ...). Text before the first heading becomes "Overview".
- A section longer than `max_words` is split again on line boundaries (list
  items stay whole), with about `overlap_words` of the previous piece repeated
  so a sentence cut at the boundary still has context.
- Each chunk's text starts with the document title and section name, so a chunk
  found on its own still says what it is about ("Restart the service" -> which?).
- Chunk ids are deterministic (`INC-2026-017#root-cause-0`), so re-ingesting
  overwrites the same records instead of creating duplicates.
- Each chunk carries the document's metadata plus the section, for filtering
  and source attribution.
"""
import re
from dataclasses import dataclass

from app.documents import Document

DEFAULT_MAX_WORDS = 200
DEFAULT_OVERLAP_WORDS = 30
OVERVIEW = "Overview"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    chunk_index: int  # position within its section
    text: str  # what gets embedded and indexed: header line + section content
    metadata: dict[str, str | int]

    def word_count(self) -> int:
        return len(self.text.split())


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def split_sections(body: str) -> list[tuple[str, str]]:
    """Return (section name, content) pairs. The `# ` title line is dropped
    because the title is already in the metadata and the chunk header."""
    sections: list[tuple[str, list[str]]] = [(OVERVIEW, [])]
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.startswith("# "):
            continue
        else:
            sections[-1][1].append(line)
    result = [(name, "\n".join(lines).strip()) for name, lines in sections]
    return [(name, content) for name, content in result if content]


def _split_long_line(line: str, max_words: int) -> list[str]:
    words = line.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def split_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Pack whole lines into pieces of at most `max_words` words. The last lines
    of each piece (up to `overlap_words`) are repeated at the start of the next."""
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    lines: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        lines.extend(_split_long_line(line, max_words) if len(line.split()) > max_words else [line])

    pieces: list[str] = []
    current: list[str] = []
    count = 0
    for line in lines:
        n = len(line.split())
        if current and count + n > max_words:
            pieces.append("\n".join(current))
            # Carry trailing lines as overlap, without exceeding the budget.
            carry: list[str] = []
            carried = 0
            for prev in reversed(current):
                w = len(prev.split())
                if carried + w > overlap_words or carried + w + n > max_words:
                    break
                carry.insert(0, prev)
                carried += w
            current, count = carry, carried
        current.append(line)
        count += n
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_document(
    doc: Document,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    used_slugs: dict[str, int] = {}
    for section, content in split_sections(doc.body):
        # Repeated headings in one document still get unique ids.
        slug = slugify(section)
        used_slugs[slug] = used_slugs.get(slug, 0) + 1
        if used_slugs[slug] > 1:
            slug = f"{slug}-{used_slugs[slug]}"

        header = f"{doc.doc_id}: {doc.title} | {section}"
        budget = max(max_words - len(header.split()), overlap_words + 1)
        for i, piece in enumerate(split_text(content, budget, overlap_words)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{slug}-{i}",
                    doc_id=doc.doc_id,
                    section=section,
                    chunk_index=i,
                    text=f"{header}\n{piece}",
                    metadata={**doc.metadata(), "section": section, "chunk_index": i},
                )
            )
    return chunks


def chunk_documents(
    docs: list[Document],
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    return [c for doc in docs for c in chunk_document(doc, max_words, overlap_words)]
