"""Loading documents and splitting them into overlapping, sentence-aligned chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .text import split_sentences


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc_id>#<n>"
    doc_id: str
    title: str
    text: str


def load_documents(folder: str | Path) -> list[Document]:
    """Load every ``.md`` and ``.txt`` file in ``folder``.

    The document id is the file stem. The title is the first Markdown heading,
    or the file stem when there is none.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"document folder not found: {folder}")
    docs = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = path.stem
        if lines and lines[0].startswith("#"):
            title = lines[0].lstrip("#").strip()
            raw = "\n".join(lines[1:]).strip()
        docs.append(Document(id=path.stem, title=title, text=raw))
    if not docs:
        raise ValueError(f"no .md or .txt documents in {folder}")
    return docs


def chunk_document(doc: Document, max_words: int = 80, overlap_sentences: int = 1) -> list[Chunk]:
    """Greedy sentence packing: fill a chunk up to ``max_words``, then start the next
    chunk with the last ``overlap_sentences`` sentences so context is not cut mid-idea.
    A single sentence longer than ``max_words`` becomes its own chunk.
    """
    if max_words < 1:
        raise ValueError("max_words must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative")
    sentences = split_sentences(doc.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    count = 0
    i = 0
    while i < len(sentences):
        words = len(sentences[i].split())
        if current and count + words > max_words:
            chunks.append(_make_chunk(doc, len(chunks), current))
            keep = current[-overlap_sentences:] if overlap_sentences else []
            # Guarantee progress: the overlap must be shorter than the chunk just emitted.
            if len(keep) >= len(current):
                keep = []
            current = list(keep)
            count = sum(len(s.split()) for s in current)
            continue
        current.append(sentences[i])
        count += words
        i += 1
    if current:
        chunks.append(_make_chunk(doc, len(chunks), current))
    return chunks


def _make_chunk(doc: Document, n: int, sentences: list[str]) -> Chunk:
    return Chunk(id=f"{doc.id}#{n}", doc_id=doc.id, title=doc.title, text=" ".join(sentences))


def chunk_documents(
    docs: list[Document], max_words: int = 80, overlap_sentences: int = 1
) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_words, overlap_sentences)]
