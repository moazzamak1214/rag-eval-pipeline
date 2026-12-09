"""The retrieve-then-generate pipeline."""

from __future__ import annotations

from pathlib import Path

from .documents import chunk_documents, load_documents
from .generator import Answer, ExtractiveGenerator
from .retrievers import Retriever, build_retriever


class RAGPipeline:
    def __init__(self, retriever: Retriever, generator=None, k: int = 3, min_score: float = 0.0):
        self.retriever = retriever
        self.generator = generator or ExtractiveGenerator()
        self.k = k
        self.min_score = min_score

    @classmethod
    def from_folder(
        cls,
        folder: str | Path,
        retriever: str = "hybrid",
        generator=None,
        k: int = 3,
        max_words: int = 80,
        overlap_sentences: int = 1,
    ) -> RAGPipeline:
        chunks = chunk_documents(load_documents(folder), max_words, overlap_sentences)
        return cls(build_retriever(retriever).index(chunks), generator, k)

    def retrieve(self, question: str, k: int | None = None):
        hits = self.retriever.search(question, k or self.k)
        return [h for h in hits if h.score > self.min_score]

    def ask(self, question: str, k: int | None = None) -> Answer:
        hits = self.retrieve(question, k)
        return self.generator.generate(question, hits[: self.k])
