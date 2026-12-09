"""Sparse retrievers implemented from scratch: BM25, TF-IDF cosine, and hybrid fusion."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass

from .documents import Chunk
from .text import tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(ABC):
    name = "retriever"

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> Retriever: ...

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


class BM25Retriever(Retriever):
    """Okapi BM25 (Robertson & Zaragoza, 2009) with the Lucene-style non-negative IDF."""

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> BM25Retriever:
        if not chunks:
            raise ValueError("cannot index an empty chunk list")
        self.chunks = list(chunks)
        self.term_freqs = [Counter(tokenize(c.text + " " + c.title)) for c in self.chunks]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = sum(self.lengths) / len(self.lengths) or 1.0
        n = len(self.chunks)
        doc_freq = Counter(term for tf in self.term_freqs for term in tf)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}
        return self

    def search(self, query: str, k: int = 5) -> list[Hit]:
        terms = tokenize(query)
        scores = []
        for i, tf in enumerate(self.term_freqs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
            score = 0.0
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    score += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            scores.append(score)
        return _top_k(self.chunks, scores, k)


class TfidfRetriever(Retriever):
    """Cosine similarity between sublinear TF-IDF vectors (smoothed IDF)."""

    name = "tfidf"

    def index(self, chunks: list[Chunk]) -> TfidfRetriever:
        if not chunks:
            raise ValueError("cannot index an empty chunk list")
        self.chunks = list(chunks)
        tfs = [Counter(tokenize(c.text + " " + c.title)) for c in self.chunks]
        n = len(self.chunks)
        doc_freq = Counter(term for tf in tfs for term in tf)
        self.idf = {t: math.log((1 + n) / (1 + df)) + 1 for t, df in doc_freq.items()}
        self.vectors = [self._weigh(tf) for tf in tfs]
        return self

    def _weigh(self, tf: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(f)) * self.idf.get(t, 0.0) for t, f in tf.items() if f > 0}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self._weigh(Counter(tokenize(query)))
        scores = [sum(w * vec.get(t, 0.0) for t, w in q.items()) for vec in self.vectors]
        return _top_k(self.chunks, scores, k)


class HybridRetriever(Retriever):
    """Reciprocal rank fusion of several retrievers (Cormack et al., 2009).

    score(chunk) = sum over retrievers of 1 / (rrf_k + rank). RRF only needs
    ranks, so retrievers with incomparable score scales combine cleanly.
    """

    name = "hybrid"

    def __init__(self, retrievers: list[Retriever] | None = None, rrf_k: int = 60, depth: int = 50):
        self.retrievers = retrievers or [BM25Retriever(), TfidfRetriever()]
        self.rrf_k, self.depth = rrf_k, depth

    def index(self, chunks: list[Chunk]) -> HybridRetriever:
        for r in self.retrievers:
            r.index(chunks)
        self.chunks = list(chunks)
        return self

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id = {c.id: c for c in self.chunks}
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, self.depth), start=1):
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1 / (self.rrf_k + rank)
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Hit(by_id[cid], score) for cid, score in ranked]


def _top_k(chunks: list[Chunk], scores: list[float], k: int) -> list[Hit]:
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].id))
    return [Hit(chunks[i], scores[i]) for i in order[:k] if scores[i] > 0]


RETRIEVERS = {"bm25": BM25Retriever, "tfidf": TfidfRetriever, "hybrid": HybridRetriever}


def build_retriever(name: str) -> Retriever:
    try:
        return RETRIEVERS[name]()
    except KeyError:
        raise ValueError(f"unknown retriever {name!r}; choose from {sorted(RETRIEVERS)}") from None
