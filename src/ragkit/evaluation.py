"""Evaluation for both halves of a RAG system.

Retrieval (document level, binary relevance):
    recall@k, precision@k, MRR, nDCG@k

Generation:
    groundedness       - share of answer sentences supported by the chunks they cite
    citation_precision - share of cited chunks that come from a relevant document
    answer_f1          - token F1 against a reference answer (when one is given)
    abstained          - whether the system said it could not answer
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .generator import NO_ANSWER, Answer
from .text import tokenize


@dataclass(frozen=True)
class QAItem:
    id: str
    question: str
    relevant_docs: frozenset[str]
    reference: str = ""
    answerable: bool = True


def load_qa(path: str | Path) -> list[QAItem]:
    items = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "id" not in rec or "question" not in rec:
                raise ValueError(f"{path}:{lineno}: needs 'id' and 'question'")
            relevant = frozenset(rec.get("relevant_docs", []))
            items.append(
                QAItem(
                    id=rec["id"],
                    question=rec["question"],
                    relevant_docs=relevant,
                    reference=rec.get("reference", ""),
                    answerable=bool(relevant),
                )
            )
    return items


# ---------------------------------------------------------------- retrieval


def ranked_doc_ids(chunk_doc_ids: list[str]) -> list[str]:
    """Collapse a ranked chunk list to a ranked document list (first occurrence wins)."""
    seen, docs = set(), []
    for doc_id in chunk_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            docs.append(doc_id)
    return docs


def recall_at_k(ranked: list[str], relevant: set[str] | frozenset[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: list[str], relevant: set[str] | frozenset[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(ranked[:k]) & relevant) / k


def reciprocal_rank(ranked: list[str], relevant: set[str] | frozenset[str]) -> float:
    for i, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str] | frozenset[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# --------------------------------------------------------------- generation

_CITATION = re.compile(r"\[(\d+)\]")
# Split after ". " or after a citation "] ", but never *before* a citation, so that
# "Fact one. [1] Fact two. [2]" keeps each citation attached to its sentence.
_ANSWER_SENTENCE = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z0-9\"'(])")


def split_answer(text: str) -> list[str]:
    return [s.strip() for s in _ANSWER_SENTENCE.split(" ".join(text.split())) if s.strip()]


def groundedness(answer: Answer, threshold: float = 0.6) -> float:
    """Fraction of answer sentences whose content words are mostly found in the cited chunks.

    A sentence without a valid citation counts as unsupported. This is a lexical proxy
    for faithfulness: cheap and transparent, but it cannot detect paraphrased errors.
    """
    if answer.text.strip() == NO_ANSWER:
        return 1.0
    sentences = split_answer(answer.text)
    if not sentences:
        return 0.0
    supported = 0
    for sentence in sentences:
        cited = [int(n) for n in _CITATION.findall(sentence)]
        valid = [answer.hits[n - 1] for n in cited if 1 <= n <= len(answer.hits)]
        terms = set(tokenize(_CITATION.sub("", sentence)))
        if not valid or not terms:
            continue
        source_terms = set().union(*(set(tokenize(h.chunk.text)) for h in valid))
        if len(terms & source_terms) / len(terms) >= threshold:
            supported += 1
    return supported / len(sentences)


def citation_precision(answer: Answer, relevant: frozenset[str]) -> float | None:
    numbers = [n for n in answer.cited_numbers if 1 <= n <= len(answer.hits)]
    if not numbers:
        return None
    return sum(answer.hits[n - 1].chunk.doc_id in relevant for n in numbers) / len(numbers)


def token_f1(prediction: str, reference: str) -> float:
    pred = tokenize(_CITATION.sub("", prediction))
    ref = tokenize(reference)
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if not overlap:
        return 0.0
    p, r = overlap / len(pred), overlap / len(ref)
    return 2 * p * r / (p + r)


# ------------------------------------------------------------------ runner


@dataclass
class EvalReport:
    name: str
    k: int
    rows: list[dict] = field(default_factory=list)

    def mean(self, key: str) -> float | None:
        values = [r[key] for r in self.rows if r.get(key) is not None]
        return sum(values) / len(values) if values else None


def evaluate(pipeline, items: list[QAItem], k: int = 3, name: str = "") -> EvalReport:
    """Run every question through ``pipeline`` and score retrieval and generation."""
    report = EvalReport(name or pipeline.retriever.name, k)
    for item in items:
        # Retrieval is scored on a deeper chunk list (several chunks can share a document);
        # generation is scored on what the pipeline actually answers with.
        hits = pipeline.retrieve(item.question, k * 4)
        ranked = ranked_doc_ids([h.chunk.doc_id for h in hits])
        answer = pipeline.ask(item.question)
        abstained = answer.text.strip() == NO_ANSWER
        row = {"id": item.id, "answerable": item.answerable, "abstained": abstained}
        if item.answerable:
            row.update(
                {
                    f"recall@{k}": recall_at_k(ranked, item.relevant_docs, k),
                    f"precision@{k}": precision_at_k(ranked, item.relevant_docs, k),
                    "mrr": reciprocal_rank(ranked, item.relevant_docs),
                    f"ndcg@{k}": ndcg_at_k(ranked, item.relevant_docs, k),
                    "groundedness": groundedness(answer),
                    "citation_precision": citation_precision(answer, item.relevant_docs),
                    "answer_f1": token_f1(answer.text, item.reference) if item.reference else None,
                }
            )
        row["answer"] = answer.text
        report.rows.append(row)
    return report
