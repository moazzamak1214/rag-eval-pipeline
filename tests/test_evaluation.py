import math
from pathlib import Path

import pytest

from ragkit.cli import main
from ragkit.documents import Chunk
from ragkit.evaluation import (
    citation_precision,
    evaluate,
    groundedness,
    load_qa,
    ndcg_at_k,
    precision_at_k,
    ranked_doc_ids,
    recall_at_k,
    reciprocal_rank,
    split_answer,
)
from ragkit.generator import NO_ANSWER, Answer, ExtractiveGenerator
from ragkit.pipeline import RAGPipeline
from ragkit.retrievers import Hit

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"
QA = ROOT / "data" / "eval_questions.jsonl"


def _hit(doc_id: str, text: str) -> Hit:
    return Hit(Chunk(f"{doc_id}#0", doc_id, doc_id, text), 1.0)


def test_ranked_doc_ids_dedupes_in_order():
    assert ranked_doc_ids(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_retrieval_metrics():
    ranked = ["x", "a", "y", "b"]
    relevant = {"a", "b"}
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert reciprocal_rank(ranked, relevant) == 0.5
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(ranked, relevant, 4) == pytest.approx(expected)
    assert reciprocal_rank(["x"], relevant) == 0.0


def test_split_answer_keeps_citations_with_their_sentence():
    assert split_answer("Fact one. [1] Fact two [2]. Fact three. [1][2]") == [
        "Fact one. [1]",
        "Fact two [2].",
        "Fact three. [1][2]",
    ]


def test_groundedness_supported_unsupported_and_uncited():
    hits = [_hit("a", "Dropout randomly disables neurons during training.")]
    supported = Answer("q", "Dropout randomly disables neurons during training. [1]", hits)
    invented = Answer("q", "Dropout was invented on the moon in 1850. [1]", hits)
    uncited = Answer("q", "Dropout randomly disables neurons during training.", hits)
    bad_number = Answer("q", "Dropout randomly disables neurons. [7]", hits)
    assert groundedness(supported) == 1.0
    assert groundedness(invented) == 0.0
    assert groundedness(uncited) == 0.0
    assert groundedness(bad_number) == 0.0
    assert groundedness(Answer("q", NO_ANSWER, hits)) == 1.0


def test_citation_precision():
    hits = [_hit("good", "x"), _hit("bad", "y")]
    answer = Answer("q", "One. [1] Two. [2]", hits)
    assert citation_precision(answer, frozenset({"good"})) == 0.5
    assert citation_precision(Answer("q", "No cites.", hits), frozenset({"good"})) is None


def test_extractive_generator_cites_and_abstains():
    gen = ExtractiveGenerator()
    hits = [_hit("rag", "RAG retrieves passages. RAG answers are grounded in sources.")]
    answer = gen.generate("Why are RAG answers grounded?", hits)
    assert "[1]" in answer.text
    assert groundedness(answer) == 1.0
    assert gen.generate("How many moons does Jupiter have?", hits).text == NO_ANSWER


def test_load_qa_marks_unanswerable():
    items = load_qa(QA)
    assert len(items) == 28
    assert sum(not i.answerable for i in items) == 3


def test_end_to_end_evaluation_on_sample_corpus():
    pipe = RAGPipeline.from_folder(CORPUS, retriever="hybrid", k=3)
    report = evaluate(pipe, load_qa(QA), k=3)
    assert report.mean("recall@3") >= 0.9
    assert report.mean("groundedness") == pytest.approx(1.0)
    unanswerable = [r for r in report.rows if not r["answerable"]]
    assert all(r["abstained"] for r in unanswerable)


def test_cli_ask_and_eval(tmp_path, capsys):
    assert main(["ask", "--docs", str(CORPUS), "What is data leakage?"]) == 0
    assert "[1]" in capsys.readouterr().out
    out = tmp_path / "res"
    assert main(["eval", "--docs", str(CORPUS), "--qa", str(QA), "--out", str(out)]) == 0
    assert (out / "eval.md").read_text(encoding="utf-8").startswith("# RAG evaluation")
