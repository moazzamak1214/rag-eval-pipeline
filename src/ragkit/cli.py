"""Command-line interface.

ragkit ask  --docs data/corpus "What is data leakage?"
ragkit eval --docs data/corpus --qa data/eval_questions.jsonl --k 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import evaluate, load_qa
from .generator import ExtractiveGenerator, LLMGenerator
from .pipeline import RAGPipeline
from .retrievers import RETRIEVERS


def _generator(args):
    if args.llm:
        model, _, url = args.llm.partition("@")
        return LLMGenerator(model, base_url=url or "https://api.openai.com/v1")
    return ExtractiveGenerator()


def cmd_ask(args) -> int:
    pipe = RAGPipeline.from_folder(args.docs, args.retriever, _generator(args), k=args.k)
    answer = pipe.ask(args.question)
    print(answer.text, "\n")
    for i, hit in enumerate(answer.hits, 1):
        print(f"[{i}] {hit.chunk.title} ({hit.chunk.id}, score {hit.score:.3f})")
    return 0


def _fmt(value) -> str:
    return "–" if value is None else f"{value:.3f}"


def cmd_eval(args) -> int:
    items = load_qa(args.qa)
    answerable = sum(i.answerable for i in items)
    k = args.k
    columns = [
        f"recall@{k}",
        f"precision@{k}",
        "mrr",
        f"ndcg@{k}",
        "groundedness",
        "citation_precision",
        "answer_f1",
    ]
    lines = [
        f"# RAG evaluation ({len(items)} questions, {answerable} answerable, k = {k})",
        "",
        "| Retriever | "
        + " | ".join(columns)
        + " | answered (answerable) | abstained (unanswerable) |",
        "|---" * (len(columns) + 3) + "|",
    ]
    all_rows = {}
    for name in args.retrievers:
        pipe = RAGPipeline.from_folder(args.docs, name, _generator(args), k=k)
        report = evaluate(pipe, items, k=k, name=name)
        answerable_rows = [r for r in report.rows if r["answerable"]]
        unanswerable = [r for r in report.rows if not r["answerable"]]
        answered = f"{sum(not r['abstained'] for r in answerable_rows)}/{len(answerable_rows)}"
        abstain = (
            f"{sum(r['abstained'] for r in unanswerable)}/{len(unanswerable)}"
            if unanswerable
            else "–"
        )
        cells = [_fmt(report.mean(c)) for c in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {answered} | {abstain} |")
        all_rows[name] = report.rows
    table = "\n".join(lines) + "\n"
    print(table)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval.md").write_text(table, encoding="utf-8")
        (out / "eval_rows.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
        print(f"Wrote {out / 'eval.md'} and eval_rows.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragkit", description="Retrieval-augmented QA with evaluation"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--docs", required=True, help="folder of .md/.txt documents")
    common.add_argument("--k", type=int, default=3, help="number of chunks to retrieve")
    common.add_argument("--llm", help="use an LLM: '<model>' or '<model>@<openai-compatible-url>'")

    ask = sub.add_parser("ask", parents=[common], help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--retriever", default="hybrid", choices=sorted(RETRIEVERS))
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", parents=[common], help="evaluate on a labelled question set")
    ev.add_argument("--qa", required=True, help="JSONL with id, question, relevant_docs, reference")
    ev.add_argument(
        "--retrievers", nargs="+", default=["bm25", "tfidf", "hybrid"], choices=sorted(RETRIEVERS)
    )
    ev.add_argument("--out", help="directory for eval.md and per-question rows")
    ev.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
