"""Answer generation from retrieved chunks, always with numbered citations.

* ``ExtractiveGenerator`` works offline: it selects the source sentences that best
  cover the question and cites them. It cannot hallucinate new facts, which makes it
  a useful baseline for groundedness.
* ``LLMGenerator`` sends a grounded prompt to any OpenAI-compatible chat endpoint
  (OpenAI, Ollama, vLLM, LM Studio) using only the standard library.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

from .retrievers import Hit
from .text import split_sentences, tokenize

NO_ANSWER = "I could not find this in the provided documents."

SYSTEM_PROMPT = (
    "Answer the question using only the numbered sources. After every sentence, cite the "
    "source(s) it relies on like [1] or [2][3]. If the sources do not contain the answer, "
    f'reply exactly: "{NO_ANSWER}"'
)


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)

    @property
    def cited_numbers(self) -> list[int]:
        return sorted({int(n) for n in re.findall(r"\[(\d+)\]", self.text)})


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{i}] ({h.chunk.title}) {h.chunk.text}" for i, h in enumerate(hits, 1))
    return f"SOURCES:\n{sources}\n\nQUESTION: {question}\n\nANSWER:"


class ExtractiveGenerator:
    """Pick the highest-overlap sentences from the retrieved chunks and cite them."""

    def __init__(self, max_sentences: int = 2, min_overlap: float = 0.25, min_terms: int = 2):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap
        # Requiring two matching terms stops one generic word ("many", "model") from
        # pulling an unrelated sentence in for an out-of-scope question.
        self.min_terms = min_terms

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        q_terms = set(tokenize(question))
        if not q_terms or not hits:
            return Answer(question, NO_ANSWER, hits)
        needed = min(self.min_terms, len(q_terms))
        candidates = []
        for rank, hit in enumerate(hits, start=1):
            for position, sentence in enumerate(split_sentences(hit.chunk.text)):
                terms = set(tokenize(sentence))
                matched = len(q_terms & terms)
                if not terms or matched < needed:
                    continue
                overlap = matched / len(q_terms)
                # Prefer higher-ranked chunks and earlier sentences when overlap ties.
                candidates.append(
                    (overlap - 0.01 * rank - 0.001 * position, overlap, rank, sentence)
                )
        candidates.sort(key=lambda c: c[0], reverse=True)
        chosen, seen = [], set()
        for _, overlap, rank, sentence in candidates:
            if overlap < self.min_overlap or sentence in seen:
                continue
            seen.add(sentence)
            chosen.append(f"{sentence} [{rank}]")
            if len(chosen) == self.max_sentences:
                break
        return Answer(question, " ".join(chosen) if chosen else NO_ANSWER, hits)


class LLMGenerator:
    """Grounded generation through an OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout = timeout

    def generate(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(question, NO_ANSWER, hits)
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", json.dumps(payload).encode(), headers
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return Answer(question, body["choices"][0]["message"]["content"].strip(), hits)
