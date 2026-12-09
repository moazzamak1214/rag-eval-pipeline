# rag-eval-pipeline

A retrieval-augmented question answering pipeline written from scratch in Python, with evaluation built in from the start: you measure the retriever and the generator separately.

* **Retrieval:** Okapi BM25, TF-IDF cosine similarity, and a hybrid retriever that combines them with reciprocal rank fusion. All three are implemented by hand, with no vector database or search library.
* **Generation:** every answer cites its sources as `[1]`, `[2]`, and the pipeline abstains when the documents don't contain the answer.
  * An offline extractive generator that cannot hallucinate, used as a baseline.
  * An `LLMGenerator` for any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, LM Studio).
* **Evaluation:**
  * Retrieval: recall@k, precision@k, MRR and nDCG@k.
  * Answers: groundedness, citation precision, token F1 against a reference, and abstention on questions the documents can't answer.
* **Zero runtime dependencies.** Requires Python 3.10+; pytest and ruff are needed only for development.

```
question ──► retriever (BM25 | TF-IDF | hybrid RRF) ──► top-k chunks ──► generator ──► answer with [n] citations
                                │                                              │
                     recall@k · MRR · nDCG@k                 groundedness · citation precision · F1 · abstention
```

## Quick start

```bash
git clone https://github.com/moazzamak1214/rag-eval-pipeline.git
cd rag-eval-pipeline
pip install -e ".[dev]"

ragkit ask --docs data/corpus "How can I stop the same patient appearing in both training and test data?"
```

```
A frequent cause is duplicate records: if the same row appears in both the training and test sets,
the model can memorise it and the test score is inflated. [1] The usual approach splits the data into
a training set, a validation set and a test set. [3]

[1] Data Leakage (data_leakage#0, score 0.033)
[2] Data Leakage (data_leakage#1, score 0.032)
[3] Cross-Validation and Data Splits (cross_validation#0, score 0.032)
```

To answer with an LLM instead of the extractive baseline:

```bash
export OPENAI_API_KEY=...
ragkit ask --docs data/corpus --llm gpt-4o-mini "What is position bias in LLM judges?"
ragkit ask --docs data/corpus --llm llama3.1@http://localhost:11434/v1 "What is nucleus sampling?"   # Ollama
```

## Evaluation

`data/` contains a small corpus of 12 ML and generative-AI explainer notes and 28 labelled questions.

* 25 questions can be answered from the corpus. Each is labelled with its relevant document(s) and a short reference answer, and many are paraphrased rather than copied from the text.
* 3 questions are deliberately out of scope (geography, astronomy, sport), to check that the system abstains instead of making something up.

```bash
ragkit eval --docs data/corpus --qa data/eval_questions.jsonl --k 3 --out results/
```

Measured output, also saved in [`examples/eval.md`](examples/eval.md):

| Retriever | recall@3 | precision@3 | MRR | nDCG@3 | groundedness | citation precision | answer F1 | answered (answerable) | abstained (unanswerable) |
|---|---|---|---|---|---|---|---|---|---|
| bm25   | 0.960 | 0.333 | 0.960 | 0.960 | 1.000 | 1.000 | 0.424 | 23/25 | 3/3 |
| tfidf  | 0.960 | 0.333 | 0.960 | 0.960 | 1.000 | 1.000 | 0.424 | 23/25 | 3/3 |
| hybrid | 0.960 | 0.333 | 0.960 | 0.960 | 1.000 | 1.000 | 0.424 | 23/25 | 3/3 |

### Reading the results

* **The three retrievers tie on this corpus.** The notes are short, topically distinct, and share a lot of vocabulary with the questions, so both sparse methods put the right document first for 24 of 25 questions. To tell retrievers apart you need a larger, noisier corpus. The eval harness is built so you can drop in your own documents and questions.
* **precision@3 is capped at about 0.33** because almost every question has exactly one relevant document. The ceiling is the labelling, not a retrieval failure.
* **The one retrieval miss shows the limit of lexical search.** *"How can you check whether an automated grader agrees with people?"* shares no content words with the passage it needs (*"LLM-as-a-judge … agreement with human ratings … Cohen's kappa"*). BM25 and TF-IDF cannot bridge that vocabulary gap. A dense embedding retriever could, and the `Retriever` interface makes one easy to add.
* **Groundedness is 1.0 by construction** for the extractive baseline, because it only copies cited source sentences. That makes it a sanity check for the metric itself. The interesting number comes from running `--llm`, where the same metric flags sentences that are not supported by their citations.
* **Answer F1 of about 0.42 is expected for extraction:** source sentences are longer and worded differently from the short reference answers.
* **Abstention:** all 3 out-of-scope questions are correctly refused. Two in-scope questions are also refused, the vocabulary-gap question above and one about DPO, where the term overlap was below the generator's threshold. That is the precision/coverage trade-off of a conservative baseline.

## How it works

| Module | What it does |
|---|---|
| [`text.py`](src/ragkit/text.py) | Tokeniser, stop words, a small Porter-style suffix stemmer, sentence splitter |
| [`documents.py`](src/ragkit/documents.py) | Loads `.md` and `.txt` files; sentence-aligned chunking with configurable size and sentence overlap |
| [`retrievers.py`](src/ragkit/retrievers.py) | BM25 (k1 = 1.5, b = 0.75, non-negative IDF), sublinear TF-IDF cosine, reciprocal rank fusion (k = 60) |
| [`generator.py`](src/ragkit/generator.py) | Extractive cited baseline; grounded prompt and OpenAI-compatible `LLMGenerator` |
| [`evaluation.py`](src/ragkit/evaluation.py) | Retrieval and answer metrics; per-question rows for error analysis |
| [`pipeline.py`](src/ragkit/pipeline.py) | `RAGPipeline.from_folder(...)` and `ask(...)` |
| [`cli.py`](src/ragkit/cli.py) | `ragkit ask` and `ragkit eval` |

### Metric definitions

* **recall@k:** share of a question's relevant documents that appear in the top-k distinct documents.
* **MRR:** 1 / rank of the first relevant document.
* **nDCG@k:** discounted cumulative gain with binary relevance, normalised by the ideal ranking.
* **groundedness:** share of answer sentences for which at least 60% of the content words appear in the chunks that sentence cites. A sentence with no valid citation counts as unsupported. This is a transparent lexical proxy for faithfulness. It is cheap and reproducible, but it cannot catch a paraphrase that changes the meaning; pair it with an LLM judge for that.
* **citation precision:** share of cited chunks that come from a relevant document.

### Use it as a library

```python
from ragkit import RAGPipeline
from ragkit.evaluation import evaluate, load_qa

pipe = RAGPipeline.from_folder("my_docs/", retriever="hybrid", k=4)
print(pipe.ask("What does the policy say about refunds?").text)

report = evaluate(pipe, load_qa("my_questions.jsonl"), k=4)
print(report.mean("recall@4"), report.mean("groundedness"))
```

Question file format (one JSON object per line; an empty `relevant_docs` marks an unanswerable question):

```json
{"id": "q01", "question": "What is overfitting?", "relevant_docs": ["overfitting"], "reference": "..."}
```

## Tests

```bash
pytest -q        # 24 tests, including a hand-computed BM25 score and an end-to-end run on the sample corpus
ruff check .
```

CI runs ruff and pytest on Python 3.10, 3.11 and 3.12.

## Roadmap

* Dense retriever (sentence-transformers) as an optional extra, added to the hybrid fusion
* LLM-judge faithfulness scoring alongside the lexical groundedness metric
* A larger benchmark (for example a BEIR subset) to separate the retrievers

## License

MIT
