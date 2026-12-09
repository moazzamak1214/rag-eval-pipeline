# RAG evaluation (28 questions, 25 answerable, k = 3)

| Retriever | recall@3 | precision@3 | mrr | ndcg@3 | groundedness | citation_precision | answer_f1 | answered (answerable) | abstained (unanswerable) |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.960 | 0.333 | 0.960 | 0.960 | 1.000 | 1.000 | 0.424 | 23/25 | 3/3 |
| tfidf | 0.960 | 0.333 | 0.960 | 0.960 | 1.000 | 1.000 | 0.424 | 23/25 | 3/3 |
| hybrid | 0.960 | 0.333 | 0.960 | 0.960 | 1.000 | 1.000 | 0.424 | 23/25 | 3/3 |
