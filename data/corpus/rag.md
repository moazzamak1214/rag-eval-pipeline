# Retrieval-Augmented Generation

Retrieval-augmented generation (RAG) combines a retriever with a language model. For each question, the retriever finds relevant passages in an external knowledge base, and the language model writes an answer using those passages as context.
RAG lets a model use private or up-to-date documents without retraining, and it makes answers verifiable because each statement can cite its source passage.
A typical pipeline splits documents into chunks, indexes them with a sparse method such as BM25, a dense embedding model, or both, retrieves the top k chunks for each query, and builds a prompt that instructs the model to answer only from the retrieved sources. Hybrid retrieval often combines sparse and dense results with reciprocal rank fusion.
RAG systems should be evaluated in two parts: retrieval quality, for example recall at k, and answer quality, for example whether the answer is grounded in the retrieved text.
