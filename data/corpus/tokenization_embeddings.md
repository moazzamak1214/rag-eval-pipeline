# Tokenisation and Embeddings

Language models do not read characters or whole words directly. Text is first split into tokens by a tokeniser. Subword methods such as byte-pair encoding (BPE) and WordPiece break rare words into frequent pieces, which keeps the vocabulary small while still covering any word.
Each token is mapped to an embedding, a dense vector of numbers learned during training. Tokens with similar meanings end up with similar vectors.
Sentence embeddings represent a whole passage as one vector. They power semantic search: a query and the documents are embedded, and the documents with the highest cosine similarity to the query are returned. Dense retrieval of this kind can match paraphrases that share no words, which sparse methods such as BM25 cannot do.
