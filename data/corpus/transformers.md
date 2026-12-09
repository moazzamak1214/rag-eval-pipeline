# Transformers and Self-Attention

The transformer is a neural network architecture introduced in the 2017 paper Attention Is All You Need. It replaced recurrence with self-attention, which lets every token in a sequence look directly at every other token.
In self-attention, each token is projected into a query, a key and a value vector. Attention weights come from the scaled dot product of queries with keys, followed by a softmax, and the output is the weighted sum of the values. Multi-head attention runs several attention operations in parallel so the model can focus on different relationships at once.
Because attention itself ignores word order, transformers add positional encodings to the token embeddings. Large language models such as GPT-style models are decoder-only transformers trained to predict the next token.
