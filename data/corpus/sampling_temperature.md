# Sampling and Temperature

When a language model generates text, it produces a probability distribution over the next token. Decoding strategies decide which token to pick.
Greedy decoding always picks the most likely token, which is deterministic but can be repetitive. Temperature rescales the distribution before sampling: a low temperature such as 0.2 makes outputs focused and nearly deterministic, while a high temperature such as 1.2 makes them more random and diverse.
Top-k sampling restricts the choice to the k most likely tokens, and top-p, or nucleus, sampling restricts it to the smallest set of tokens whose cumulative probability exceeds p. For factual question answering and evaluation, a temperature of 0 is usually preferred so results are reproducible.
