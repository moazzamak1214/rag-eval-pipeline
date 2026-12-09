# Hallucinations in Language Models

A hallucination is output from a language model that is fluent and confident but false or not supported by any source. Examples include invented citations, wrong numbers and made-up facts about real people.
Hallucinations happen because language models are trained to produce plausible continuations of text, not to verify facts. They are more likely for rare topics, very recent events and questions that require precise numbers.
Mitigations include retrieval-augmented generation so answers are grounded in documents, instructing the model to say when it does not know, lowering the sampling temperature, and checking answers against their cited sources. Groundedness, or faithfulness, measures how much of an answer is supported by the provided context.
