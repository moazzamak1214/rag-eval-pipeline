# LLM-as-a-Judge Evaluation

LLM-as-a-judge uses a strong language model to grade the outputs of other models, either by scoring a single answer against a rubric or by comparing two answers side by side. It scales far better than human evaluation.
LLM judges have known biases. Position bias means the judge tends to prefer whichever answer is shown first. Verbosity bias means longer answers are rated higher even when they are not better. Self-preference bias means a judge may favour outputs from its own model family.
Good practice is to run pairwise comparisons in both orders and only accept consistent verdicts, to give the judge a clear rubric, and to measure agreement with human ratings on a sample using a statistic such as Cohen's kappa before trusting the judge at scale.
