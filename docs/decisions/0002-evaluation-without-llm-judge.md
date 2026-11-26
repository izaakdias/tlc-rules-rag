# 0002: Evaluate without an LLM judge

**Status:** accepted

## Context
LLM-as-judge is the default for RAG evaluation, but it is noisy, favours fluent and long answers,
costs money per run, and here the only local judge would be the same 3B model grading itself.

## Decision
Every metric is deterministic or uses a small, task-specific model:

| Question | Metric | How |
|---|---|---|
| Did we fetch the right rule? | Hit@1, Recall@5, MRR, nDCG | rule-level gold labels |
| Is the answer correct? | fact recall | hand-written `must_include` facts, checked against the rule text by `eval-check` |
| Does it cite the right rule? | citation hit | parsed `[§80-06]` citations vs. gold rules |
| Is it grounded? | faithfulness | NLI entailment of each sentence by the cited chunks |
| Does it know when to stop? | abstention accuracy, false-abstention rate | 14 questions the rules do not cover |

The eval set's integrity is itself tested: every gold fact must appear in its gold rule, and the
faithfulness metric is validated by corrupting the numbers in real answers (`metric-check`).

## Consequences
* Fact recall is a substring match: "$84" passes, "84 dollars" does not. It is strict and may
  undercount correct paraphrases, never overcount.
* 86 questions is small. Differences of a few points between configurations are within noise;
  the report shows the large effects (retrieval vs. none, reranking vs. BM25).
