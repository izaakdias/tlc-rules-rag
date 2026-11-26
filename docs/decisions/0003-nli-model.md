# 0003: DeBERTa-v3-base NLI for faithfulness, with short question-prefixed premises

**Status:** accepted

## What happened
The first faithfulness metric used `cross-encoder/nli-deberta-v3-xsmall` over 120-word windows of
the cited chunk. On the first smoke test it scored 0.0 for answers that were near-verbatim copies of
the rule. Probing it directly:

| Premise | Hypothesis | xsmall | base |
|---|---|---:|---:|
| §80-04(g) drug-test paragraph (with header, 120 words) | "all new applicants ... tested for drugs at their own expense" | 0.05 | 0.98 |
| §80-07 fees | "The fee ... is $84 per year" (true) | – | 0.997 |
| §80-07 fees | "... costs $200 per year" (false) | 0.007 | 0.008 |

## Decision
* `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` in float32.
* 60-word windows with 30-word stride (NLI models are trained on short premises).
* Each premise is prefixed with the user's question, since answers legitimately restate it
  ("your New Jersey license...") and the rule text never mentions New Jersey.

## Validation
`tlcrag metric-check` corrupts every number in real answers and re-scores them; the results are in
`results/RESULTS.md`.
