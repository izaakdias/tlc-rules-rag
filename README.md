# tlc-rules-rag

**A fully local RAG assistant for the NYC Taxi & Limousine Commission rule book, and an evaluation
that measures what it actually gets right, without an LLM judge or any API key.**

586 rule sections (250k words, 20 chapters) · Qwen2.5-3B on a laptop via llama.cpp · LangGraph
pipeline with citations and abstention · 86-question hand-built eval set · every number reproducible
with `make all`.

```text
$ tlcrag ask "How much does it cost to replace a lost TLC driver license?"
$25 [§80-07(e)].

$ tlcrag ask "Which insurance company is cheapest for TLC drivers?"
I could not find this in the NYC TLC rules, so I can't answer it reliably.
```

![end-to-end results](results/figures/e2e.png)

## Results

**End to end** (86 questions: 72 answerable, 14 not covered by the rules)

| | Facts stated | Right rule cited | Faithfulness | Abstains when uncovered | False abstentions |
|---|---:|---:|---:|---:|---:|
| LLM only, no retrieval | 9% | 3% | – | 100% | 57% |
| BM25 RAG | 43% | 42% | 68% | 100% | 33% |
| Dense + cross-encoder rerank | **59%** | **56%** | **79%** | 93% | **28%** |
| … + calibrated evidence gate (served) | 58% | 54% | 79% | **100%** | 29% |

**Retrieval** (rule-level, 72 answerable questions)

| | Hit@1 | Recall@5 | MRR@10 | Latency |
|---|---:|---:|---:|---:|
| BM25 | 0.40 | 0.67 | 0.52 | 1 ms |
| Dense (bge-small) | 0.40 | 0.79 | 0.57 | 12 ms |
| Hybrid (RRF) | 0.46 | 0.79 | 0.61 | 14 ms |
| **Dense + rerank (MiniLM cross-encoder)** | **0.60** | **0.83** | **0.70** | 330 ms |
| Hybrid + rerank | 0.58 | 0.81 | 0.69 | 330 ms |

Chunking ablation, plus a lenient recall that accepts equivalent rules from other chapters:
[results/RESULTS.md](results/RESULTS.md).

### What the numbers say

1. **Retrieval is the whole game for a small model.** Closed-book, the 3B model states the right
   fact 9% of the time. With BM25 it reaches 43%; with reranked dense retrieval, 59%.
2. **The reranker is the biggest single win** (MRR 0.52 → 0.70). Hybrid search helps a first-stage
   retriever, but adds nothing once a cross-encoder reranks.
3. **The remaining failure is over-caution, not hallucination.** In 13 of the 20 false abstentions
   the right rule *was* in the context and the 3B model still said "not in the rules". Faithfulness
   of the answers it does give is 79%.
4. **A tempting fix made it worse.** A longer prompt telling the model to abstain less raised false
   abstentions from 29% to 40%. It is kept in the report as a rejected experiment.
5. **The evidence gate** (top reranker score below a 5-fold cross-validated threshold → abstain
   without calling the LLM) fixes the one out-of-scope question the model answered anyway.

### Can the metrics be trusted?

* **Gold facts are verified.** `tlcrag eval-check` fails if any `must_include` fact is missing from
  the text of its gold rule. It runs first in `make all` and reports 0 problems on the current set.
* **Faithfulness was validated by breaking answers.** Corrupting every number in 22 real answers
  ($84 → $175, three years → five years) dropped mean faithfulness from 89% to 34%. The corrupted
  copy scored lower in 64% of pairs, so NLI is only partly number-sensitive. That is why fact recall,
  an exact check on the numbers, is reported next to it.
* **The first NLI model was wrong, and it was replaced.** `nli-deberta-v3-xsmall` gave 0.05
  entailment to a near-verbatim paraphrase of the rule; DeBERTa-v3-base gives 0.98 ([ADR 0003](docs/decisions/0003-nli-model.md)).

## How it works

```text
question ──► retrieve (bge-small dense, top 30) ──► rerank (MiniLM cross-encoder, top 5)
                                     │
                       evidence gate: top score < threshold? ──yes──► abstain (no LLM call)
                                     │ no
                       Qwen2.5-3B (llama.cpp, Metal): answer ONLY from sources, cite [§80-06],
                       or reply NOT_IN_RULES
                                     │
                       verify citations: drop rule ids that were not in the context
```

* **Corpus.** The 20 rule-book PDFs from nyc.gov parsed into one record per rule section (`§80-06`),
  with chapter, title, page and a deep link to the PDF page. Chunks keep their citation header so a
  fragment like "(3) the fine is $500" still knows which rule it belongs to.
* **Pipeline.** A LangGraph state machine (`src/tlcrag/pipeline.py`) with retrieve → gate →
  generate → verify nodes.
* **Serving.** `make serve` exposes `POST /ask`, which returns the answer, citations with links to
  the exact PDF page, an abstention flag and timings. ~3.5 s per answer on an M1 Pro.

## The evaluation set

`eval/questions.yaml`: 86 questions written from the rule text and phrased the way a driver would
ask (not copied from the rules, so keyword overlap does not favour BM25). Each one has its gold
rule(s) and the facts the answer must state. It covers driver licensing, fees, conduct, refusals,
lost property, penalties and points, app-company minimum pay, congestion-zone cruising, e-hail and
adjudication. 14 questions are deliberately out of scope (speed limits, Uber's commission, London
cab licenses).

The questions were drafted with an AI assistant from the rule text, and every gold fact is
machine-checked against the rules. Review them before citing numbers from this project.

## Quickstart

Needs Python 3.11+ and ~3.5 GB of disk. Runs on Apple-silicon Macs with Metal; elsewhere llama.cpp uses the CPU.

```bash
make install      # venv; builds llama-cpp-python with Metal
make models       # Qwen2.5-3B GGUF + embedding, reranker and NLI models (~2.9 GB, one time)
make all          # download + parse rules, check eval set, retrieval, gate, end-to-end, report (~35 min)
make serve        # http://localhost:8000/docs
```

`make test` runs the fast suite (parsing, BM25, metrics, pipeline with a stub LLM, API contract,
eval-set integrity) with no model downloads. It is what CI runs.

## Limitations

* 86 questions is a small set: differences of a few points are noise, while the big effects
  (retrieval vs. none, rerank vs. BM25) are not.
* The gate threshold, the retriever choice and the prompt comparison were all decided on this same
  set. There is no separate test split, and a fresh set of questions would likely score lower.
* The rule book repeats similar rules across license types (taxi, FHV, paratransit, commuter van).
  Questions that do not say which license they mean are ambiguous, and so are some of the misses.
* A 3B model is conservative and sometimes paraphrases numbers. A 7B GGUF is a one-line swap, and
  the same evaluation measures what it buys.
* This is not legal advice. The rules change, so check the cited section at nyc.gov.

## Docs

[RESULTS.md](results/RESULTS.md) ·
[ADR 0001: fully local](docs/decisions/0001-fully-local.md) ·
[ADR 0002: evaluation without an LLM judge](docs/decisions/0002-evaluation-without-llm-judge.md) ·
[ADR 0003: choosing the NLI model](docs/decisions/0003-nli-model.md)

## License

MIT for the code. The TLC rules are public records of the City of New York.
