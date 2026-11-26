"""Evaluation metrics. All local and deterministic: no LLM-as-judge.

Retrieval (answerable questions, rule level)
    hit@1, recall@5, MRR@10, nDCG@10 with binary relevance on the gold rules
Answers
    abstention accuracy on unanswerable questions, false-abstention rate on answerable ones
    citation hit      the answer cites at least one gold rule
    fact recall       share of `must_include` facts present in the answer
    faithfulness      share of answer sentences entailed (NLI) by the cited source text
"""

from __future__ import annotations

import math
import re

import numpy as np

from tlcrag.evalset import normalize


def retrieval_metrics(ranked_rules: list[str], gold: set[str]) -> dict[str, float]:
    rel = [1.0 if r in gold else 0.0 for r in ranked_rules[:10]]
    first = next((i for i, r in enumerate(rel) if r), None)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    return {
        "hit@1": float(bool(rel[:1] and rel[0])),
        "recall@5": float(any(rel[:5])),
        "mrr@10": 0.0 if first is None else 1.0 / (first + 1),
        "ndcg@10": dcg / ideal if ideal else 0.0,
    }


def fact_recall(answer: str, facts: tuple[str, ...]) -> float:
    if not facts:
        return float("nan")
    a = normalize(answer)
    return sum(normalize(f) in a for f in facts) / len(facts)


SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
BRACKETS = re.compile(r"\[[^\]]*\]")


def split_sentences(answer: str) -> list[str]:
    text = BRACKETS.sub("", answer).strip()
    return [s.strip() for s in SENTENCE.split(text) if len(s.strip().split()) >= 3]


class NLIFaithfulness:
    """Sentence-level entailment of the answer by its evidence, with a small local NLI cross-encoder.

    The evidence is split into ~60-word windows: NLI models are trained on short premises and
    lose accuracy on long ones. Each premise is prefixed with the user's question, because answers
    legitimately restate it ("your New Jersey license..."). A sentence counts as supported if any
    window entails it with probability > `threshold`.

    Model choice: `cross-encoder/nli-deberta-v3-xsmall` was tried first and scored 0.05 entailment
    on a verbatim paraphrase of the rule, so it was replaced (see docs/decisions/0003).
    """

    def __init__(self, model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", threshold: float = 0.5):
        import torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", model_kwargs={"dtype": torch.float32})
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = labels["entailment"]
        self.threshold = threshold

    @staticmethod
    def _windows(text: str, size: int = 60, stride: int = 30) -> list[str]:
        w = text.split()
        return [" ".join(w[i : i + size]) for i in range(0, max(1, len(w) - size + stride), stride)] or [text]

    def score(self, answer: str, evidence: list[str], question: str = "") -> tuple[float, list[float]]:
        sents = split_sentences(answer)
        if not sents or not evidence:
            return float("nan"), []
        prefix = f"Question: {question}\n" if question else ""
        premises = [prefix + win for e in evidence for win in self._windows(e)]
        pairs = [(p, s) for s in sents for p in premises]
        logits = np.asarray(self.model.predict(pairs, show_progress_bar=False, batch_size=64))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        ent = probs[:, self.entail_idx].reshape(len(sents), len(premises)).max(axis=1)
        return float(np.mean(ent > self.threshold)), ent.tolist()
