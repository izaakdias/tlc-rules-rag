"""Experiments: retrieval comparison, evidence-gate calibration and end-to-end RAG evaluation."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tlcrag.chunking import Chunk, chunk_sections
from tlcrag.corpus import load_corpus
from tlcrag.evalset import EvalItem, load_evalset
from tlcrag.metrics import NLIFaithfulness, fact_recall, retrieval_metrics
from tlcrag.pipeline import PipelineConfig, RAGPipeline
from tlcrag.retrieval import BM25, Dense, Hybrid, Reranked, Retriever, rules_ranking

log = logging.getLogger(__name__)


@dataclass
class Paths:
    root: Path

    @property
    def sections(self) -> Path:
        return self.root / "data/processed/sections.jsonl"

    @property
    def evalset(self) -> Path:
        return self.root / "eval/questions.yaml"

    @property
    def cache(self) -> Path:
        return self.root / "data/cache"

    @property
    def results(self) -> Path:
        p = self.root / "results"
        p.mkdir(exist_ok=True)
        return p

    @property
    def model(self) -> Path:
        return self.root / "data/models/qwen2.5-3b-instruct-q4_k_m.gguf"


class Factory:
    """Builds retrievers once per chunking and reuses the expensive models."""

    def __init__(self, paths: Paths):
        self.paths = paths
        self.sections = load_corpus(paths.sections)
        self._chunks: dict[tuple, list[Chunk]] = {}
        self._cache: dict[str, Retriever] = {}

    def chunks(self, strategy: str = "paragraph", max_words: int = 200) -> list[Chunk]:
        key = (strategy, max_words)
        if key not in self._chunks:
            self._chunks[key] = chunk_sections(self.sections, strategy, max_words)
        return self._chunks[key]

    def retriever(self, name: str, strategy: str = "paragraph", max_words: int = 200) -> Retriever:
        key = f"{name}|{strategy}|{max_words}"
        if key in self._cache:
            return self._cache[key]
        chunks = self.chunks(strategy, max_words)
        if name == "bm25":
            r: Retriever = BM25(chunks)
        elif name == "dense":
            r = Dense(chunks, cache_dir=self.paths.cache)
        elif name == "hybrid":
            r = Hybrid(self.retriever("bm25", strategy, max_words), self.retriever("dense", strategy, max_words))
        elif name.endswith("+rerank"):
            r = Reranked(self.retriever(name.removesuffix("+rerank"), strategy, max_words))
        else:
            raise ValueError(name)
        self._cache[key] = r
        return r


RETRIEVAL_CONFIGS = [
    ("bm25", "paragraph", 200),
    ("dense", "paragraph", 200),
    ("hybrid", "paragraph", 200),
    ("dense+rerank", "paragraph", 200),
    ("hybrid+rerank", "paragraph", 200),
    # chunking ablation on the best pipeline
    ("hybrid+rerank", "fixed", 200),
    ("hybrid+rerank", "paragraph", 100),
    ("hybrid+rerank", "paragraph", 400),
]


def equivalent_rules(item: EvalItem, sections) -> set[str]:
    """Gold rules plus any other section whose text states every gold fact.

    The rule book repeats near-identical text across chapters (taxi, FHV, paratransit, commuter
    van). When a question does not say which license it is about, those sections answer it too.
    Reported separately as `recall@5_lenient`; the strict metric stays the headline.
    """
    from tlcrag.evalset import normalize

    out = set(item.gold_rules)
    facts = [normalize(f) for f in item.must_include]
    if facts and any(len(f) >= 4 for f in facts):
        out |= {s.rule_id for s in sections if all(f in normalize(s.text) for f in facts)}
    return out


def run_retrieval(paths: Paths) -> dict:
    f = Factory(paths)
    items = [i for i in load_evalset(paths.evalset) if i.answerable]
    lenient = {it.id: equivalent_rules(it, f.sections) for it in items}
    rows = []
    for name, strategy, words in RETRIEVAL_CONFIGS:
        r = f.retriever(name, strategy, words)
        r.search("warm up", 5)
        per_q, lat = [], []
        for it in items:
            t = time.perf_counter()
            hits = r.search(it.question, 30)
            lat.append((time.perf_counter() - t) * 1000)
            ranked = rules_ranking(hits)
            m = retrieval_metrics(ranked, set(it.gold_rules))
            m["recall@5_lenient"] = retrieval_metrics(ranked, lenient[it.id])["recall@5"]
            per_q.append(m)
        agg = {k: float(np.mean([m[k] for m in per_q])) for k in per_q[0]}
        row = {
            "retriever": name,
            "chunking": f"{strategy}-{words}",
            "n_chunks": len(f.chunks(strategy, words)),
            **agg,
            "latency_p50_ms": float(np.median(lat)),
        }
        log.info("%s", row)
        rows.append(row)
    out = {"n_questions": len(items), "rows": rows}
    (paths.results / "retrieval.json").write_text(json.dumps(out, indent=2))
    return out


def calibrate_gate(paths: Paths, retriever: str = "dense+rerank", folds: int = 5) -> dict:
    """Cross-validated threshold on the top reranker score for 'covered by the rules?'.

    The threshold is chosen on k-1 folds and scored on the held-out fold, so the reported
    accuracy is not tuned on the questions it is measured on.
    """
    f = Factory(paths)
    r = f.retriever(retriever)
    items = load_evalset(paths.evalset)
    scores = np.array([r.search(i.question, 1)[0].score for i in items])
    covered = np.array([i.answerable for i in items])
    rng = np.random.default_rng(7)
    fold = rng.permutation(len(items)) % folds
    candidates = np.unique(np.round(scores, 2))
    correct, chosen = np.zeros(len(items), bool), []
    for k in range(folds):
        tr, te = fold != k, fold == k
        acc = [np.mean((scores[tr] >= c) == covered[tr]) for c in candidates]
        thr = float(candidates[int(np.argmax(acc))])
        chosen.append(thr)
        correct[te] = (scores[te] >= thr) == covered[te]
    final = float(np.median(chosen))
    out = {
        "retriever": retriever,
        "cv_accuracy": float(correct.mean()),
        "fold_thresholds": chosen,
        "threshold": final,
        "answerable_scores": {
            "p10": float(np.percentile(scores[covered], 10)),
            "median": float(np.median(scores[covered])),
        },
        "unanswerable_scores": {
            "median": float(np.median(scores[~covered])),
            "p90": float(np.percentile(scores[~covered], 90)),
        },
    }
    (paths.results / "gate.json").write_text(json.dumps(out, indent=2))
    return out


E2E_CONFIGS = {
    "closed_book": {"retriever": None, "prompt": "v1"},
    "bm25": {"retriever": "bm25", "prompt": "v1"},
    "dense+rerank": {"retriever": "dense+rerank", "prompt": "v1"},
    "dense+rerank+gate": {"retriever": "dense+rerank", "gate": True, "prompt": "v1"},
    "dense+rerank+gate+prompt_v2": {"retriever": "dense+rerank", "gate": True, "prompt": "v2"},
}


def run_e2e(paths: Paths, configs: list[str], llm=None, limit: int | None = None) -> dict:
    from tlcrag.llm import LlamaCppLLM

    f = Factory(paths)
    items = load_evalset(paths.evalset)[: limit or None]
    llm = llm or LlamaCppLLM(paths.model)
    nli = NLIFaithfulness()
    gate = (
        json.loads((paths.results / "gate.json").read_text())["threshold"]
        if (paths.results / "gate.json").exists()
        else None
    )
    summary = {}
    for name in configs:
        spec = E2E_CONFIGS[name]
        retr = f.retriever(spec["retriever"]) if spec["retriever"] else None
        cfg = PipelineConfig(abstain_threshold=gate if spec.get("gate") else None, prompt=spec.get("prompt", "v1"))
        pipe = RAGPipeline(retr, llm, cfg)
        records = [_evaluate_item(pipe, it, nli) for it in items]
        with open(paths.results / f"e2e_{name.replace('+', '_')}.jsonl", "w") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
        summary[name] = aggregate(records)
        log.info("%s: %s", name, summary[name])
    out = {"model": llm.name, "n_questions": len(items), "gate_threshold": gate, "configs": summary}
    prev = paths.results / "e2e.json"
    if prev.exists() and limit is None:
        merged = json.loads(prev.read_text())
        merged["configs"].update(summary)
        merged.update({k: v for k, v in out.items() if k != "configs"})
        out = merged
    if limit is None:
        prev.write_text(json.dumps(out, indent=2))
    return out


def _evaluate_item(pipe: RAGPipeline, it: EvalItem, nli: NLIFaithfulness) -> dict:
    res = pipe.ask(it.question)
    hits = res.get("hits", [])
    cited = res.get("citations", [])
    rec = {
        "id": it.id,
        "type": it.type,
        "answerable": it.answerable,
        "question": it.question,
        "answer": res["answer"],
        "abstained": bool(res.get("abstained")),
        "citations": cited,
        "gold_rules": list(it.gold_rules),
        "retrieved_rules": rules_ranking(hits),
        "timings": res.get("timings", {}),
        "usage": res.get("usage", {}),
    }
    if it.answerable and not rec["abstained"]:
        rec["citation_hit"] = bool(set(cited) & set(it.gold_rules))
        rec["fact_recall"] = fact_recall(res["answer"], it.must_include)
        # evidence = the cited chunks (body only); fall back to everything retrieved
        evidence = [h.chunk.text for h in hits if h.chunk.rule_id in cited] or [h.chunk.text for h in hits]
        if evidence:
            rec["faithfulness"], _ = nli.score(res["answer"], evidence, it.question)
    return rec


def aggregate(records: list[dict]) -> dict:
    ans = [r for r in records if r["answerable"]]
    una = [r for r in records if not r["answerable"]]
    answered = [r for r in ans if not r["abstained"]]

    def mean(vals):
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(vals)) if vals else float("nan")

    total = [r["timings"].get("total_s", 0) for r in records]
    return {
        "answered_rate": len(answered) / max(len(ans), 1),
        "false_abstention": 1 - len(answered) / max(len(ans), 1),
        "abstention_accuracy": mean([float(r["abstained"]) for r in una]),
        # quality is measured over ALL answerable questions: an abstention scores 0, so abstaining is not free
        "fact_recall": mean([r.get("fact_recall", 0.0) if not r["abstained"] else 0.0 for r in ans]),
        "citation_hit": mean([float(r.get("citation_hit", False)) for r in ans]),
        "faithfulness_answered": mean([r.get("faithfulness") for r in answered]),
        "latency_p50_s": float(np.median(total)),
        "latency_p95_s": float(np.percentile(total, 95)),
        "completion_tokens_mean": mean([r["usage"].get("completion_tokens") for r in records if r["usage"]]),
    }
