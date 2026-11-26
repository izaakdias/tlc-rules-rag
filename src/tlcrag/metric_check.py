"""Does the faithfulness metric actually catch wrong answers?

Take real answers from the best configuration, corrupt every number in them (fees, days, points),
and score both versions against the same evidence. A useful metric must drop sharply on the
corrupted copies. This guards against a metric that rubber-stamps fluent text.
"""

from __future__ import annotations

import json
import re

import numpy as np

from tlcrag.experiments import Factory, Paths
from tlcrag.metrics import NLIFaithfulness

NUMBER = re.compile(r"(?<![§\d-])(\$?)(\d+(?:,\d{3})*(?:\.\d+)?)")
WORDS = {"three": "five", "six": "nine", "thirty": "sixty", "two": "four", "four": "seven", "ten": "twelve"}


def corrupt(answer: str) -> str | None:
    def bump(m: re.Match) -> str:
        raw = m.group(2).replace(",", "")
        value = float(raw)
        new = value * 2 + 7 if value < 1000 else value * 3
        txt = f"{new:,.3f}" if "." in raw else f"{int(new):,}"
        return m.group(1) + txt

    # citations like [§80-06] are not numbers to corrupt
    body = re.sub(r"\[§[^\]]+\]", "", answer)
    out = NUMBER.sub(bump, body)
    for w, r in WORDS.items():
        out = re.sub(rf"\b{w}\b", r, out, flags=re.I)
    return out if out != body else None


def run_metric_check(paths: Paths, run_file: str = "e2e_dense_rerank.jsonl") -> dict:
    with open(paths.results / run_file) as fh:
        records = [json.loads(line) for line in fh]
    f = Factory(paths)
    by_rule: dict[str, list[str]] = {}
    for c in f.chunks():
        by_rule.setdefault(c.rule_id, []).append(c.text)
    nli = NLIFaithfulness()
    rows = []
    for r in records:
        if not r["answerable"] or r["abstained"] or not r["citations"]:
            continue
        bad = corrupt(r["answer"])
        if bad is None:
            continue
        evidence = [t for rule in r["citations"] for t in by_rule.get(rule, [])]
        orig, _ = nli.score(r["answer"], evidence, r["question"])
        corr, _ = nli.score(bad, evidence, r["question"])
        rows.append(
            {"id": r["id"], "original": orig, "corrupted": corr, "answer": r["answer"], "corrupted_answer": bad}
        )
    o = np.array([x["original"] for x in rows])
    c = np.array([x["corrupted"] for x in rows])
    out = {
        "n_pairs": len(rows),
        "faithfulness_original": float(np.nanmean(o)),
        "faithfulness_corrupted": float(np.nanmean(c)),
        "caught_rate": float(np.mean(c < o)),  # corrupted copy scored lower than the original
        "examples": rows[:5],
    }
    (paths.results / "metric_check.json").write_text(json.dumps(out, indent=2))
    return out
