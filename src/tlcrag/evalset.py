"""Evaluation set loading and integrity checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from tlcrag.corpus import Section


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    type: str
    gold_rules: tuple[str, ...] = ()
    must_include: tuple[str, ...] = ()
    answerable: bool = True
    notes: str = field(default="", compare=False)


def load_evalset(path: Path) -> list[EvalItem]:
    raw = yaml.safe_load(Path(path).read_text())
    items = [
        EvalItem(
            id=r["id"],
            question=r["question"],
            type=r["type"],
            gold_rules=tuple(r.get("gold_rules", ())),
            must_include=tuple(r.get("must_include", ())),
            answerable=r.get("answerable", True),
        )
        for r in raw
    ]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in eval set")
    return items


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("–", "-")
    return re.sub(r"\s+", " ", text)


def check_evalset(items: list[EvalItem], sections: list[Section]) -> list[str]:
    """Every gold rule must exist and every must_include fact must appear in one of its gold rules."""
    by_id = {s.rule_id: s for s in sections}
    problems = []
    for it in items:
        if it.answerable and not it.gold_rules:
            problems.append(f"{it.id}: answerable but no gold rule")
        if not it.answerable and (it.gold_rules or it.must_include):
            problems.append(f"{it.id}: unanswerable items must not have gold rules or facts")
        missing = [r for r in it.gold_rules if r not in by_id]
        if missing:
            problems.append(f"{it.id}: unknown rule(s) {missing}")
            continue
        texts = [normalize(by_id[r].text) for r in it.gold_rules]
        for fact in it.must_include:
            if not any(normalize(fact) in t for t in texts):
                problems.append(f"{it.id}: fact {fact!r} not found in {list(it.gold_rules)}")
    return problems
