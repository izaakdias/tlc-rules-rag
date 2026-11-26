"""`tlcrag <command>`: build the corpus, check the eval set, run experiments, ask questions."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tlcrag")
    p.add_argument("--root", default=os.environ.get("TLCRAG_ROOT", "."))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download the 20 rule-book chapters from nyc.gov")
    sub.add_parser("build", help="parse PDFs into rule sections")
    sub.add_parser("eval-check", help="verify every gold fact exists in its gold rule")
    sub.add_parser("retrieval", help="compare retrievers and chunking (no LLM)")
    sub.add_parser("calibrate-gate", help="cross-validated evidence-gate threshold")
    e2e = sub.add_parser("e2e", help="end-to-end answers with the local LLM")
    e2e.add_argument("--configs", nargs="+", default=["closed_book", "bm25", "dense+rerank", "dense+rerank+gate"])
    e2e.add_argument("--limit", type=int, default=None)
    sub.add_parser("metric-check", help="does faithfulness catch corrupted answers?")
    sub.add_parser("report", help="write results/README tables and figures")
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "sentence_transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root = Path(args.root)

    from tlcrag.experiments import Paths

    paths = Paths(root)
    if args.cmd == "download":
        from tlcrag.download import download_rules

        print(download_rules(root / "data/raw"))
    elif args.cmd == "build":
        from tlcrag.corpus import build_corpus

        s = build_corpus(root / "data/raw", paths.sections)
        print(f"{len(s)} sections, {sum(len(x.text.split()) for x in s):,} words")
    elif args.cmd == "eval-check":
        from tlcrag.corpus import load_corpus
        from tlcrag.evalset import check_evalset, load_evalset

        items = load_evalset(paths.evalset)
        problems = check_evalset(items, load_corpus(paths.sections))
        print(f"{len(items)} items, {sum(i.answerable for i in items)} answerable, {len(problems)} problems")
        for pr in problems:
            print("  -", pr)
        raise SystemExit(1 if problems else 0)
    elif args.cmd == "retrieval":
        from tlcrag.experiments import run_retrieval

        print(json.dumps(run_retrieval(paths), indent=2))
    elif args.cmd == "calibrate-gate":
        from tlcrag.experiments import calibrate_gate

        print(json.dumps(calibrate_gate(paths), indent=2))
    elif args.cmd == "e2e":
        from tlcrag.experiments import run_e2e

        print(json.dumps(run_e2e(paths, args.configs, limit=args.limit), indent=2))
    elif args.cmd == "metric-check":
        from tlcrag.metric_check import run_metric_check

        print(json.dumps({k: v for k, v in run_metric_check(paths).items() if k != "examples"}, indent=2))
    elif args.cmd == "report":
        from tlcrag.report import write_report

        print(write_report(paths))
    elif args.cmd == "ask":
        from tlcrag.service import build_service

        svc = build_service(paths)
        res = svc.ask(args.question)
        print(res["answer"])
        print("citations:", res.get("citations"), "| total", round(res["timings"]["total_s"], 2), "s")


if __name__ == "__main__":
    main()
