"""Download the TLC rule book (public PDFs on nyc.gov). Idempotent."""

from __future__ import annotations

from pathlib import Path

import requests

from tlcrag.corpus import BASE_URL, CHAPTERS


def download_rules(raw_dir: Path) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for n in CHAPTERS:
        dest = raw_dir / f"chapter_{n}.pdf"
        if not dest.exists() or dest.stat().st_size == 0:
            resp = requests.get(BASE_URL.format(n=n), headers={"User-Agent": "tlc-rules-rag/0.1"}, timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
        out.append(dest)
    return out
