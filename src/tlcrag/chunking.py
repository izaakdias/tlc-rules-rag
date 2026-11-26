"""Split rule sections into retrievable chunks.

Every chunk keeps a header with its citation and titles, so a chunk that says "(3) The fine
is $500" still tells the retriever and the LLM which rule it belongs to.

Strategies (compared in the ablation):
  paragraph - group the rule's lettered paragraphs "(a)", "(b)", ... up to `max_words`
  fixed     - sliding windows of `max_words` with `overlap` words, ignoring structure
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tlcrag.corpus import Section

TOP_PARAGRAPH = re.compile(r"^\([a-z]{1,2}\)\s", re.M)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "80-12#2"
    rule_id: str
    chapter: int
    title: str
    text: str  # body only
    header: str  # "§80-12 Comply with Laws - Proper Conduct (Chapter 80: Medallion Taxicab, ...)"
    url: str

    @property
    def full_text(self) -> str:
        return f"{self.header}\n{self.text}"


def _header(s: Section) -> str:
    return f"§{s.rule_id} {s.title} (Chapter {s.chapter}: {s.chapter_title})"


def _split_words(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(1, max_words - overlap)
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words) - overlap, step)]


def paragraph_chunks(s: Section, max_words: int) -> list[str]:
    starts = [m.start() for m in TOP_PARAGRAPH.finditer(s.text)]
    if not starts or starts[0] != 0:
        starts = [0, *starts]
    paras = [s.text[a:b].strip() for a, b in zip(starts, [*starts[1:], len(s.text)], strict=True)]
    out: list[str] = []
    buf: list[str] = []
    n = 0
    for p in paras:
        w = len(p.split())
        if w > max_words:  # one huge paragraph (e.g. definitions): window it
            if buf:
                out.append("\n".join(buf))
                buf, n = [], 0
            out.extend(_split_words(p, max_words, overlap=max_words // 5))
            continue
        if n + w > max_words and buf:
            out.append("\n".join(buf))
            buf, n = [], 0
        buf.append(p)
        n += w
    if buf:
        out.append("\n".join(buf))
    return [c for c in out if c.strip()]


def chunk_sections(
    sections: list[Section], strategy: str = "paragraph", max_words: int = 200, overlap: int = 40
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s in sections:
        if strategy == "paragraph":
            bodies = paragraph_chunks(s, max_words)
        elif strategy == "fixed":
            bodies = _split_words(s.text, max_words, overlap)
        else:
            raise ValueError(f"unknown chunking strategy {strategy!r}")
        for i, body in enumerate(bodies):
            chunks.append(
                Chunk(
                    chunk_id=f"{s.rule_id}#{i}",
                    rule_id=s.rule_id,
                    chapter=s.chapter,
                    title=s.title,
                    text=body,
                    header=_header(s),
                    url=s.url,
                )
            )
    return chunks
