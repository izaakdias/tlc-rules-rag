"""NYC TLC rule book PDFs -> one record per rule section (e.g. §80-02 "Penalties").

The rule book has a stable structure: each chapter starts with a table of contents,
then sections whose headings look like `§80-02  Penalties`. Sections are the unit of
citation (and of evaluation), so chunking can change without touching the gold labels.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

BASE_URL = "https://www.nyc.gov/assets/tlc/downloads/pdf/rule_book_current_chapter_{n}.pdf"
CHAPTERS = [51, 52, 53, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 70, 78, 80, 82]

# Official chapter names, as listed on https://www.nyc.gov/site/tlc/about/tlc-rules.page
CHAPTER_TITLES = {
    51: "Definitions",
    52: "Rules Governing the Taxi & Limousine Commission",
    53: "Accessible Taxicabs and Accessible Street Hail Vehicles",
    56: "Paratransit Drivers",
    57: "Commuter Van Drivers",
    58: "Medallion Taxicab Service",
    59: "For-Hire Service",
    60: "Paratransit Vehicles and Bases",
    61: "Commuter Van Vehicles and Owners",
    62: "Taxicab Brokers",
    63: "Taxicab Agent Rules",
    64: "Licensing & Rules for Taximeter Businesses & Manufacturers",
    65: "Sale of Taxicab Medallions",
    66: "Licensing & Rules for Technology System Providers",
    67: "Rules for Taxicab Hack-up and Maintenance",
    68: "Adjudications",
    70: "Transition Rules",
    78: "Licensing & Rules for E-Hail Application Providers",
    80: "Medallion Taxicab, SHL and For-Hire Drivers",
    82: "Street Hail Livery Service",
}

HEADING = re.compile(r"^\s*§?\s?(\d{2,3}[A-Z]?-\d{2}(?:\.\d+)?)\s{1,6}([A-Z][^.]{2,160}?)\.?\s*$")
TOC_LINE = re.compile(r"\.{6,}\s*\d+\s*$")
PAGE_NUMBER = re.compile(r"^\s*\d{1,3}\s*$")


@dataclass
class Section:
    rule_id: str  # "80-02", "59A-11"
    chapter: int
    chapter_title: str
    title: str
    text: str
    page_start: int  # 1-based page in the chapter PDF
    url: str

    @property
    def citation(self) -> str:
        return f"§{self.rule_id}"


def _clean(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-")
    text = re.sub(r"\b\d{1,3} OF \d{1,3}\b|\bPage \d{1,3} of \d{1,3}\b", " ", text)  # running page footers
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def parse_chapter(pdf_path: Path, chapter: int) -> list[Section]:
    reader = PdfReader(str(pdf_path))
    ctitle = CHAPTER_TITLES.get(chapter, f"Chapter {chapter}")
    lines: list[tuple[int, str]] = []
    for page_no, page in enumerate(reader.pages, start=1):
        for line in (page.extract_text() or "").splitlines():
            if PAGE_NUMBER.match(line) or not line.strip():
                continue
            lines.append((page_no, line.rstrip()))

    sections: list[Section] = []
    current: dict | None = None
    seen: set[str] = set()
    for page_no, line in lines:
        if TOC_LINE.search(line):  # table of contents entry, not a heading
            continue
        m = HEADING.match(line)
        if m and re.match(rf"{chapter}[A-Z]?$", m.group(1).split("-")[0]):
            rule_id = m.group(1)
            if current:
                sections.append(_finish(current, chapter, ctitle))
            # Repeated headings (running headers, cross references at line start) continue the section.
            if rule_id in seen:
                current = None
                continue
            seen.add(rule_id)
            current = {"rule_id": rule_id, "title": m.group(2).strip(), "page": page_no, "lines": []}
            continue
        if current is not None:
            current["lines"].append(line)
    if current:
        sections.append(_finish(current, chapter, ctitle))
    return [s for s in sections if len(s.text) > 40 and "RESERVED" not in s.title.upper()]


def _finish(cur: dict, chapter: int, ctitle: str) -> Section:
    return Section(
        rule_id=cur["rule_id"],
        chapter=chapter,
        chapter_title=ctitle,
        title=cur["title"],
        text=_clean("\n".join(cur["lines"])),
        page_start=cur["page"],
        url=BASE_URL.format(n=chapter) + f"#page={cur['page']}",
    )


def build_corpus(raw_dir: Path, out_path: Path) -> list[Section]:
    sections: list[Section] = []
    for n in CHAPTERS:
        pdf = raw_dir / f"chapter_{n}.pdf"
        if pdf.exists():
            sections.extend(parse_chapter(pdf, n))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        for s in sections:
            fh.write(json.dumps(asdict(s)) + "\n")
    return sections


def load_corpus(path: Path) -> list[Section]:
    with open(path) as fh:
        return [Section(**json.loads(line)) for line in fh]
