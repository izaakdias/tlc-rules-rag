"""Fast tests: no model downloads, no LLM. Run in CI."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tlcrag.chunking import chunk_sections
from tlcrag.corpus import HEADING, TOC_LINE, Section
from tlcrag.evalset import EvalItem, check_evalset, load_evalset
from tlcrag.llm import EchoLLM
from tlcrag.metrics import fact_recall, retrieval_metrics, split_sentences
from tlcrag.pipeline import ABSTAIN_MESSAGE, PipelineConfig, RAGPipeline, extract_citations
from tlcrag.retrieval import BM25, rules_ranking
from tlcrag.service import create_app

ROOT = Path(__file__).resolve().parents[1]


def _section(rule_id, title, text, chapter=80):
    return Section(rule_id, chapter, "Drivers", title, text, 1, "https://example.test")


@pytest.fixture(scope="module")
def sections():
    return [
        _section(
            "80-06",
            "Licensing - Term of License",
            "(a) License Term. A License issued to a new Applicant will expire three years from the date the License was issued. (b) Renewal. File at least 30 days before expiration.",
        ),
        _section(
            "80-07",
            "Licensing - Fees",
            "(a) Fee for License. The fee for a TLC Driver License will be $84 annually. (e) License Replacement Fee. The Commission will charge a fee of $25 for each replacement License.",
        ),
        _section(
            "80-18",
            "Operations - Lost Property",
            "(a) Inspection Following Trips to Airports. Immediately after completing a trip to Kennedy, La Guardia or Newark Airports, the Driver must inspect the interior of the Vehicle.",
        ),
    ]


def test_heading_regex_variants():
    assert HEADING.match("§80-02  Penalties").groups() == ("80-02", "Penalties")
    assert HEADING.match("§59A-11 Compliance with Law – No Unlicensed Activity").group(1) == "59A-11"
    assert HEADING.match("63-01 Scope of the Chapter").group(1) == "63-01"
    assert HEADING.match("§59B-04.1 Licensing—Issuance of Street Hail Livery Base Licenses").group(1) == "59B-04.1"
    assert not HEADING.match("§80-10(a) Fine: $50 Appearance NOT REQUIRED")  # penalty box, not a heading
    assert TOC_LINE.search("§80-01  Scope of This Chapter ........................ 2")


def test_chunks_carry_citation_header(sections):
    chunks = chunk_sections(sections, "paragraph", max_words=12)
    assert len(chunks) > len(sections)
    assert all(c.full_text.startswith(f"§{c.rule_id} ") for c in chunks)
    assert {c.rule_id for c in chunks} == {"80-06", "80-07", "80-18"}


def test_bm25_ranks_the_right_rule(sections):
    bm25 = BM25(chunk_sections(sections))
    assert rules_ranking(bm25.search("replacement fee for a lost license"))[0] == "80-07"
    assert rules_ranking(bm25.search("check the car after an airport trip"))[0] == "80-18"
    assert bm25.search("zzzz qqqq") == []


def test_retrieval_metrics():
    m = retrieval_metrics(["a", "b", "c"], {"b"})
    assert m["hit@1"] == 0 and m["recall@5"] == 1 and m["mrr@10"] == 0.5
    assert retrieval_metrics([], {"x"})["ndcg@10"] == 0


def test_fact_recall_and_sentences():
    assert fact_recall("The fee is $84 per year [§80-07].", ("$84", "annually")) == 0.5
    assert split_sentences("It costs $84 per year [§80-07]. Replacement is $25 each time [§80-07].") == [
        "It costs $84 per year .",
        "Replacement is $25 each time .",
    ]


def test_citation_extraction():
    assert extract_citations("Yes [§80-06]. Also §59A-11 and [§ 80-06].") == ["80-06", "59A-11"]


def test_pipeline_cites_and_abstains(sections):
    bm25 = BM25(chunk_sections(sections))
    pipe = RAGPipeline(bm25, EchoLLM(), PipelineConfig(k=3))
    res = pipe.ask("What is the fee for a TLC driver license?")
    assert res["citations"] == ["80-07"] and not res["abstained"]
    nothing = pipe.ask("zzzz qqqq")  # no evidence at all -> abstain without calling the LLM
    assert nothing["abstained"] and nothing["answer"] == ABSTAIN_MESSAGE


def test_hallucinated_citations_are_dropped(sections):
    class Liar(EchoLLM):
        def chat(self, messages, max_tokens=400):
            g = super().chat(messages, max_tokens)
            g.text = "The fee is $84 [§99-99]."
            return g

    res = RAGPipeline(BM25(chunk_sections(sections)), Liar()).ask("license fee")
    assert res["citations"] == []


def test_api_contract(sections):
    pipe = RAGPipeline(BM25(chunk_sections(sections)), EchoLLM())
    client = TestClient(create_app(pipe))
    r = client.post("/ask", json={"question": "How much is the TLC driver license fee?"})
    body = r.json()
    assert r.status_code == 200 and body["citations"][0]["rule"] == "§80-07"
    assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_evalset_is_well_formed():
    items = load_evalset(ROOT / "eval/questions.yaml")
    assert len(items) >= 80
    assert sum(not i.answerable for i in items) >= 10
    assert all(i.gold_rules for i in items if i.answerable)


def test_evalset_checker_catches_wrong_facts(sections):
    bad = [EvalItem("x", "q", "number", ("80-07",), ("$999",))]
    assert check_evalset(bad, sections) == ["x: fact '$999' not found in ['80-07']"]
