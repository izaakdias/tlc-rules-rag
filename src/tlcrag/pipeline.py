"""The RAG pipeline as a LangGraph state machine.

    retrieve -> evidence_gate --(enough evidence)--> generate -> verify_citations -> END
                             \\--(too weak)--------> abstain ------------------------> END

* retrieve          top-k chunks from the configured retriever
* evidence_gate     with a cross-encoder in the loop, a low top score means the rules probably do
                    not cover the question: abstain without spending LLM tokens
* generate          local LLM answers ONLY from the numbered sources and cites rules as [§80-06]
* verify_citations  drops citations to rules that were not in the context (hallucinated ids) and
                    abstains if nothing valid is cited
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import END, StateGraph

from tlcrag.llm import LLM
from tlcrag.retrieval import Hit, Retriever

NOT_IN_RULES = "NOT_IN_RULES"
ABSTAIN_MESSAGE = "I could not find this in the NYC TLC rules, so I can't answer it reliably."
CITATION = re.compile(r"§\s?(\d{2,3}[A-Z]?-\d{2}(?:\.\d+)?)")

SYSTEM_PROMPT_V1 = f"""You are an assistant that answers questions about the New York City Taxi & Limousine Commission (TLC) rules.
Rules:
- Use ONLY the sources provided. Do not use outside knowledge.
- Answer in 1-4 short sentences. State concrete numbers, fees, deadlines and penalties exactly as written.
- After each sentence, cite the rule it comes from in square brackets, like [§80-06].
- If the sources do not contain the answer, reply with exactly: {NOT_IN_RULES}"""

# v2: after error analysis showed the 3B model abstaining on 13 questions whose rule WAS in the
# context, the abstention instruction was made narrower. Generic wording, no question-specific hints.
# Result: WORSE (false abstentions 29% -> 40%, facts 58% -> 46%). The longer instruction confuses a
# 3B model. Kept for the record; v1 is the default.
SYSTEM_PROMPT_V2 = f"""You are an assistant that answers questions about the New York City Taxi & Limousine Commission (TLC) rules.
Rules:
- Use ONLY the sources provided. Do not use outside knowledge.
- The sources are excerpts of the official rules. If any source states a requirement, fee, deadline,
  permission, prohibition or penalty that answers the question, even partially, answer with it.
- Answer in 1-4 short sentences. State concrete numbers, fees, deadlines and penalties exactly as written.
- After each sentence, cite the rule it comes from in square brackets, like [§80-06].
- Reply with exactly {NOT_IN_RULES} only if none of the sources is about the question."""

PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2}
SYSTEM_PROMPT = SYSTEM_PROMPT_V1


class State(TypedDict, total=False):
    question: str
    hits: list[Hit]
    answer: str
    citations: list[str]
    abstained: bool
    abstain_reason: str
    timings: dict
    usage: dict


@dataclass
class PipelineConfig:
    k: int = 5
    max_context_words: int = 1400
    abstain_threshold: float | None = None  # cross-encoder logit; None disables the gate
    max_tokens: int = 300
    prompt: str = "v1"


def format_sources(hits: list[Hit], max_words: int) -> str:
    parts, used = [], 0
    for h in hits:
        words = h.chunk.full_text.split()
        if used + len(words) > max_words and parts:
            break
        used += len(words)
        parts.append(f'<source rule="{h.chunk.rule_id}">\n{h.chunk.full_text}\n</source>')
    return "\n\n".join(parts)


def extract_citations(text: str) -> list[str]:
    return list(dict.fromkeys(CITATION.findall(text)))


@dataclass
class RAGPipeline:
    retriever: Retriever | None
    llm: LLM
    config: PipelineConfig = field(default_factory=PipelineConfig)

    def __post_init__(self):
        g = StateGraph(State)
        g.add_node("retrieve", self._retrieve)
        g.add_node("generate", self._generate)
        g.add_node("verify_citations", self._verify)
        g.add_node("abstain", self._abstain)
        g.set_entry_point("retrieve")
        g.add_conditional_edges("retrieve", self._gate, {"generate": "generate", "abstain": "abstain"})
        g.add_edge("generate", "verify_citations")
        g.add_edge("verify_citations", END)
        g.add_edge("abstain", END)
        self.graph = g.compile()

    # ---- nodes ---------------------------------------------------------------------
    def _retrieve(self, state: State) -> State:
        t = time.perf_counter()
        hits = self.retriever.search(state["question"], self.config.k) if self.retriever else []
        return {"hits": hits, "timings": {"retrieve_ms": (time.perf_counter() - t) * 1000}}

    def _gate(self, state: State) -> str:
        thr = self.config.abstain_threshold
        if self.retriever is not None and not state["hits"]:
            return "abstain"
        if thr is not None and state["hits"] and state["hits"][0].score < thr:
            return "abstain"
        return "generate"

    def _generate(self, state: State) -> State:
        if self.retriever is None:  # closed-book baseline
            user = f"Question: {state['question']}"
        else:
            sources = format_sources(state["hits"], self.config.max_context_words)
            user = f"Sources:\n{sources}\n\nQuestion: {state['question']}"
        gen = self.llm.chat(
            [{"role": "system", "content": PROMPTS[self.config.prompt]}, {"role": "user", "content": user}],
            max_tokens=self.config.max_tokens,
        )
        timings = {**state.get("timings", {}), "generate_s": gen.seconds}
        usage = {"prompt_tokens": gen.prompt_tokens, "completion_tokens": gen.completion_tokens}
        return {"answer": gen.text, "timings": timings, "usage": usage}

    def _verify(self, state: State) -> State:
        answer = state["answer"]
        if NOT_IN_RULES in answer:
            return {"answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True, "abstain_reason": "llm"}
        cited = extract_citations(answer)
        if self.retriever is None:
            return {"citations": cited, "abstained": False}
        in_context = {h.chunk.rule_id for h in state["hits"]}
        valid = [c for c in cited if c in in_context]
        if not valid:
            return {"citations": [], "abstained": False, "abstain_reason": "no_valid_citation"}
        return {"citations": valid, "abstained": False}

    def _abstain(self, state: State) -> State:
        return {"answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True, "abstain_reason": "evidence_gate"}

    # ---- public --------------------------------------------------------------------
    def ask(self, question: str) -> State:
        t = time.perf_counter()
        out = self.graph.invoke({"question": question})
        out.setdefault("timings", {})["total_s"] = time.perf_counter() - t
        out.setdefault("usage", {})
        return out
