"""The production configuration (best retriever + calibrated gate) and an HTTP API.

uvicorn tlcrag.service:app --port 8000
POST /ask {"question": "..."}  ->  answer, citations with links, abstained, timings
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from tlcrag.experiments import Factory, Paths
from tlcrag.llm import LlamaCppLLM
from tlcrag.pipeline import PipelineConfig, RAGPipeline

RETRIEVER = "dense+rerank"


def build_service(paths: Paths, llm=None) -> RAGPipeline:
    factory = Factory(paths)
    gate_file = paths.results / "gate.json"
    threshold = json.loads(gate_file.read_text())["threshold"] if gate_file.exists() else None
    return RAGPipeline(
        factory.retriever(RETRIEVER),
        llm or LlamaCppLLM(paths.model),
        PipelineConfig(abstain_threshold=threshold),
    )


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["How much does a TLC driver license cost?"])


class Citation(BaseModel):
    rule: str
    title: str
    url: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    abstained: bool
    timings: dict


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    api = FastAPI(title="NYC TLC rules assistant", version="0.1.0")

    @lru_cache(maxsize=1)
    def get() -> RAGPipeline:
        return pipeline or build_service(Paths(Path(os.environ.get("TLCRAG_ROOT", "."))))

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "retriever": RETRIEVER}

    @api.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        res = get().ask(req.question)
        by_rule = {h.chunk.rule_id: h.chunk for h in res.get("hits", [])}
        cites = [
            Citation(rule=f"§{r}", title=by_rule[r].title, url=by_rule[r].url)
            for r in res.get("citations", [])
            if r in by_rule
        ]
        return AskResponse(
            answer=res["answer"], citations=cites, abstained=bool(res.get("abstained")), timings=res.get("timings", {})
        )

    return api


app = create_app()
