"""Retrievers: BM25, dense (bge-small), hybrid (reciprocal rank fusion) and cross-encoder reranking.

All retrievers share one interface: `search(query, k) -> list[Hit]`, best first.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from tlcrag.chunking import Chunk

TOKEN = re.compile(r"\$?\d+(?:[.,]\d+)*%?|[a-z][a-z'-]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "may",
        "must",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "within",
        "would",
        "you",
        "your",
        "should",
        "not",
        "no",
        "any",
        "all",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[Hit]: ...


class BM25:
    """Okapi BM25 over chunk header + body."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        docs = [tokenize(c.full_text) for c in chunks]
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean())
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings[term].append((i, tf))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.chunks))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                s[i] += idf * tf * (self.k1 + 1) / norm
        return s

    def search(self, query: str, k: int = 10) -> list[Hit]:
        s = self.scores(query)
        top = np.argsort(-s)[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in top if s[i] > 0]


class Dense:
    """Bi-encoder retrieval with cosine similarity; embeddings cached on disk per chunking."""

    name = "dense"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, chunks: list[Chunk], model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None):
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device="cpu")
        key = hashlib.sha1(("|".join(c.chunk_id + c.text[:50] for c in chunks) + model_name).encode()).hexdigest()[:12]
        path = cache_dir / f"emb_{key}.npy" if cache_dir else None
        if path is not None and path.exists():
            self.emb = np.load(path)
        else:
            self.emb = self.model.encode(
                [c.full_text for c in chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=False
            ).astype(np.float32)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self.emb)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = self.model.encode([self.QUERY_PREFIX + query], normalize_embeddings=True)[0]
        s = self.emb @ q
        top = np.argsort(-s)[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in top]


class Hybrid:
    """Reciprocal rank fusion of BM25 and dense rankings (no score calibration needed)."""

    name = "hybrid"

    def __init__(self, sparse: BM25, dense: Dense, rrf_k: int = 60, depth: int = 50):
        self.sparse, self.dense, self.rrf_k, self.depth = sparse, dense, rrf_k, depth

    def search(self, query: str, k: int = 10) -> list[Hit]:
        fused: dict[str, float] = defaultdict(float)
        by_id: dict[str, Chunk] = {}
        for ranking in (self.sparse.search(query, self.depth), self.dense.search(query, self.depth)):
            for rank, hit in enumerate(ranking):
                fused[hit.chunk.chunk_id] += 1.0 / (self.rrf_k + rank + 1)
                by_id[hit.chunk.chunk_id] = hit.chunk
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(by_id[cid], score) for cid, score in best]


class Reranked:
    """Cross-encoder reranking of the first stage's top candidates."""

    def __init__(
        self, first_stage: Retriever, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", candidates: int = 30
    ):
        from sentence_transformers import CrossEncoder

        self.first = first_stage
        self.model = CrossEncoder(model_name, device="cpu")
        self.candidates = candidates
        self.name = f"{first_stage.name}+rerank"

    def search(self, query: str, k: int = 10) -> list[Hit]:
        cands = self.first.search(query, self.candidates)
        if not cands:
            return []
        scores = self.model.predict([(query, h.chunk.full_text) for h in cands], show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))[:k]
        return [Hit(cands[i].chunk, float(scores[i])) for i in order]


def rules_ranking(hits: list[Hit]) -> list[str]:
    """Collapse a chunk ranking into a rule ranking (first occurrence wins)."""
    seen: dict[str, None] = {}
    for h in hits:
        seen.setdefault(h.chunk.rule_id, None)
    return list(seen)
