# 0001: Fully local: no external LLM or embedding API

**Status:** accepted

## Context
Regulatory Q&A for drivers and fleet operators. A hosted LLM would give better answers, but it
needs an API key, sends every question to a third party and makes the evaluation cost money on
every run.

## Decision
Everything runs on a laptop: Qwen2.5-3B-Instruct (Q4_K_M GGUF, ~2 GB) through llama.cpp with Metal,
`bge-small-en-v1.5` embeddings, the `ms-marco-MiniLM-L-6-v2` cross-encoder reranker and a DeBERTa-v3
NLI model for evaluation. After `make models`, no network access is needed (`HF_HUB_OFFLINE=1`).

## Consequences
* A 3B model is a weak reader. The design leans on retrieval quality, short grounded answers,
  citation checks and abstention, and the evaluation shows how far that goes.
* Swapping in a bigger model is a one-line change in `LlamaCppLLM` (any GGUF), so the same
  evaluation can measure what a larger model buys.
