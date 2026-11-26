PY ?= .venv/bin/python
export PYTHONPATH := src
export HF_HOME := $(CURDIR)/data/hf
export TOKENIZERS_PARALLELISM := false
TLC = $(PY) -m tlcrag.cli

.PHONY: install models data eval-check retrieval gate e2e report all test lint serve

install:          ## venv with CPU torch, sentence-transformers and llama.cpp (Metal on Apple silicon)
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
	CMAKE_ARGS="-DGGML_METAL=on" $(PY) -m pip install -e ".[models,dev]"

models:           ## ~2.9 GB: Qwen2.5-3B-Instruct Q4_K_M, bge-small, MiniLM reranker, DeBERTa NLI
	$(PY) -c "from huggingface_hub import hf_hub_download as d; d('Qwen/Qwen2.5-3B-Instruct-GGUF', 'qwen2.5-3b-instruct-q4_k_m.gguf', local_dir='data/models')"
	$(PY) -c "from huggingface_hub import snapshot_download as s; [s(r) for r in ['BAAI/bge-small-en-v1.5', 'cross-encoder/ms-marco-MiniLM-L-6-v2', 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli']]"

data:             ## download the rule book and parse it
	$(TLC) download
	$(TLC) build

eval-check:
	$(TLC) eval-check

retrieval:
	$(TLC) retrieval

gate:
	$(TLC) calibrate-gate

e2e:              ## ~25 min on an M1 Pro
	$(TLC) e2e

report:
	$(TLC) report

all: data eval-check retrieval gate e2e report

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests && $(PY) -m ruff format --check src tests

serve:            ## http://localhost:8000/docs
	$(PY) -m uvicorn tlcrag.service:app --port 8000
