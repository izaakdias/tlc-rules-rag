"""Local LLM through llama.cpp (Metal on Apple silicon). No network calls at inference time."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.seconds if self.seconds else 0.0


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation: ...


class LlamaCppLLM:
    def __init__(self, model_path: Path, n_ctx: int = 8192, n_gpu_layers: int = -1, seed: int = 7):
        from llama_cpp import Llama

        self.name = Path(model_path).stem
        self.model = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            seed=seed,
            verbose=False,
        )

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation:
        t = time.perf_counter()
        out = self.model.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.0)
        usage = out.get("usage", {})
        return Generation(
            text=out["choices"][0]["message"]["content"].strip(),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            seconds=time.perf_counter() - t,
        )


class EchoLLM:
    """Deterministic stand-in for tests: answers with the first source's first sentence and cites it."""

    name = "echo"

    def chat(self, messages: list[dict], max_tokens: int = 400) -> Generation:
        user = messages[-1]["content"]
        if "<source rule=" not in user:
            return Generation("NOT_IN_RULES", 10, 3, 0.001)
        rule = user.split('<source rule="', 1)[1].split('"', 1)[0]
        body = user.split('<source rule="', 1)[1].split(">", 1)[1].split("</source>", 1)[0]
        first = body.strip().split("\n", 1)[-1].split(". ")[0]
        return Generation(f"{first}. [§{rule}]", 100, 20, 0.001)
