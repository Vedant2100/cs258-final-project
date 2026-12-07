"""StaleStream reward with the TRL reward-function signature.

`MemoryReward(...)(prompts, completions, questions=..., answers=..., **kwargs) -> list[float]`

Each completion is a writer's final memory for one episode (after its last session). It is cleaned and head-truncated
to the budget with the Qwen3-1.7B tokenizer exactly as in training (`stalestream.grpo`), read by the frozen reader with
the training reader prompt, and scored by exact match with value aliases: the reward is the share of the episode's
questions answered correctly, the reward used for every reported writer. `questions` and `answers` are the dataset
columns of the same name (one list per completion), which TRL passes to reward functions as keyword arguments.

The reader is a vLLM OpenAI-compatible server (`vllm serve Qwen/Qwen3-4B`, greedy, 256 new tokens) at `reader_url`.
For tests or another serving stack, pass `reader_fn(prompts) -> list[str]` instead.

    from stalestream.env import MemoryReward
    reward = MemoryReward(aliases="data/value_aliases.json", reader_url="http://127.0.0.1:8401")
    trainer = GRPOTrainer(..., reward_funcs=[reward], train_dataset=ds)
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

from ..baselines import BUDGET_TOKENS, truncate
from ..reader import READER, READER_MAX_TOKENS, parse_answers, reader_prompts, score
from ..writer import clean


class MemoryReward:
    __name__ = "stalestream_reader_em"

    def __init__(self, aliases, reader_url: str = "http://127.0.0.1:8401", reader_model: str = READER,
                 budget: int = BUDGET_TOKENS, reader_fn: Callable[[Sequence[str]], list] | None = None,
                 clean_completions: bool = True):
        self.aliases = json.loads(Path(aliases).read_text()) if isinstance(aliases, (str, Path)) else aliases
        self.reader_url, self.reader_model, self.budget = reader_url, reader_model, budget
        self.reader_fn, self.clean_completions = reader_fn, clean_completions
        self._tok = None

    @property
    def tok(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.reader_model)
        return self._tok

    def memory(self, completion) -> str:
        if isinstance(completion, list):
            completion = completion[-1]["content"]
        text = clean(completion) if self.clean_completions else completion
        return truncate(text, self.budget)

    def _serve(self, prompts):
        import requests

        def call(chunk):
            r = requests.post(f"{self.reader_url}/v1/completions", timeout=600, json={
                "model": self.reader_model, "prompt": chunk, "temperature": 0.0, "max_tokens": READER_MAX_TOKENS})
            r.raise_for_status()
            return [c["text"] for c in sorted(r.json()["choices"], key=lambda c: c["index"])]

        chunks = [list(prompts[i:i + 32]) for i in range(0, len(prompts), 32)]
        with ThreadPoolExecutor(4) as ex:
            return [t for out in ex.map(call, chunks) for t in out]

    def reader_texts(self, memories, questions):
        prompts = reader_prompts(self.tok, memories, questions)
        return (self.reader_fn or self._serve)(prompts)

    def score_texts(self, texts, questions, answers):
        return [score(parse_answers(t, len(q)), g, self.aliases)[0] for t, q, g in zip(texts, questions, answers)]

    def __call__(self, prompts, completions, questions=None, answers=None, **kwargs) -> list[float]:
        if questions is None or answers is None:
            raise ValueError("MemoryReward needs the dataset columns `questions` and `answers`")
        memories = [self.memory(c) for c in completions]
        return self.score_texts(self.reader_texts(memories, questions), questions, answers)
