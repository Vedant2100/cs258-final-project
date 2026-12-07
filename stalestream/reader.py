"""Frozen reader: answers the six questions from final memory only, in one call.

Writes one row per (episode, arm) in the headroom_gate.py format, plus per-question
detail. Memories for LLM-writer arms come from --memories JSONL rows
{"episode_id", "arm", "memory"}; rule arms are computed in-process.

  python -m stalestream.reader --episodes test.jsonl --aliases value_aliases.json \
      --arms oracle no_memory write_all newest_wins symbolic --memories writer.jsonl \
      --out eval.jsonl
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import string
from pathlib import Path

from .baselines import RULE_ARMS, Grammar, arm_memory, n_tokens

READER = "Qwen/Qwen3-4B"
READER_MAX_TOKENS = 256
PROMPT = """You answer questions using ONLY the memory notes below. The notes may describe a fictional world; trust the notes over your own knowledge. Never answer from your own knowledge: if the notes do not state the answer, answer exactly: unknown

MEMORY:
{memory}

QUESTIONS:
{questions}

Reply with a JSON list of exactly {n} short answers (just the entity name for each), in order, and nothing else."""


ABSTAIN_SYNONYMS = frozenset({"unknown", "not stated", "not mentioned", "i dont know", "no information", "na"})


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return "unknown" if s in ABSTAIN_SYNONYMS else s


def exact_match(pred: str, gold: str, aliases: dict) -> bool:
    p = normalize(pred)
    if not p:
        return False
    return any(p == normalize(g) for g in [gold, *aliases.get(gold, [])])


def _as_list(chunk: str):
    for load in (json.loads, ast.literal_eval):
        try:
            out = load(chunk)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(out, (list, tuple)):
            return [str(x) for x in out]
    return None


def parse_answers_full(text: str, n: int):
    """(answers, list_parsed, empty): inside a parsed list, an empty or missing entry is a non-answer and
    becomes "unknown"; `empty` marks those positions so literal abstentions can be told apart."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    for chunk in [*re.findall(r"\[[^\[\]]*\]", text), *[m.group(0) for m in [re.search(r"\[.*\]", text, flags=re.S)] if m]]:
        out = _as_list(chunk)
        if out is not None:
            out = (out + [""] * n)[:n]
            empty = [not x.strip() for x in out]
            return [x if x.strip() else "unknown" for x in out], True, empty
    for chunk in re.findall(r"\[([^\[\]\"']*)\]", text):
        parts = [x.strip() for x in chunk.split(",")]
        if len(parts) == n:
            empty = [not x for x in parts]
            return [x if x else "unknown" for x in parts], True, empty
    lines = [re.sub(r"^\s*\d+[.)]\s*", "", l).strip() for l in text.splitlines() if l.strip()]
    return (lines + [""] * n)[:n], False, [False] * n


def parse_answers_checked(text: str, n: int):
    return parse_answers_full(text, n)[:2]


def parse_answers(text: str, n: int):
    return parse_answers_checked(text, n)[0]


def reader_prompts(tok, memories, question_lists):
    out = []
    for mem, qs in zip(memories, question_lists):
        body = PROMPT.format(memory=mem or "(empty)", n=len(qs),
                             questions="\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs)))
        out.append(tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False))
    return out


class Reader:
    def __init__(self, model: str = READER, gpu_mem: float = 0.85, max_len: int = 2048):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, gpu_memory_utilization=gpu_mem, max_model_len=max_len, seed=0)
        self.sp = SamplingParams(temperature=0.0, max_tokens=READER_MAX_TOKENS)
        self.tok = self.llm.get_tokenizer()

    def prompts(self, memories, question_lists):
        return reader_prompts(self.tok, memories, question_lists)

    def answer(self, memories, question_lists):
        outs = self.llm.generate(self.prompts(memories, question_lists), self.sp, use_tqdm=False)
        parsed = [parse_answers_full(o.outputs[0].text, len(qs)) for o, qs in zip(outs, question_lists)]
        self.list_parsed = [ok for _, ok, _ in parsed]
        self.empty = [e for _, _, e in parsed]
        return [p for p, _, _ in parsed]


def stream_sha(ep) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(ep["sessions"]).encode()).hexdigest()[:16]


def score(preds, golds, aliases):
    hits = [exact_match(p, g, aliases) for p, g in zip(preds, golds)]
    return sum(hits) / len(hits), hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--aliases", type=Path, required=True)
    ap.add_argument("--mquake", type=Path, required=True, help="for the public relation grammar")
    ap.add_argument("--arms", nargs="+", default=RULE_ARMS)
    ap.add_argument("--memories", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=READER)
    ap.add_argument("--max-len", type=int, default=2048, help="reader context; raised only for full-context arms")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    args = ap.parse_args()

    from .generator import load_slots
    slots, _, _ = load_slots(args.mquake)
    grammar = Grammar([s["prompt"] for s in slots])
    aliases = json.loads(args.aliases.read_text())
    eps = [json.loads(l) for l in args.episodes.open()]
    if args.limit:
        eps = eps[: args.limit]
    shas = {ep["episode_id"]: stream_sha(ep) for ep in eps}
    ext, traces = {}, {}
    for path in args.memories:
        for l in path.open():
            r = json.loads(l)
            key = (r["episode_id"], r["arm"])
            if key in ext:
                raise SystemExit(f"{path}: duplicate memory row {key}")
            if "stream_sha" in r and r["episode_id"] in shas and r["stream_sha"] != shas[r["episode_id"]]:
                raise SystemExit(f"{path}: memory for {r['episode_id']} was written from a different episode stream")
            ext[key] = r["memory"]
            if r.get("sessions"):
                traces[key] = r["sessions"]

    jobs = []
    for arm in args.arms:
        for ep in eps:
            mem = ext[(ep["episode_id"], arm)] if arm not in RULE_ARMS else arm_memory(arm, ep, grammar)
            jobs.append((ep, arm, mem))
    reader = Reader(args.model, gpu_mem=args.gpu_mem, max_len=args.max_len)
    preds = reader.answer([m for _, _, m in jobs], [ep["questions"] for ep, _, _ in jobs])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for (ep, arm, mem), p, ok, emp in zip(jobs, preds, reader.list_parsed, reader.empty):
            em, hits = score(p, ep["hidden"]["answers"], aliases)
            f.write(json.dumps({"episode_id": ep["episode_id"], "arm": arm, "qa_exact_match": em,
                                "hits": hits, "preds": p, "gold": ep["hidden"]["answers"],
                                "memory_tokens": n_tokens(mem), "memory": mem, "list_parsed": ok, "empty_answer": emp,
                                **({"categories": ep["hidden"]["categories"]} if "categories" in ep["hidden"] else {}),
                                **({"trace": traces[(ep["episode_id"], arm)]} if (ep["episode_id"], arm) in traces else {})})
                    + "\n")
    summary = {}
    for (ep, arm, _), p in zip(jobs, preds):
        summary.setdefault(arm, []).append(score(p, ep["hidden"]["answers"], aliases)[0])
    print(json.dumps({a: round(sum(v) / len(v), 4) for a, v in summary.items()}, indent=2))
    fails = {}
    for (_, arm, _), ok in zip(jobs, reader.list_parsed):
        fails.setdefault(arm, []).append(not ok)
    print(json.dumps({"list_parse_failure_rate": {a: round(sum(v) / len(v), 4) for a, v in fails.items()}}))


if __name__ == "__main__":
    main()
