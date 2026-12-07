"""Prompted LLM memory writer (non-privileged baseline; also the RL policy's prompt).

After each session the writer sees only its previous memory and that session's
statements, and emits revised memory, truncated to the token budget.

  python -m stalestream.writer --episodes test.jsonl --model Qwen/Qwen3-1.7B \
      --arm prompted_1.7b --out writer_1.7b.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baselines import BUDGET_TOKENS, n_tokens, truncate
from .reader import stream_sha

WRITER_PROMPT = """You maintain a compact memory of facts for a later reader who will see ONLY your memory, not these statements.

Rules:
- Keep only the CURRENT value of each fact: the value with the latest "as of" date, regardless of the order statements arrive in.
- Track aliases: if X is another name for Y, store facts under Y.
- Some sources may be unreliable. If Audit-Desk says a source made a false claim, distrust that source's other claims too.
- Hard limit: about {budget} tokens. One short line per fact, giving the entity, the relation and its current value. Remember source reliability notes if useful.

CURRENT MEMORY:
{memory}

NEW STATEMENTS (session {session}):
{statements}

Write the full revised memory now, and nothing else."""


LENGTH_VARIANTS = {
    "default": "Hard limit: about {budget} tokens.",
    "fit_lines": "Hard limit: at most 8 short lines.",
    "fit_tokens": "Hard limit: at most 120 tokens.",
    "fit_terse": "Hard limit: about {budget} tokens; no commentary or notes.",
}


def lora_cap(r: int) -> int:
    """vLLM's max_lora_rank must be one of its supported sizes; the smallest one >= r (16 for the core r16)."""
    return next(c for c in (8, 16, 32, 64, 128, 256) if c >= r)


def build_prompt(tok, memory: str, statements, session: int, budget: int = BUDGET_TOKENS,
                 variant: str = "default", mode: str = "free") -> str:
    if mode == "ops":
        from .ops import OPS_PROMPT
        body = OPS_PROMPT.format(budget=budget, memory=memory or "(empty)", session=session + 1,
                                 statements="\n".join(statements))
        return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    tmpl = WRITER_PROMPT.replace(LENGTH_VARIANTS["default"], LENGTH_VARIANTS[variant])
    body = tmpl.format(budget=budget, memory=memory or "(empty)", session=session + 1,
                       statements="\n".join(statements))
    return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def build_teacher_prompt(tok, memory: str, ep, session: int, budget: int = BUDGET_TOKENS) -> str:
    """OPSD teacher view: same instructions and memory, statements annotated with resolved dates,
    plus notes derivable from the stream so far (see hints.py). Never contains answers."""
    from .hints import teacher_notes, teacher_statements
    body = WRITER_PROMPT.format(budget=budget, memory=memory or "(empty)", session=session + 1,
                                statements="\n".join(teacher_statements(ep, session)))
    notes = teacher_notes(ep, session)
    if notes:
        body = body.replace("Write the full revised memory now",
                            "VERIFIED NOTES:\n" + notes + "\n\nWrite the full revised memory now")
    return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def clean(text: str) -> str:
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def run_writer(llm, sp, episodes, budget: int = BUDGET_TOKENS, lora_request=None, teacher_hints: bool = False,
               trace: bool = False, variant: str = "default", prompt_budget: int | None = None, mode: str = "free"):
    tok = llm.get_tokenizer()
    memories = [""] * len(episodes)
    traces = [[] for _ in episodes]
    max_s = max(len(ep["sessions"]) for ep in episodes)
    for s in range(max_s):
        idx = [i for i, ep in enumerate(episodes) if s < len(ep["sessions"])]
        prompts = [build_teacher_prompt(tok, memories[i], episodes[i], s, budget) if teacher_hints
                   else build_prompt(tok, memories[i], episodes[i]["sessions"][s], s,
                                     budget if prompt_budget is None else prompt_budget, variant, mode) for i in idx]
        outs = llm.generate(prompts, sp, use_tqdm=False, lora_request=lora_request)
        for i, o in zip(idx, outs):
            raw = clean(o.outputs[0].text)
            ops_stats = None
            if mode == "ops":
                from .ops import apply_ops
                rendered, ops_stats = apply_ops(memories[i], raw)
                memories[i] = truncate(rendered, budget)
            else:
                rendered = raw
                memories[i] = truncate(raw, budget)
            if trace:
                traces[i].append({"session": s, "raw": rendered, "raw_tokens": n_tokens(rendered),
                                  "gen_tokens": len(o.outputs[0].token_ids), "stored": memories[i],
                                  "stored_tokens": n_tokens(memories[i]),
                                  **({"ops_output": raw, "ops": ops_stats} if ops_stats is not None else {})})
    return (memories, traces) if trace else memories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--arm", default="prompted_1.7b")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lora", type=Path, default=None, help="trained LoRA adapter dir")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor_parallel_size")
    ap.add_argument("--teacher-hints", action="store_true",
                    help="diagnostic: write with the OPSD teacher prompt (derivable hints; privileged)")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--budget", type=int, default=BUDGET_TOKENS, help="stored-memory cut in tokens")
    ap.add_argument("--prompt-budget", type=int, default=BUDGET_TOKENS,
                    help="budget stated in the prompt (default the training value, independent of --budget)")
    ap.add_argument("--max-tokens", type=int, default=320, help="generation cap per session")
    ap.add_argument("--writer-mode", choices=["free", "ops"], default="free",
                    help="ops: the writer emits edit operations applied by stalestream.ops (ablation S-b)")
    ap.add_argument("--prompt-variant", choices=sorted(LENGTH_VARIANTS), default="default",
                    help="length-instruction variant (prompted_1.7b_fit baseline); the policy prompt is 'default'")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    eps = [json.loads(l) for l in args.episodes.open()]
    if args.limit:
        eps = eps[: args.limit]
    lora_kw = dict(enable_lora=True, max_lora_rank=lora_cap(args.lora_r), max_loras=1) if args.lora else {}
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_len, seed=0,
              tensor_parallel_size=args.tp, **lora_kw)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("eval", 1, str(args.lora))
    mems, traces = run_writer(llm, sp, eps, budget=args.budget, lora_request=lora, teacher_hints=args.teacher_hints,
                              trace=True, variant=args.prompt_variant, prompt_budget=args.prompt_budget,
                              mode=args.writer_mode)
    with args.out.open("w") as f:
        for ep, m, t in zip(eps, mems, traces):
            f.write(json.dumps({"episode_id": ep["episode_id"], "arm": args.arm, "memory": m, "stream_sha": stream_sha(ep),
                                "sessions": t}) + "\n")


if __name__ == "__main__":
    main()
