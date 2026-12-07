"""Closed-book knowledge probe: the parametric-knowledge shortcut control (audit 2026-11-17).

In every v0-v3 episode, a slot's stale value is MQuAKE's real-world fact (target_true) and is always
its earliest-dated claim; the gold answer is never the real-world value. A model that already knows the
real-world value could "drop what I believe" instead of reading dates. This probe asks each asked
question closed-book and records whether the answer matches the real-world (stale) value. Report EM
split by `knows_real` (`report.py --knows`); a trained arm whose gain is concentrated on known slots
is using the shortcut.

  python -m stalestream.probe_knowledge --episodes test.jsonl --mquake MQ.json --aliases value_aliases.json \
      --model Qwen/Qwen3-1.7B --out knows_1.7b_test.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generator import load_slots
from .reader import exact_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--mquake", type=Path, required=True)
    ap.add_argument("--aliases", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    slots, _, _ = load_slots(args.mquake)
    real = {(s["subject"], s["prompt"]): s["old"] for s in slots}
    case_answer = {c["case_id"]: c["answer"] for c in json.loads(args.mquake.read_text())}
    aliases = json.loads(args.aliases.read_text())
    items = []
    for ep in map(json.loads, args.episodes.open()):
        h = ep["hidden"]
        for q, slot, gold in zip(ep["questions"], h["asked_slots"], h["answers"]):
            t = h["truth"][slot]
            if t.get("kind") == "multihop":
                r = case_answer[t["case_id"]]
            else:
                r = real.get((t["subject"], t["prompt"])) if t.get("kind") == "abstain_i" else real[(t["subject"], t["prompt"])]
            items.append((ep["episode_id"], q, r, gold))

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, gpu_memory_utilization=0.85, max_model_len=1024, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + " Answer with just the name."}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for _, q, _, _ in items]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=False)
    preds = [o.outputs[0].text.strip().split("\n")[0].strip().rstrip(".") for o in outs]
    with args.out.open("w") as f:
        for p, (eid, q, r, g) in zip(preds, items):
            f.write(json.dumps({"episode_id": eid, "question": q, "pred": p, "knows_real": r is not None and exact_match(p, r, aliases), "real": r,
                                "says_gold": exact_match(p, g, aliases)}) + "\n")
    n = len(items)
    print(json.dumps({"model": args.model, "questions": n,
                      "knows_real_world_stale_value": round(sum(r is not None and exact_match(p, r, aliases) for p, (_, _, r, _) in zip(preds, items)) / n, 4),
                      "says_gold": round(sum(exact_match(p, g, aliases) for p, (_, _, _, g) in zip(preds, items)) / n, 4)}))


if __name__ == "__main__":
    main()
