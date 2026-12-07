"""CPU test: the TRL-signature MemoryReward reproduces stored core rewards (advisor 2026-12-06).

(1) Step-0 training samples: the two replay-gate v2 dumps (runs/ext/v2_replay_{ref,saveat}_s0/step0_samples.jsonl,
32 GRPO samples each, core configuration, b25f6b8) store each sample's reader answer text and the reward GRPO
computed. MemoryReward scores the stored reader text against the episode's questions and gold answers
(data/v4/train_2s.jsonl, value aliases); it must equal the stored reward. The dumps store hashes, not the memory text,
so this part checks the parsing and scoring half.
(2) Stored fresh evaluations of the core writers (GRPO s0-s2, fit_terse, untrained; runs/core/.../eval_*_fresh.jsonl,
300 episodes each, Qwen3-4B reader): MemoryReward.memory() applied to the last session's raw writer output must give
the stored memory (the cleaning and 160-token cut), and MemoryReward called with the TRL signature on that raw output,
with the reader stubbed to return the stored parsed answers for the prompt it receives (a parse_answers lookup, since
the raw reader text is not stored and re-rendering parsed answers as JSON maps '' to "unknown"), must give the stored
episode EM. A file without writer traces falls back to the stored memory (reported per arm).
The reader prompt is built with the training prompt (reader.reader_prompts); a live reader call is not part of this
CPU test.

  HF_HUB_OFFLINE=1 python verification/env_reward_test.py ~/stalestream-data/node_full ~/stalestream-data/node/runs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stalestream.env.reward as reward_mod
from stalestream.env import MemoryReward
from stalestream.reader import parse_answers, reader_prompts


def main():
    full, runs = Path(sys.argv[1]), Path(sys.argv[2])
    D = full / "data" / "v4"
    eps = {e["episode_id"]: e for e in map(json.loads, open(D / "train_2s.jsonl"))}
    R = MemoryReward(aliases=D / "value_aliases.json", reader_fn=lambda p: [""] * len(p))
    out = {"step0": {}, "fresh": {}}
    for name in ("v2_replay_ref_s0", "v2_replay_saveat_s0"):
        rows = [json.loads(l) for l in open(full / "runs" / "ext" / name / "step0_samples.jsonl")]
        qs = [eps[r["episode_id"]]["questions"] for r in rows]
        gs = [eps[r["episode_id"]]["hidden"]["answers"] for r in rows]
        got = R.score_texts([r["reader_text"] for r in rows], qs, gs)
        match = sum(abs(a - r["reward"]) < 1e-9 for a, r in zip(got, rows))
        out["step0"][name] = {"samples": len(rows), "reward_match": match}
    files = {**{f"grpo_s{s}": runs / "core" / f"grpo_lr3e-5_s{s}" / "eval_grpo_fresh.jsonl" for s in range(3)},
             "fit_terse": runs / "core" / "fit_fresh" / "eval_fresh.jsonl",
             "untrained": runs / "core" / "baselines_fresh" / "eval_fresh.jsonl"}
    arm_of = {"fit_terse": "prompted_1.7b_fit", "untrained": "prompted_1.7b"}
    for tag, path in files.items():
        if not path.exists():
            out["fresh"][tag] = {"missing": str(path)}
            continue
        rows = [r for r in map(json.loads, open(path)) if tag.startswith("grpo") or r["arm"] == arm_of[tag]]
        traced = all("trace" in r for r in rows)
        raws = [r["trace"][-1]["raw"] for r in rows] if traced else [r["memory"] for r in rows]
        R.clean_completions = traced
        mem_ok = sum(R.memory(x) == r["memory"] for x, r in zip(raws, rows))
        qs = [r.get("questions") or [f"q{i}" for i in range(len(r["gold"]))] for r in rows]
        want = {p: f"stored-{k}" for k, p in enumerate(reader_prompts(R.tok, [r["memory"] for r in rows], qs))}
        stored = {f"stored-{k}": r["preds"] for k, r in enumerate(rows)}
        R.reader_fn = lambda prompts: [want[p] for p in prompts]
        reward_mod.parse_answers = lambda text, n: stored[text]
        got = R(prompts=[""] * len(rows), completions=raws, questions=qs, answers=[r["gold"] for r in rows])
        reward_mod.parse_answers = parse_answers
        em_ok = sum(abs(a - r["qa_exact_match"]) < 1e-9 for a, r in zip(got, rows))
        out["fresh"][tag] = {"episodes": len(rows), "memory_from": "last raw output" if traced else "stored memory",
                             "memory_match": mem_ok, "reward_match": em_ok}
    s0 = all(v["reward_match"] == v["samples"] for v in out["step0"].values())
    fr = [v for v in out["fresh"].values() if "missing" not in v]
    out["pass"] = s0 and bool(fr) and all(v["reward_match"] == v["episodes"] for v in fr)
    out["memory_match_rate"] = round(sum(v["memory_match"] for v in fr) / max(1, sum(v["episodes"] for v in fr)), 4)
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
