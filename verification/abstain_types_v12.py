"""Abstain questions split by type (RESULTS §2 table) with untrained and fit_terse at three runs (V12).

Type i: the fact was never stated; type ii: it was stated only by the unreliable source; the gold answer is "unknown"
for both. Per eval file: share of the 150 questions of each type answered correctly (EM hit), on the fresh split with
the Qwen3-4B reader. Files: the original evaluation and the two V12 reruns of untrained and fit_terse, and the stored
fresh evaluation of every trained seed (for reference; must reproduce the §2 table).

  python verification/abstain_types_v12.py RUNS DATA > verification/out/abstain_types_v12.json
"""
import json
import sys
from pathlib import Path

RUNS, DATA = Path(sys.argv[1]), Path(sys.argv[2])
eps = {e["episode_id"]: e for e in map(json.loads, open(DATA / "v4_fresh" / "test.jsonl"))}


def rates(path, arm):
    hit = {"i": [], "ii": []}
    for r in map(json.loads, open(path)):
        if r["arm"] != arm:
            continue
        t = eps[r["episode_id"]]["hidden"]["abstain"]["type"]
        k = r["categories"].index("abstain")
        hit[t].append(bool(r["hits"][k]))
    return {t: round(sum(v) / len(v), 3) for t, v in hit.items()} | {"n": {t: len(v) for t, v in hit.items()}}


C, V = RUNS / "core", RUNS / "ext" / "v12_reruns"
out = {}
for name, arm, orig in (("untrained", "prompted_1.7b", C / "baselines_fresh" / "eval_fresh.jsonl"),
                        ("fit_terse", "prompted_1.7b_fit", C / "fit_fresh" / "eval_fresh.jsonl")):
    out[name] = [rates(p, arm) for p in [orig] + [V / r / "eval_writers.jsonl" for r in ("r1", "r2")]]
for name, d, arm in (("GRPO", "grpo_lr3e-5_s{}", "grpo"), ("DPO", "dpo_lr5e-5_ep3_s{}", "dpo"),
                     ("iterDPO", "iterdpo_lr5e-5_ep3_b0.1_s{}", "iterdpo")):
    out[name] = [rates(C / d.format(s) / f"eval_{arm}_fresh.jsonl", arm) for s in range(3)]
print(json.dumps(out, indent=1))
