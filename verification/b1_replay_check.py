"""b1 amendment 2: replay check of the reader-in-loop GRPO seed 0 at the current commit (CPU, read-only).

Compares the first 5 steps of the replay's train_log.jsonl with the original core run, with the tolerance fixed in
STATUS before the replay ran: every step |Δ reward_mean| ≤ 0.10, |Δ mean_completion_tokens| ≤ 10% of the original,
|Δ frac_truncated| ≤ 0.10, and the 5-step mean reward within 0.05. Loss and grad norm are printed, not used.

  python verification/b1_replay_check.py runs/core/grpo_lr3e-5_s0/train_log.jsonl runs/ext/b1_replay_s0/train_log.jsonl
"""
from __future__ import annotations

import json
import statistics as st
import sys


def main():
    orig = [json.loads(l) for l in open(sys.argv[1])][:5]
    rep = [json.loads(l) for l in open(sys.argv[2])][:5]
    if len(rep) < 5:
        raise SystemExit(f"replay has {len(rep)} steps, need 5")
    rows, ok = [], True
    for o, r in zip(orig, rep):
        dr = r["reward_mean"] - o["reward_mean"]
        dt = (r["mean_completion_tokens"] - o["mean_completion_tokens"]) / o["mean_completion_tokens"]
        df = r["frac_truncated"] - o["frac_truncated"]
        step_ok = abs(dr) <= 0.10 and abs(dt) <= 0.10 and abs(df) <= 0.10
        ok &= step_ok
        rows.append({"step": o["step"], "reward": [round(o["reward_mean"], 4), round(r["reward_mean"], 4)],
                     "tokens": [round(o["mean_completion_tokens"], 1), round(r["mean_completion_tokens"], 1)],
                     "frac_truncated": [round(o["frac_truncated"], 3), round(r["frac_truncated"], 3)],
                     "loss": [o["loss"], r["loss"]], "grad_norm": [round(o["grad_norm"], 4), round(r["grad_norm"], 4)],
                     "within": step_ok})
    dm = st.mean(r["reward_mean"] for r in rep) - st.mean(o["reward_mean"] for o in orig)
    ok &= abs(dm) <= 0.05
    print(json.dumps({"steps": rows, "mean_reward_diff": round(dm, 4), "reuse_ril": ok}, indent=1))


if __name__ == "__main__":
    main()
