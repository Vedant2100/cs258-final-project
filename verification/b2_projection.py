"""b2 probe decision (STATUS 2026-12-01 b2 design; owner "queue them all", relayed 2026-12-03: proceed automatically
if the projected total is <= 180 GPU-h, else stop for the owner). CPU only.

Reads the 5-step probe at B = 1,024 (seed 0, no evals). Step time = median t_step of steps 1-4 (step 0 includes
warm-up). Projection: 2 GPUs x 3 seeds x 300 steps x (t_1024 + t_512) / 3600, with t_512 = t_1024 x 3.2 / 6.4 (the
design's prior ratio, since 512 is not probed), plus evaluations: each GRPO@B run's val / test / fresh evaluation at
B, and b2_eval.sh (GRPO@160 at B and untrained / fit_terse x 3 runs at B, both readers), taken as 1.5 GPU-h per
GRPO@B run and 6 GPU-h for b2_eval. Exit 0 if the total is <= the limit, else 5.

  python verification/b2_projection.py runs/ext/probe_b2_b1024/train_log.jsonl --limit 180
"""
import argparse
import json
import statistics as st
import sys

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--limit", type=float, default=180.0)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.log)]
if len(rows) < 5:
    print(json.dumps({"error": f"probe has {len(rows)} steps, expected 5"}))
    sys.exit(5)
t1024 = st.median(r["t_step"] for r in rows[1:5])
t512 = t1024 * 3.2 / 6.4
train = 2 * 3 * 300 * (t1024 + t512) / 3600
evals = 6 * 1.5 + 6.0
total = train + evals
out = {"t_step_1024": round(t1024, 2), "t_step_512_projected": round(t512, 2), "train_gpu_h": round(train, 1),
       "eval_gpu_h": evals, "total_gpu_h": round(total, 1), "limit": a.limit, "proceed": total <= a.limit,
       "probe_mean_completion_tokens": round(st.mean(r["mean_completion_tokens"] for r in rows), 1)}
print(json.dumps(out))
sys.exit(0 if out["proceed"] else 5)
