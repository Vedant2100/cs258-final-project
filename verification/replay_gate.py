"""Replay gate (CPU; exit 1 on failure so a Slurm afterok chain stops).

Step 0 of the replay must equal the original run bitwise on reward_mean, loss and mean_completion_tokens, and on
grad_norm unless --grad-rtol is given (then |Δ grad_norm| / original <= rtol); steps 0-4 must pass the b1 replay
tolerance (verification/b1_replay_check.py).

  python verification/replay_gate.py ORIG_TRAIN_LOG REPLAY_TRAIN_LOG [--grad-rtol R]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig")
    ap.add_argument("replay")
    ap.add_argument("--grad-rtol", type=float, default=0.0)
    a = ap.parse_args()
    ot, nt = a.orig, a.replay
    o0, n0 = json.loads(open(ot).readline()), json.loads(open(nt).readline())
    keys = ["reward_mean", "loss", "grad_norm", "mean_completion_tokens"]
    grad_rel = abs(n0["grad_norm"] - o0["grad_norm"]) / abs(o0["grad_norm"])
    step0_ok = all(o0[k] == n0[k] for k in keys if k != "grad_norm") and grad_rel <= a.grad_rtol
    rep = subprocess.run([sys.executable, str(Path(__file__).with_name("b1_replay_check.py")), ot, nt],
                         capture_output=True, text=True)
    tol = json.loads(rep.stdout) if rep.returncode == 0 else {"error": rep.stderr.strip(), "reuse_ril": False}
    ok = step0_ok and tol.get("reuse_ril", False)
    print(json.dumps({"gate": "replay", "orig": ot, "replay": nt, "step0": {k: [o0[k], n0[k]] for k in keys},
                      "grad_norm_rel_diff": grad_rel, "grad_rtol": a.grad_rtol, "step0_ok": step0_ok, "mean_reward_diff": tol.get("mean_reward_diff"),
                      "steps_within": [s["within"] for s in tol.get("steps", [])], "pass": ok}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
