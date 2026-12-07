"""Node parity gate (advisor 2026-12-01; CPU, read-only).

Replay half: step 0 of the new node's 5-step replay must equal the original core GRPO seed-0 run bitwise on
reward_mean, loss, grad_norm and mean_completion_tokens; steps 0-4 must pass the b1 replay tolerance
(verification/b1_replay_check.py). Eval half: the new node's fresh eval of the same adapter must give the same EM
(Qwen3-4B and Phi-3.5) as the original, and the stored memories are compared per episode.

  python verification/node_gate_check.py ORIG_TRAIN_LOG NEW_TRAIN_LOG ORIG_RUN_DIR NEW_RUN_DIR
"""
from __future__ import annotations

import json
import statistics as st
import subprocess
import sys
from pathlib import Path


def rows(p):
    return {r["episode_id"]: r for r in map(json.loads, open(p))}


def main():
    ot, nt, od, nd = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    o0, n0 = json.loads(open(ot).readline()), json.loads(open(nt).readline())
    keys = ["reward_mean", "loss", "grad_norm", "mean_completion_tokens"]
    step0 = {k: [o0[k], n0[k]] for k in keys}
    step0_ok = all(o0[k] == n0[k] for k in keys)
    rep = subprocess.run([sys.executable, str(Path(__file__).with_name("b1_replay_check.py")), ot, nt],
                         capture_output=True, text=True)
    tol = json.loads(rep.stdout) if rep.returncode == 0 else {"error": rep.stderr.strip()}
    ev = {}
    for sfx in ("", "_phi"):
        a, b = rows(od / f"eval_grpo_fresh{sfx}.jsonl"), rows(nd / f"eval_grpo_fresh{sfx}.jsonl")
        if sorted(a) != sorted(b):
            raise SystemExit(f"eval{sfx}: episode sets differ")
        ea = st.mean(r["qa_exact_match"] for r in a.values())
        eb = st.mean(r["qa_exact_match"] for r in b.values())
        ev["qwen" if not sfx else "phi"] = {
            "em": [round(ea, 4), round(eb, 4)], "em_equal": ea == eb,
            "memory_identical_episodes": sum(a[i]["memory"] == b[i]["memory"] for i in a), "episodes": len(a),
            "em_differs_episodes": sum(a[i]["qa_exact_match"] != b[i]["qa_exact_match"] for i in a)}
    ok = step0_ok and tol.get("reuse_ril", False) and all(v["em_equal"] for v in ev.values())
    print(json.dumps({"step0": step0, "step0_bitwise": step0_ok, "replay_tolerance": tol, "eval": ev, "gate_pass": ok},
                     indent=1))


if __name__ == "__main__":
    main()
