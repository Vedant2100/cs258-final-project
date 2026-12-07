"""Replay gate, rule v2 (STATUS 2026-12-05; CPU; exit 1 on failure so a Slurm afterok chain stops).

The core runs logged no per-sample data, so the sample-level checks compare two replays at the current code that
both dump step 0 per sample (grpo.py --dump-step0): a reference replay with default flags (REF) and the gated
configuration (GATED). The original core log is used for the step-level checks.

At step 0, between REF and GATED:
1. every writer completion is identical per sample (sha256 of all of the sample's generated token ids);
2. every sample whose reward differs has a different reader answer text and an identical reader prompt;
3. at most 2 flipped question answers out of samples x questions (reward = EM over the sample's questions, so a
   sample's flips = |reward difference| x its question count).
Against the original core log, for both REF and GATED:
4. step 0 mean_completion_tokens equal, step 0 reward_mean within 2 / (samples x questions), and steps 0-4 within the
   b1 replay tolerance (verification/b1_replay_check.py).
Loss and grad_norm are not gated when a reward flips (a flipped reward changes the advantages); they are reported.

  python verification/replay_gate_v2.py ORIG_LOG REF_DIR GATED_DIR --questions 8
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def b1(orig, log):
    rep = subprocess.run([sys.executable, str(Path(__file__).with_name("b1_replay_check.py")), orig, log],
                         capture_output=True, text=True)
    return json.loads(rep.stdout) if rep.returncode == 0 else {"error": rep.stderr.strip(), "reuse_ril": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig")
    ap.add_argument("ref", type=Path)
    ap.add_argument("gated", type=Path)
    ap.add_argument("--questions", type=int, default=8)
    a = ap.parse_args()
    A = [json.loads(l) for l in open(a.ref / "step0_samples.jsonl")]
    B = [json.loads(l) for l in open(a.gated / "step0_samples.jsonl")]
    res = {"gate": "replay_v2", "orig": a.orig, "ref": str(a.ref), "gated": str(a.gated), "samples": len(A)}
    same_n = len(A) == len(B) and [x["episode_id"] for x in A] == [x["episode_id"] for x in B]
    res["c1_completions_identical"] = same_n and all(x["completion_sha"] == y["completion_sha"] for x, y in zip(A, B))
    diff = [(x, y) for x, y in zip(A, B) if x["reward"] != y["reward"]]
    res["c2_reward_diffs_explained"] = all(x["reader_text"] != y["reader_text"] and x["reader_prompt_sha"] == y["reader_prompt_sha"]
                                           for x, y in diff)
    flips = sum(round(abs(x["reward"] - y["reward"]) * a.questions) for x, y in diff)
    total = len(A) * a.questions
    res["c3_flipped_answers"] = flips
    res["c3_ok"] = flips <= 2
    o0 = json.loads(open(a.orig).readline())
    res["c4"] = {}
    ok4 = True
    for name, d in (("ref", a.ref), ("gated", a.gated)):
        n0 = json.loads(open(d / "train_log.jsonl").readline())
        t = b1(a.orig, str(d / "train_log.jsonl"))
        r = {"tokens_equal": n0["mean_completion_tokens"] == o0["mean_completion_tokens"],
             "reward_mean_diff_units": round(abs(n0["reward_mean"] - o0["reward_mean"]) * total, 3),
             "steps_within": [s["within"] for s in t.get("steps", [])], "b1_ok": t.get("reuse_ril", False),
             "loss": [o0["loss"], n0["loss"]], "grad_norm": [o0["grad_norm"], n0["grad_norm"]]}
        r["ok"] = r["tokens_equal"] and r["reward_mean_diff_units"] <= 2 and r["b1_ok"]
        res["c4"][name] = r
        ok4 &= r["ok"]
    res["pass"] = bool(res["c1_completions_identical"] and res["c2_reward_diffs_explained"] and res["c3_ok"] and ok4)
    print(json.dumps(res))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
