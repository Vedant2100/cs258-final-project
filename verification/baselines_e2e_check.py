"""Pass check for the one-command baselines end-to-end run (STATUS 2026-12-06 preregistration, job 334570).

Rule (fixed before the run): every rule-arm memory equals the stored fresh memory exactly; every rule arm's EM is within
the V12 reader run-to-run spread of its stored EM (the largest Qwen3-4B fresh range among the V12 single-config arms,
verification/out/v12_report.json); untrained and fit_terse EM fall inside the range of their three stored runs.

  python verification/baselines_e2e_check.py E2E_DIR RUNS > verification/out/baselines_e2e_check.json
"""
import json
import sys
from pathlib import Path

E2E, RUNS = Path(sys.argv[1]), Path(sys.argv[2])
ROOT = Path(__file__).resolve().parents[1]
v12 = json.loads((ROOT / "verification/out/v12_report.json").read_text())
spread = v12["v4 fresh b160 (§2.1, §4, §8.2 row 160, §9.1, §9.2, §9.3)"]["qwen"]["spread"]
tol = max(v["range"] for v in spread.values())
new = {}
for r in map(json.loads, open(E2E / "eval.jsonl")):
    new.setdefault(r["arm"], {})[r["episode_id"]] = r
stored = {}
for r in map(json.loads, open(RUNS / "core/baselines_fresh/eval_fresh.jsonl")):
    stored.setdefault(r["arm"], {})[r["episode_id"]] = r
em = lambda rows: sum(x["qa_exact_match"] for x in rows.values()) / len(rows)
out = {"tolerance_em": tol, "rule_arms": {}, "prompted": {}}
ok = True
for arm in ("oracle", "no_memory", "write_all", "newest_wins", "symbolic", "bm25"):
    if arm not in stored:
        out["rule_arms"][arm] = {"em_new": round(em(new[arm]), 4), "stored": "not in the stored fresh file"}
        continue
    same_mem = sum(new[arm][i]["memory"] == stored[arm][i]["memory"] for i in stored[arm])
    same_ans = sum(new[arm][i]["preds"] == stored[arm][i]["preds"] for i in stored[arm])
    d = em(new[arm]) - em(stored[arm])
    passed = same_mem == len(stored[arm]) and abs(d) <= tol
    ok &= passed
    out["rule_arms"][arm] = {"episodes": len(stored[arm]), "memory_equal": same_mem, "answers_equal": same_ans,
                             "em_new": round(em(new[arm]), 4), "em_stored": round(em(stored[arm]), 4),
                             "em_diff": round(d, 4), "pass": passed}
for name, arm in (("untrained", "prompted_1.7b"), ("fit", "prompted_1.7b_fit")):
    runs = spread[name]["em"]
    e = round(em(new[arm]), 4)
    passed = min(runs) <= e <= max(runs)
    ok &= passed
    out["prompted"][arm] = {"em_new": e, "stored_runs": runs, "pass": passed}
out["pass"] = ok
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
