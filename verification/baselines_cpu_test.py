"""CPU test: the rule arms of scripts/run_baselines.sh rebuild the stored fresh-split memories exactly.

Compares stalestream.baselines.arm_memory on data/v4_fresh/test.jsonl with the memories stored by the core baseline
evaluation (runs/core/baselines_fresh/eval_fresh.jsonl) for every rule arm present there.

  HF_HUB_OFFLINE=1 python verification/baselines_cpu_test.py ~/stalestream-data/node_full ~/stalestream-data/node/runs
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stalestream.baselines import RULE_ARMS, Grammar, arm_memory
from stalestream.generator import load_slots


def main():
    full, runs = Path(sys.argv[1]), Path(sys.argv[2])
    slots, _, _ = load_slots(full / "data" / "MQuAKE-CF-3k-v2.json")
    g = Grammar([s["prompt"] for s in slots])
    eps = {e["episode_id"]: e for e in map(json.loads, open(full / "data" / "v4_fresh" / "test.jsonl"))}
    ok, n = Counter(), Counter()
    for r in map(json.loads, open(runs / "core" / "baselines_fresh" / "eval_fresh.jsonl")):
        if r["arm"] in RULE_ARMS:
            n[r["arm"]] += 1
            ok[r["arm"]] += arm_memory(r["arm"], eps[r["episode_id"]], g) == r["memory"]
    out = {"arms": {a: {"episodes": n[a], "memory_match": ok[a]} for a in n}, "pass": bool(n) and ok == n}
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
