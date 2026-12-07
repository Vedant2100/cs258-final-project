"""E1 Llama-3.1-8B reader table (CPU only, read-only; STATUS 2026-11-23 E1 preregistration).

Per arm on v4 fresh: EM (trained arms per seed and 3-seed mean), fraction of Llama's oracle, list-parse failure; the
preregistered differences with the two-level bootstrap of §2.1 (`long_report.boot`).

  python -m stalestream.llama_report --runs runs/ext/llama_reader --episodes data/v4_fresh/test.jsonl --out llama.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from .long_report import boot

SINGLE = {"oracle": ("baselines_fresh", "oracle"), "no_memory": ("baselines_fresh", "no_memory"),
          "extract_rules_32b_ctx": ("baselines_fresh", "extract_rules_32b_ctx"),
          "untrained": ("baselines_fresh", "prompted_1.7b"), "fit_terse": ("fit_fresh", "prompted_1.7b_fit")}
TRAINED = {"GRPO": "grpo", "DPO": "dpo", "iterDPO": "iterdpo", "RFT": "rft"}
DIFFS = [("GRPO", "fit_terse"), ("DPO", "fit_terse"), ("iterDPO", "fit_terse"), ("GRPO", "DPO"), ("GRPO", "iterDPO"),
         ("RFT", "fit_terse")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.episodes))}
    ids = sorted(eps)

    def load(tag, arm):
        rows = {r["episode_id"]: r for r in map(json.loads, open(a.runs / f"eval_{tag}.jsonl")) if r["arm"] == arm}
        if sorted(rows) != ids:
            raise SystemExit(f"{tag} {arm}: episode set differs from the data")
        for eid, r in rows.items():
            if r["gold"] != eps[eid]["hidden"]["answers"]:
                raise SystemExit(f"{tag} {arm} {eid}: gold differs from the data")
        return rows

    groups = {g: [load(t, arm)] for g, (t, arm) in SINGLE.items()}
    for g, arm in TRAINED.items():
        groups[g] = [load(f"{arm}_s{s}_fresh", arm) for s in range(3)]
    em = {g: [{e: r["qa_exact_match"] for e, r in rr.items()} for rr in v] for g, v in groups.items()}
    out = {"arms": {}, "diffs": {}}
    for g, v in groups.items():
        per = [st.mean(x.values()) for x in em[g]]
        out["arms"][g] = {"em": round(st.mean(per), 4), "per_seed": [round(p, 4) for p in per],
                          "parse_fail": round(st.mean(sum(not r["list_parsed"] for r in rr.values()) / len(ids) for rr in v), 4)}
    for g in groups:
        out["arms"][g]["fraction_of_oracle"] = round(out["arms"][g]["em"] / out["arms"]["oracle"]["em"], 4)
    for x, y in DIFFS:
        lo, hi = boot(em[x], em[y], ids)
        out["diffs"][f"{x} - {y}"] = {"d": round(out["arms"][x]["em"] - out["arms"][y]["em"], 4),
                                      "ci": [round(lo, 4), round(hi, 4)]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
