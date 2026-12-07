"""V12 at the budget-sweep points (STATUS 2026-12-06 preregistration): §8.2 / §8.12 comparisons with untrained and
fit_terse at three runs.

For b512, b1024 and b1024p and both readers, the original budget_sweep evaluation plus the reruns in
runs/ext/v12_budget/{r1,r2} enter the §9.4 bootstrap (stalestream.v12_report.compare, same function and draws) as
three pseudo-seeds of untrained and fit_terse; trained arms keep their three seeds. Phi-3.5 is parse-controlled
(primary "parsed"), Qwen3-4B uses all episodes. With no rerun files present, only the original rows are computed, which
must reproduce §8.2 (Qwen3-4B) and §8.12 (Phi-3.5). Also reports EM per run and the fresh stale measures of untrained
and fit_terse at each budget for every run (scripts h_stale_cause.py / h_overwrite.py through variant_report).

  python -m stalestream.v12_budget_report --runs RUNS --data DATA --out verification/out/v12_budget_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .phi_parsed import load
from .v12_report import compare, group, rerun_rows
from .variant_report import stale_measures

TAGS = ("b512", "b1024", "b1024p")
TRAINED = {"GRPO": "grpo_s{}", "DPO": "dpo_s{}", "iterDPO": "iterdpo_s{}"}
SINGLE = {"untrained": "prompted_1.7b", "fit": "prompted_1.7b_fit"}
PAIRS = [("GRPO", "untrained"), ("GRPO", "fit"), ("DPO", "fit"), ("iterDPO", "fit"), ("DPO", "untrained"),
         ("iterDPO", "untrained")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    E = a.runs / "ext"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4_fresh" / "test.jsonl"))}
    reruns = [r for r in ("r1", "r2") if (E / "v12_budget" / r).is_dir()]
    out = {"reruns": reruns}
    for tag in TAGS:
        for rd in ("qwen", "phi"):
            orig = load(E / "budget_sweep" / f"eval_{tag}_{rd}.jsonl", eps)
            G = {g: group([orig[p.format(s)] for s in range(3)], False) for g, p in TRAINED.items()}
            em = {}
            for g, arm in SINGLE.items():
                files = [orig[arm]] + rerun_rows([E / "v12_budget" / r / f"eval_{tag}_{rd}.jsonl" for r in reruns], eps, arm)
                G[g] = group(files, True)
                em[g] = [round(sum(x["qa_exact_match"] for x in f.values()) / len(f), 4) for f in files]
            out[f"{tag} {rd}"] = {"em_runs": em,
                                  "diffs": {f"{x} - {y}": compare(G, x, y, rd == "phi") for x, y in PAIRS}}
    for tag in TAGS:
        specs = []
        for g, arm in SINGLE.items():
            specs.append(f"{g}_orig={E / 'budget_sweep' / f'eval_{tag}_qwen.jsonl'}@{arm}")
            specs += [f"{g}_{r}={E / 'v12_budget' / r / f'eval_{tag}_qwen.jsonl'}@{arm}" for r in reruns]
        out[f"stale {tag} (fresh, Qwen3-4B)"] = stale_measures(repo, a.runs / "core", a.data / "v4_fresh", "test", specs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
