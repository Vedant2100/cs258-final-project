"""Figure 4 inputs with untrained and fit_terse at three runs at every budget (V12, RESULTS §9.4 and §9.12).

Copies report/figures_data.json to report/figures_data_v12.json with the budget_sweep_fresh untrained and fit_terse
entries replaced by their three runs: at 160 the core run plus the V12 reruns (report/figure1_ci_v12 inputs, via
stalestream.v12_report), at 512 and 1,024 the §8.2 run plus runs/ext/v12_budget/{r1,r2} (Qwen3-4B, fresh). Trained
arms are unchanged. Then draw with stalestream.plot_report into figures/v12/.

  python -m stalestream.fig4_v12 --runs RUNS --data DATA
  python -m stalestream.plot_report --data report/figures_data_v12.json --out-dir figures/v12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .phi_parsed import load
from .v12_report import RERUNS


def em(f):
    return round(sum(r["qa_exact_match"] for r in f.values()) / len(f), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4_fresh" / "test.jsonl"))}
    C, E = a.runs / "core", a.runs / "ext"
    d = json.loads((repo / "report" / "figures_data.json").read_text())
    b = d["budget_sweep_fresh"]
    for name, arm, core in (("untrained", "prompted_1.7b", C / "baselines_fresh" / "eval_fresh.jsonl"),
                            ("fit_terse", "prompted_1.7b_fit", C / "fit_fresh" / "eval_fresh.jsonl")):
        runs = [[em(load(core, eps, arm)[arm])]
                + [em(load(E / "v12_reruns" / r / "eval_writers.jsonl", eps, arm)[arm]) for r in RERUNS]]
        for tag in ("b512", "b1024"):
            runs.append([em(load(E / "budget_sweep" / f"eval_{tag}_qwen.jsonl", eps, arm)[arm])]
                        + [em(load(E / "v12_budget" / r / f"eval_{tag}_qwen.jsonl", eps, arm)[arm]) for r in ("r1", "r2")])
        b["arms"][name] = runs
    b["source_v12"] = "untrained and fit_terse: three runs at every budget (stalestream.fig4_v12)"
    (repo / "report" / "figures_data_v12.json").write_text(json.dumps(d, indent=1) + "\n")
    print(json.dumps({k: b["arms"][k] for k in ("untrained", "fit_terse")}))


if __name__ == "__main__":
    main()
