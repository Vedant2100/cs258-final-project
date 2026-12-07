"""Figure 1 inputs with the single-config arms at three runs (V12, RESULTS §9.4).

Writes (1) a report file in the plot_results.py format where untrained, fit_terse and the 32B pipeline (unbounded)
carry their three runs as seeds (original run plus the two V12 reruns), every trained arm its three seeds, and
no_memory and oracle their single run, from the stored fresh eval files with the
Qwen3-4B reader, and (2) the right-panel intervals: every arm against fit_terse with the V12 two-level bootstrap
(stalestream.v12_report.compare, the same function and draws as §9.4), plus the same comparison per question category
(episode value = mean EM over that category's questions), with the single-run original alongside.

  python -m stalestream.fig1_v12 --runs RUNS --data DATA --report-out R.jsonl --ci-out CI.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .phi_parsed import load
from .v12_report import CORE, RERUNS, compare, group, rerun_rows

CATS = ("stable", "multihop", "conflict", "abstain")


def catfile(f, c):
    out = {}
    for i, r in f.items():
        h = [x for x, k in zip(r["hits"], r["categories"]) if k == c]
        out[i] = {"qa_exact_match": sum(h) / len(h)}
    return out


def summary(arm, files, ref_key, ci):
    per_seed = [sum(r["qa_exact_match"] for r in f.values()) / len(f) for f in files]
    cat = {}
    for c in CATS:
        vals = [h for f in files for r in f.values() for h, k in zip(r["hits"], r["categories"]) if k == c]
        cat[c] = sum(vals) / len(vals)
    row = {"arm": arm, "seeds": len(files), "em_per_seed": per_seed, "em_mean": sum(per_seed) / len(per_seed),
           "em_by_category": cat}
    if ci is not None:
        row[ref_key] = {"seed_and_episode": ci}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--report-out", type=Path, required=True)
    ap.add_argument("--ci-out", type=Path, required=True)
    a = ap.parse_args()
    C, V = a.runs / "core", a.runs / "ext" / "v12_reruns"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4_fresh" / "test.jsonl"))}
    G = {g: group([load(C / d.format(s) / f"eval_{arm}_fresh.jsonl", eps, arm)[arm] for s in range(3)], False)
         for g, (d, arm) in CORE.items()}
    for k, arm, path in (("untrained", "prompted_1.7b", C / "baselines_fresh" / "eval_fresh.jsonl"),
                         ("fit", "prompted_1.7b_fit", C / "fit_fresh" / "eval_fresh.jsonl")):
        G[k] = group([load(path, eps, arm)[arm]] + rerun_rows([V / r / "eval_writers.jsonl" for r in RERUNS], eps, arm),
                     True)
    ci = {}
    for x in ("GRPO", "DPO", "iterDPO", "RFT", "untrained"):
        n = compare(G, x, "fit", False)["v12"]["all"]
        ci[x] = [n["d"], n["ci"][0], n["ci"][1]]
    base = load(C / "baselines_fresh" / "eval_fresh.jsonl", eps)
    for k in ("no_memory", "oracle"):
        G[k] = group([base[k]], True)
    pipe = "extract_rules_32b_ctx_unbounded"
    G["extract_rules_32b_ctx"] = group([load(a.runs / "ext" / "matched_pipelines" / "fresh" / "eval_fresh.jsonl", eps)[pipe]]
                                       + rerun_rows([V / r / "eval_pipes.jsonl" for r in RERUNS], eps, pipe), True)
    per_cat = {}
    for c in CATS:
        Gc = {k: {s: [catfile(f, c) for f in v[s]] for s in ("orig", "all")} for k, v in G.items()
              if k in ("GRPO", "DPO", "iterDPO", "RFT", "untrained", "fit")}
        for x in ("GRPO", "DPO", "iterDPO", "RFT", "untrained"):
            r = compare(Gc, x, "fit", False)
            per_cat[f"{x} - fit_terse ({c})"] = {"orig": r["orig"]["all"], "v12": r["v12"]["all"]}
    names = {"untrained": "prompted_1.7b", "fit": "prompted_1.7b_fit"}
    ref_key = "vs_prompted_1.7b_fit"
    with a.report_out.open("w") as f:
        for g in ("no_memory", "untrained", "fit", "GRPO", "DPO", "iterDPO", "RFT", "extract_rules_32b_ctx", "oracle"):
            f.write(json.dumps(summary(names.get(g, g), G[g]["all"], ref_key, ci.get(g))) + "\n")
    a.ci_out.write_text(json.dumps({"source": "stalestream.fig1_v12: V12 two-level bootstrap (RESULTS §9.4), fit_terse and "
                                              "untrained at three runs, fresh, Qwen3-4B",
                                    "arms": {("prompted_1.7b" if k == "untrained" else k): v for k, v in ci.items()},
                                    "per_category_vs_fit_terse": per_cat},
                                   indent=1) + "\n")
    print(json.dumps(ci))


if __name__ == "__main__":
    main()
