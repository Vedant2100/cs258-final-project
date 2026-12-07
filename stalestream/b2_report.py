"""b2 report: GRPO trained at 512 and 1,024-token budgets (STATUS 2026-12-01 b2 design, 2026-12-03 b2 implementation;
audit 2 G1, G6, G7; CPU only, read-only).

At each B in {512, 1024} on v4 fresh: GRPO@B s0-s2 (runs/ext/grpo_b2_b<B>_lr3e-5_s*, evaluated at B by
grpo_writer.sh), GRPO@160 s0-s2 rewritten at B with the prompt stating B, untrained@B and fit_terse@B with 3 runs
each (runs/ext/b2_eval; fit_terse keeps the 160-token variant, not re-selected at B, G6). Per arm and seed or run,
Qwen3-4B and Phi-3.5: EM and per category; duplicate-line share, generation-cap share (cap 2B), correct values per
100 stored tokens (variant_report.rep_measures); stale-only (§2.8 helper). Comparisons with the §2.1 two-level
bootstrap (4,000 draws, seed 0), Phi on the episodes parsed by every compared file (phi_parsed.parsed_ids):
GRPO@B − untrained@B, GRPO@B − fit_terse@B, GRPO@B − GRPO@160-at-B. G6 disclosure numbers: writer tokens per
training step (mean completion tokens x samples per step, from train_log) for GRPO@B against core GRPO@160.

  python -m stalestream.b2_report --runs runs --data data --out b2.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from .long_report import boot
from .matched_report import rows
from .phi_parsed import parsed_ids
from .variant_report import rep_measures, stale_measures

BUDGETS = [512, 1024]


def diff(A, B, ids):
    ea = [{i: f[i]["qa_exact_match"] for i in ids} for f in A]
    eb = [{i: f[i]["qa_exact_match"] for i in ids} for f in B]
    d = st.mean(st.mean(e.values()) for e in ea) - st.mean(st.mean(e.values()) for e in eb)
    lo, hi = boot(ea, eb, ids)
    return {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    C, E = a.runs / "core", a.runs / "ext"
    V = E / "b2_eval"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4_fresh" / "test.jsonl"))}
    al = json.loads((a.data / "v4" / "value_aliases.json").read_text())
    ids = sorted(eps)
    out = {"budgets": {}, "g6_writer_tokens_per_step": {}}
    core_log = [json.loads(l) for s in range(3) for l in open(C / f"grpo_lr3e-5_s{s}" / "train_log.jsonl")]
    out["g6_writer_tokens_per_step"]["core_160"] = round(st.mean(r["mean_completion_tokens"] for r in core_log) * 32, 1)
    for B in a.budgets:
        res = {}
        for rd, sfx in (("qwen", ""), ("phi", "_phi")):
            G = {"GRPO@B": [rows(E / f"grpo_b2_b{B}_lr3e-5_s{s}" / f"eval_grpo_fresh{sfx}.jsonl") for s in range(3)],
                 "GRPO@160_at_B": [rows(V / f"eval_b{B}_k1_{rd}.jsonl", f"grpo160_s{s}") for s in range(3)],
                 "untrained@B": [rows(V / f"eval_b{B}_k{k}_{rd}.jsonl", "prompted_1.7b") for k in (1, 2, 3)],
                 "fit_terse@B": [rows(V / f"eval_b{B}_k{k}_{rd}.jsonl", "prompted_1.7b_fit") for k in (1, 2, 3)]}
            for g, v in G.items():
                for x in v:
                    if sorted(x) != ids or any(x[e]["gold"] != eps[e]["hidden"]["answers"] for e in ids):
                        raise SystemExit(f"b{B} {rd} {g}: episodes or gold differ from the data")
            t = {"arms": {g: [rep_measures(x, 2 * B, eps, al, B) for x in v] for g, v in G.items()}, "diffs": {}}
            for y in ("untrained@B", "fit_terse@B", "GRPO@160_at_B"):
                use = parsed_ids(G["GRPO@B"] + G[y]) if rd == "phi" else ids
                t["diffs"][f"GRPO@B - {y}"] = diff(G["GRPO@B"], G[y], use)
            res[rd] = t
        specs = [f"grpoB_s{s}={E / f'grpo_b2_b{B}_lr3e-5_s{s}' / 'eval_grpo_fresh.jsonl'}" for s in range(3)]
        specs += [f"grpo160_s{s}={V / f'eval_b{B}_k1_qwen.jsonl'}@grpo160_s{s}" for s in range(3)]
        specs += [f"fit_k{k}={V / f'eval_b{B}_k{k}_qwen.jsonl'}@prompted_1.7b_fit" for k in (1, 2, 3)]
        res["stale"] = stale_measures(repo, C, a.data / "v4_fresh", "test", specs)
        log = [json.loads(l) for s in range(3) for l in open(E / f"grpo_b2_b{B}_lr3e-5_s{s}" / "train_log.jsonl")]
        out["g6_writer_tokens_per_step"][f"b{B}"] = round(st.mean(r["mean_completion_tokens"] for r in log) * 32, 1)
        out["budgets"][str(B)] = res
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({B: {rd: out["budgets"][B][rd]["diffs"] for rd in ("qwen", "phi")} for B in out["budgets"]}, indent=1))


if __name__ == "__main__":
    main()
