"""S2 memory-budget report (STATUS 2026-12-01 preregistration; 2026-12-03 audit 2 G1, G3, G7; CPU only, read-only).

For each B in {80, 320, 640, 1280} on v4 fresh (runs/ext/s2_budgets): untrained and fit_terse with 3 runs each
(pseudo-seeds), GRPO / DPO / iterDPO s0-s2. Per arm and seed or run, Qwen3-4B and Phi-3.5: EM overall and per
category; truncation rate and raw tokens (writer traces); duplicate lines (share of sessions with any duplicate and
mean grpo.dup_share, via variant_report.rep_measures); generation-cap share (cap 2B); correct values per 100 stored
tokens and coverage of asked slots (diagnostics); stale-only and late-stale replaced (§2.8 helpers). Comparisons per
B with the §2.1 two-level bootstrap (seeds or runs within arm, episodes jointly, 4,000 draws, seed 0), Qwen3-4B and
Phi-3.5 on the episodes parsed by every compared file (phi_parsed.parsed_ids): GRPO − untrained, GRPO − fit_terse,
DPO − fit_terse, iterDPO − fit_terse, GRPO − DPO. The G3 parity record from progress.log is copied. The curve over
B in {80, 160, 320, 512, 640, 1024, 1280} quotes 160 / 512 / 1024 from §8.2 and marks them; no curve fit is reported.

  python -m stalestream.s2_report --runs runs --data data --out s2.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from .diagnostics import episode_diagnostics
from .long_report import boot
from .matched_report import rows
from .phi_parsed import parsed_ids
from .variant_report import rep_measures, stale_measures

BUDGETS = [80, 320, 640, 1280]
TRAINED = {"GRPO": "grpo_s{}", "DPO": "dpo_s{}", "iterDPO": "iterdpo_s{}"}
PAIRS = [("GRPO", "untrained"), ("GRPO", "fit_terse"), ("DPO", "fit_terse"), ("iterDPO", "fit_terse"), ("GRPO", "DPO")]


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
    R = a.runs / "ext" / "s2_budgets"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4_fresh" / "test.jsonl"))}
    al = json.loads((a.data / "v4" / "value_aliases.json").read_text())
    ids = sorted(eps)
    out = {"parity": [json.loads(l) for l in open(R / "progress.log") if l.startswith('{"parity')],
           "max_len": json.loads((R / "max_len.json").read_text()), "budgets": {}}
    for B in a.budgets:
        res = {}
        for rd in ("qwen", "phi"):
            f = {k: R / f"eval_b{B}_k{k}_{rd}.jsonl" for k in (1, 2, 3)}
            G = {"untrained": [rows(f[k], "prompted_1.7b") for k in (1, 2, 3)],
                 "fit_terse": [rows(f[k], "prompted_1.7b_fit") for k in (1, 2, 3)]}
            for g, pat in TRAINED.items():
                G[g] = [rows(f[1], pat.format(s)) for s in range(3)]
            for g, v in G.items():
                for x in v:
                    if sorted(x) != ids or any(x[e]["gold"] != eps[e]["hidden"]["answers"] for e in ids):
                        raise SystemExit(f"b{B} {rd} {g}: episodes or gold differ from the data")
            t = {"arms": {}, "diffs": {}}
            for g, v in G.items():
                per = []
                for x in v:
                    m = rep_measures(x, 2 * B, eps, al, B)
                    tr = [s_ for r in x.values() for s_ in (r.get("trace") or [])]
                    cats = {}
                    for r in x.values():
                        for h, c in zip(r["hits"], r["categories"]):
                            cats.setdefault(c, []).append(h)
                    cov = num = 0
                    for e, r in x.items():
                        n_, d_ = episode_diagnostics(eps[e], r, al, budget=B).get("A.coverage[all]", (0, 0))
                        cov, num = cov + n_, num + d_
                    m.update({"per_category": {c: round(st.mean(h), 4) for c, h in sorted(cats.items())},
                              "truncation_rate": round(st.mean(s_["raw_tokens"] > B for s_ in tr), 4),
                              "raw_tokens_mean": round(st.mean(s_["raw_tokens"] for s_ in tr), 1),
                              "coverage_asked": round(cov / max(1, num), 4),
                              "parse_fail": round(1 - st.mean(r["list_parsed"] for r in x.values()), 4)})
                    per.append(m)
                t["arms"][g] = per
            for x, y in PAIRS:
                use = parsed_ids(G[x] + G[y]) if rd == "phi" else ids
                t["diffs"][f"{x} - {y}"] = diff(G[x], G[y], use)
            res[rd] = t
        specs = [f"untrained_k{k}={R / f'eval_b{B}_k{k}_qwen.jsonl'}@prompted_1.7b" for k in (1, 2, 3)]
        specs += [f"fit_terse_k{k}={R / f'eval_b{B}_k{k}_qwen.jsonl'}@prompted_1.7b_fit" for k in (1, 2, 3)]
        specs += [f"{pat.format(s)}={R / f'eval_b{B}_k1_qwen.jsonl'}@{pat.format(s)}" for pat in TRAINED.values() for s in range(3)]
        res["stale"] = stale_measures(repo, a.runs / "core", a.data / "v4_fresh", "test", specs)
        out["budgets"][str(B)] = res
    out["curve_note"] = "160 / 512 / 1024 are quoted from §8.2 (RESULTS) and marked as such; no curve fit is reported"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({B: {rd: out["budgets"][B][rd]["diffs"] for rd in ("qwen", "phi")} for B in out["budgets"]}, indent=1))


if __name__ == "__main__":
    main()
