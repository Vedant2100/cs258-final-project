"""S3 report: GRPO at 1,200 steps with checkpoints (STATUS 2026-12-01 S3 preregistration; 2026-12-03 audit 2 G2, G7;
CPU only, read-only).

Runs runs/ext/grpo_steps1200_lr3e-5_s{0,1,2}: checkpoints at 100 / 300 / 600 (eval_grpo_step<N>_{val,fresh}[_phi])
and 1,200 (adapter_final: eval_grpo_{val,test,fresh}[_phi]). Per checkpoint and seed, val and fresh, Qwen3-4B and
Phi-3.5: EM overall and per category; superseded answers, "unknown" and current among committed on conflict
questions, stale-only and late-stale replaced (§2.8 helpers; stale-only read on val as preregistered); truncation,
duplicate-line share and generation-cap share (variant_report.rep_measures); training reward mean per 30 steps.
Step-300 fresh EM per seed next to the core adapters' (descriptive; not a bitwise replay).
Comparisons (fresh): GRPO@1200 − GRPO@300 with seeds paired (the same seed index drawn on both sides) and episodes
jointly; GRPO@1200 − fit_terse (3 V12 runs, G2), − DPO, − iterDPO (core seeds) with the §2.1 two-level bootstrap;
4,000 draws, seed 0; Qwen3-4B primary, Phi-3.5 on the episodes parsed by every compared file (phi_parsed.parsed_ids).
Decision on 1200 − 300 (Qwen3-4B): CI above 0 "longer training helps", including 0 "no significant gain after 300
steps" (no equivalence claim), below 0 "hurts". Steps 100 and 600 are descriptive.

  python -m stalestream.s3_report --runs runs --data data --out s3.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from .long_report import boot
from .matched_report import rows
from .phi_parsed import parsed_ids
from .variant_report import rep_measures, stale_measures

CKPTS = [100, 300, 600, 1200]


def ckfile(R, s, n, sp, sfx):
    d = R / f"grpo_steps1200_lr3e-5_s{s}"
    return d / (f"eval_grpo_{sp}{sfx}.jsonl" if n == 1200 else f"eval_grpo_step{n}_{sp}{sfx}.jsonl")


def paired(A, B, ids, n=4000):
    rng = random.Random(0)
    k = len(A)
    bs = []
    for _ in range(n):
        ss = [rng.randrange(k) for _ in range(k)]
        e = [rng.choice(ids) for _ in ids]
        bs.append(st.mean(st.mean(A[s][i] - B[s][i] for i in e) for s in ss))
    bs.sort()
    return bs[int(.025 * n)], bs[int(.975 * n) - 1]


def em(f, ids):
    return [{i: x[i]["qa_exact_match"] for i in ids} for x in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    C, E = a.runs / "core", a.runs / "ext"
    out = {"checkpoints": {}, "fresh_diffs": {}}
    al = json.loads((a.data / "v4" / "value_aliases.json").read_text())
    for sp, ddir, sfile in (("val", "v4", "val"), ("fresh", "v4_fresh", "test")):
        eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / ddir / f"{sfile}.jsonl"))}
        ids = sorted(eps)
        for n in CKPTS:
            files = [rows(ckfile(E, s, n, sp, "")) for s in range(3)]
            for f in files:
                if sorted(f) != ids or any(f[e]["gold"] != eps[e]["hidden"]["answers"] for e in ids):
                    raise SystemExit(f"{sp} step {n}: episodes or gold differ from the data")
            per = []
            for f in files:
                cats = {}
                for r in f.values():
                    for h, c in zip(r["hits"], r["categories"]):
                        cats.setdefault(c, []).append(h)
                m = rep_measures(f, 320, eps, al, 160)
                m["per_category"] = {c: round(st.mean(h), 4) for c, h in sorted(cats.items())}
                tr = [t for r in f.values() for t in (r.get("trace") or [])]
                m["truncation_rate"] = round(st.mean(t["raw_tokens"] > 160 for t in tr), 4)
                per.append(m)
            phi = [rows(ckfile(E, s, n, sp, "_phi")) for s in range(3)]
            specs = [f"s{s}={ckfile(E, s, n, sp, '')}" for s in range(3)]
            sm = stale_measures(repo, C, a.data / ddir, sfile, specs)
            out["checkpoints"].setdefault(str(n), {})[sp] = {
                "qwen": per, "phi_em": [round(st.mean(r["qa_exact_match"] for r in f.values()), 4) for f in phi],
                "phi_parse_fail": [round(1 - st.mean(r["list_parsed"] for r in f.values()), 4) for f in phi],
                "stale": [sm.get(f"s{s}") for s in range(3)]}
        if sp != "fresh":
            continue
        for rd, sfx in (("qwen", ""), ("phi", "_phi")):
            G = {n: [rows(ckfile(E, s, n, sp, sfx)) for s in range(3)] for n in (300, 1200)}
            refs = {"fit_terse": [rows(C / "fit_fresh" / f"eval_fresh{sfx}.jsonl", "prompted_1.7b_fit")] +
                                 [rows(E / "v12_reruns" / r / f"eval_writers{sfx}.jsonl", "prompted_1.7b_fit") for r in ("r1", "r2")],
                    "DPO": [rows(C / f"dpo_lr5e-5_ep3_s{s}" / f"eval_dpo_fresh{sfx}.jsonl") for s in range(3)],
                    "iterDPO": [rows(C / f"iterdpo_lr5e-5_ep3_b0.1_s{s}" / f"eval_iterdpo_fresh{sfx}.jsonl") for s in range(3)]}
            use = parsed_ids(G[1200] + G[300]) if rd == "phi" else ids
            A, B = em(G[1200], use), em(G[300], use)
            d = st.mean(st.mean(x.values()) for x in A) - st.mean(st.mean(x.values()) for x in B)
            lo, hi = paired(A, B, use)
            row = {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(use)}
            if rd == "qwen":
                row["decision"] = ("longer training helps" if lo > 0 else "longer training hurts" if hi < 0
                                   else "no significant gain after 300 steps")
            out["fresh_diffs"][f"{rd}: GRPO@1200 - GRPO@300 (paired seeds)"] = row
            for ref, R_ in refs.items():
                use = parsed_ids(G[1200] + R_) if rd == "phi" else ids
                A, B = em(G[1200], use), em(R_, use)
                d = st.mean(st.mean(x.values()) for x in A) - st.mean(st.mean(x.values()) for x in B)
                lo, hi = boot(A, B, use)
                out["fresh_diffs"][f"{rd}: GRPO@1200 - {ref}"] = {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(use)}
    out["step300_vs_core_fresh_em"] = {
        "step300": [out["checkpoints"]["300"]["fresh"]["qwen"][s]["em"] for s in range(3)],
        "core": [round(st.mean(r["qa_exact_match"] for r in rows(C / f"grpo_lr3e-5_s{s}" / "eval_grpo_fresh.jsonl").values()), 4) for s in range(3)]}
    out["train_reward_per_30_steps"] = {}
    for s in range(3):
        log = [json.loads(l) for l in open(E / f"grpo_steps1200_lr3e-5_s{s}" / "train_log.jsonl")]
        out["train_reward_per_30_steps"][f"s{s}"] = [round(st.mean(r["reward_mean"] for r in log[i:i + 30]), 4) for i in range(0, len(log), 30)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["fresh_diffs"], indent=1))


if __name__ == "__main__":
    main()
