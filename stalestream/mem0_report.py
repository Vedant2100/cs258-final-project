"""Mem0 report (STATUS 2026-12-01 Mem0 preregistration, 2026-12-03 implementation and amendment; audit 2 G1, G4, G7;
CPU only, read-only).

Per backend (runs/ext/mem0_17b, mem0_32b) and split (fresh primary, val), arms with 3 runs each (seeds 0-2, used as
pseudo-seeds): M-matched for Mem0-paper (1.0.11) and Mem0-shipped (2.2.1), the primary arms; M-unbounded (2.2.1,
state-unmatched) and M-native (2.2.1, question-privileged and state-unmatched), reported like bm25, never as matched
comparisons. Per arm and run, Qwen3-4B and Phi-3.5: EM overall and per category; superseded answers, "unknown",
current among committed, stale-only and late-stale replaced (§2.8 helpers; stale-only read on val). Footprint per
arm (from the driver): memories and tokens before the cap, LLM calls, ADD / UPDATE / DELETE / NONE events, empty
responses, logged errors and warnings, cap deletes, wall time.
Comparisons with the §2.1 two-level bootstrap (runs or seeds within arm, episodes jointly, 4,000 draws, seed 0),
Phi-3.5 on the episodes parsed by every compared file (phi_parsed.parsed_ids): GRPO, DPO and iterDPO (core seeds)
− each Mem0 arm; fit_terse − each M-matched arm (fresh: the original fit_terse run and the two V12 reruns; val: the
single original run, which has no reruns). The matched comparison is GRPO − M-matched per system and backend.

  python -m stalestream.mem0_report --runs runs --data data --out mem0.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from .long_report import boot
from .matched_report import rows
from .phi_parsed import parsed_ids
from .variant_report import stale_measures

ARMS = {"paper_matched": "mem0_1.0.11_matched", "shipped_matched": "mem0_2.2.1_matched",
        "shipped_unbounded": "mem0_2.2.1_unbounded", "shipped_native": "mem0_2.2.1_native"}
FOOT = {"paper_matched": ("1.0.11", "matched"), "shipped_matched": ("2.2.1", "matched"),
        "shipped_unbounded": ("2.2.1", "unbounded"), "shipped_native": ("2.2.1", "unbounded")}
CORE = {"GRPO": ("grpo_lr3e-5_s{}", "grpo"), "DPO": ("dpo_lr5e-5_ep3_s{}", "dpo"),
        "iterDPO": ("iterdpo_lr5e-5_ep3_b0.1_s{}", "iterdpo")}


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
    ap.add_argument("--backends", nargs="+", default=["17b", "32b"])
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    C, E = a.runs / "core", a.runs / "ext"
    out = {}
    for be in a.backends:
        R = E / f"mem0_{be}"
        out[be] = {}
        for sp, ddir, sfile in (("fresh", "v4_fresh", "test"), ("val", "v4", "val")):
            eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / ddir / f"{sfile}.jsonl"))}
            ids = sorted(eps)
            res = {}
            for rd, sfx in (("qwen", ""), ("phi", "_phi")):
                G = {g: [rows(R / f"eval_{sp}_k{k}_{rd}.jsonl", f"{p}_{sp}_k{k}") for k in (1, 2, 3)] for g, p in ARMS.items()}
                for g, (d, arm) in CORE.items():
                    G[g] = [rows(C / d.format(s) / f"eval_{arm}_{sp}{sfx}.jsonl") for s in range(3)]
                G["fit_terse"] = [rows(C / f"fit_{sp}" / f"eval_{sp}{sfx}.jsonl", "prompted_1.7b_fit")]
                if sp == "fresh":
                    G["fit_terse"] += [rows(E / "v12_reruns" / r / f"eval_writers{sfx}.jsonl", "prompted_1.7b_fit") for r in ("r1", "r2")]
                for g, v in G.items():
                    for x in v:
                        if sorted(x) != ids or any(x[e]["gold"] != eps[e]["hidden"]["answers"] for e in ids):
                            raise SystemExit(f"{be} {sp} {rd} {g}: episodes or gold differ from the data")
                t = {"arms": {}, "diffs": {}}
                for g in ARMS:
                    per = []
                    for x in G[g]:
                        cats = {}
                        for r in x.values():
                            for h, c in zip(r["hits"], r["categories"]):
                                cats.setdefault(c, []).append(h)
                        per.append({"em": round(st.mean(r["qa_exact_match"] for r in x.values()), 4),
                                    "per_category": {c: round(st.mean(h), 4) for c, h in sorted(cats.items())},
                                    "parse_fail": round(1 - st.mean(r["list_parsed"] for r in x.values()), 4)})
                    t["arms"][g] = per
                pairs = [(x, y) for x in CORE for y in ARMS] + [("fit_terse", y) for y in ("paper_matched", "shipped_matched")]
                for x, y in pairs:
                    use = parsed_ids(G[x] + G[y]) if rd == "phi" else ids
                    t["diffs"][f"{x} - {y}"] = diff(G[x], G[y], use)
                res[rd] = t
            specs = [f"{g}_k{k}={R / f'eval_{sp}_k{k}_qwen.jsonl'}@{p}_{sp}_k{k}" for g, p in ARMS.items() for k in (1, 2, 3)]
            res["stale"] = stale_measures(repo, C, a.data / ddir, sfile, specs)
            foot = {}
            for g, (v, mode) in FOOT.items():
                fs = []
                for k in (1, 2, 3):
                    p = R / f"footprint_{sp}_k{k}_{v}_{mode}.jsonl"
                    if p.exists():
                        d = json.loads(p.read_text())
                        s_, eps_ = d["summary"], d["episodes"]
                        fs.append({"llm_calls": s_["llm"]["calls"], "llm_empty": s_["llm"]["empty"], "events": s_["events_total"],
                                   "failure_rate": s_["failure_rate"], "logged_warnings": s_.get("logged_warnings"),
                                   "cap_deletes": s_["cap_deletes_total"],
                                   "pre_cap_tokens_mean": round(st.mean(x["tokens"] for e in eps_ for x in e["pre_cap"]), 1) if mode == "matched" else None,
                                   "final_memories_mean": round(st.mean(e["final_memories"] for e in eps_), 2),
                                   "final_tokens_uncut_mean": round(st.mean(e["final_tokens_uncut"] for e in eps_), 1),
                                   "seconds_total": round(sum(e["seconds"] for e in eps_), 1)})
                foot[g] = fs
            res["footprint"] = foot
            out[be][sp] = res
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({be: {k: v for k, v in out[be]["fresh"]["qwen"]["diffs"].items() if k.startswith("GRPO")} for be in out}, indent=1))


if __name__ == "__main__":
    main()
