"""b1 tables: reader-in-loop (RIL, core GRPO 3e-5) vs self-answer reward (SA) (CPU only, read-only; STATUS 2026-11-24).

Fresh, two-level bootstrap as in §2.1 (`long_report.boot`). Primary: Qwen3-4B reader, RIL − SA, SA − fit_terse,
SA − untrained. Secondary: the crossed Qwen3-1.7B reader (`runs/ext/b1_self_answer`); Phi-3.5 on the episodes parsed by
every seed file of both compared arms (§4 rule); per-category EM; stale-only share on val per seed (§2.7 class i).

  python -m stalestream.b1_report --runs runs --data data --out b1.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from .long_report import boot, stale_only


def rows(path, arm=None):
    return {r["episode_id"]: r for r in map(json.loads, open(path)) if arm is None or r["arm"] == arm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C, E = a.runs / "core", a.runs / "ext"
    X = E / "b1_self_answer"
    fresh = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4_fresh" / "test.jsonl"))}
    val = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4" / "val.jsonl"))}
    al = json.loads((a.data / "v4" / "value_aliases.json").read_text())
    ids = sorted(fresh)

    def check(rr, eps, tag):
        if sorted(rr) != sorted(eps):
            raise SystemExit(f"{tag}: episode set differs from the data")
        for eid, r in rr.items():
            if r["gold"] != eps[eid]["hidden"]["answers"]:
                raise SystemExit(f"{tag} {eid}: gold differs from the data")
        return rr

    def reader_groups(sfx):
        g = {"RIL": [rows(C / f"grpo_lr3e-5_s{s}" / f"eval_grpo_fresh{sfx}.jsonl") for s in range(3)],
             "SA": [rows(E / f"grpo_selfans_lr3e-5_s{s}" / f"eval_grpo_fresh{sfx}.jsonl") for s in range(3)],
             "fit_terse": [rows(C / "fit_fresh" / f"eval_fresh{sfx}.jsonl", "prompted_1.7b_fit")],
             "untrained": [rows(C / "baselines_fresh" / f"eval_fresh{sfx}.jsonl", "prompted_1.7b")]}
        return g

    crossed = {"RIL": [rows(X / f"eval_ril_s{s}_fresh_17b.jsonl") for s in range(3)],
               "SA": [rows(X / f"eval_sa_s{s}_fresh_17b.jsonl") for s in range(3)],
               "fit_terse": [rows(X / "eval_fit_fresh_17b.jsonl", "prompted_1.7b_fit")],
               "untrained": [rows(X / "eval_base_fresh_17b.jsonl", "prompted_1.7b")]}
    readers = {"qwen3_4b": reader_groups(""), "qwen3_1.7b_crossed": crossed, "phi3.5": reader_groups("_phi")}
    pairs = [("RIL", "SA"), ("SA", "fit_terse"), ("SA", "untrained"), ("RIL", "fit_terse")]
    out = {}
    for rd, G in readers.items():
        for g, v in G.items():
            for k, rr in enumerate(v):
                check(rr, fresh, f"{rd} {g} {k}")
        em = {g: [{e: r["qa_exact_match"] for e, r in rr.items()} for rr in v] for g, v in G.items()}
        t = {"arms": {}, "diffs": {}}
        for g, v in G.items():
            per = [st.mean(x.values()) for x in em[g]]
            cats = {}
            for rr in v:
                for r in rr.values():
                    for h, c in zip(r["hits"], r["categories"]):
                        cats.setdefault(c, []).append(h)
            t["arms"][g] = {"em": round(st.mean(per), 4), "per_seed": [round(p, 4) for p in per],
                            "parse_fail": round(st.mean(sum(not r["list_parsed"] for r in rr.values()) / len(ids) for rr in v), 4),
                            "per_category": {c: round(st.mean(h), 4) for c, h in sorted(cats.items())}}
        for x, y in pairs:
            if rd == "phi3.5":
                pid = [i for i in ids if all(f[i]["list_parsed"] for f in G[x] + G[y])]
            else:
                pid = ids
            lo, hi = boot(em[x], em[y], pid)
            d = st.mean(st.mean(e[i] for i in pid) for e in em[x]) - st.mean(st.mean(e[i] for i in pid) for e in em[y])
            t["diffs"][f"{x} - {y}"] = {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(pid)}
        out[rd] = t
    sv = {"RIL": [rows(C / f"grpo_lr3e-5_s{s}" / "eval_grpo_val.jsonl") for s in range(3)],
          "SA": [rows(E / f"grpo_selfans_lr3e-5_s{s}" / "eval_grpo_val.jsonl") for s in range(3)],
          "fit_terse": [rows(C / "fit_val" / "eval_val.jsonl", "prompted_1.7b_fit")],
          "untrained": [rows(C / "baselines_val" / "eval_val.jsonl", "prompted_1.7b")]}
    out["stale_only_val"] = {g: [round(stale_only(check(rr, val, f"val {g}"), val, al), 4) for rr in v] for g, v in sv.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
