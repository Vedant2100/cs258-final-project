"""Dynamic-TempLAMA report (STATUS 2026-12-01 preregistration; 2026-12-03 audit 2 G1, G5, G7; CPU only, read-only).

Primary analysis: per reader, the questions its no_memory run k1 answered wrong (runs/ext/dtl/subset_<reader>.json,
written before any writer ran); all questions secondary. Arms: no_memory, untrained and fit_terse with 3 runs each
(pseudo-seeds), GRPO / DPO / iterDPO / RFT s0-s2, oracle (reference, one run, no CI). Phi-3.5 rows additionally keep
only episodes parsed by every compared file (`phi_parsed.parsed_ids`, §4 / §8.12).

Measures per arm and run, on conflict questions: current-value EM; superseded answers (the answer equals, after
reader.normalize, an earlier value of that fact); "unknown" share; current among committed = current / (1 −
unknown); stale-only (an earlier value present and the current one absent in the final memory,
`diagnostics.Mem.present` with the subject name, no aliases); on stable questions EM; overall EM.
Comparisons (two-level: runs or seeds within arm, questions resampled jointly, 4,000 draws, seed 0): GRPO −
fit_terse and GRPO − untrained on current-value EM, primary subset; each arm − no_memory on current-value EM and on
overall EM, primary subset. Superseded answers and stale-only per arm against the GRPO seed range (§2.8 rule:
3-run / 3-seed means and non-overlapping ranges).

  python -m stalestream.dtl_report --runs runs --data data/dtl --out dtl.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

from .diagnostics import Mem
from .long_report import boot
from .phi_parsed import parsed_ids
from .reader import normalize

GROUPS = {"GRPO": "grpo_s{}", "DPO": "dpo_s{}", "iterDPO": "iterdpo_s{}", "RFT": "rft_s{}"}


def load(path, arm, eps):
    out = {}
    for r in map(json.loads, open(path)):
        if r["arm"] != arm:
            continue
        if r["gold"] != eps[r["episode_id"]]["hidden"]["answers"]:
            raise SystemExit(f"{path} {arm} {r['episode_id']}: gold differs from the data")
        out[r["episode_id"]] = r
    if sorted(out) != sorted(eps):
        raise SystemExit(f"{path} {arm}: episode set differs from the data")
    return out


def measures(f, eps, keys):
    conf = [(e, j) for e, j in keys if eps[e]["hidden"]["categories"][j] == "conflict"]
    stab = [(e, j) for e, j in keys if eps[e]["hidden"]["categories"][j] == "stable"]
    def stale_ans(e, j):
        return normalize(f[e]["preds"][j]) in {normalize(x) for x in eps[e]["hidden"]["dtl_facts"][j]["stale"]}
    unk = [normalize(f[e]["preds"][j]) == "unknown" for e, j in conf]
    cur = [bool(f[e]["hits"][j]) for e, j in conf]
    so = []
    for e, j in conf:
        fact = eps[e]["hidden"]["dtl_facts"][j]
        gold = eps[e]["hidden"]["answers"][j]
        pres = Mem(f[e].get("memory", "")).present([fact["subject"]], fact["stale"] + [gold], {})
        so.append(gold not in pres and bool(pres - {gold}))
    u = st.mean(unk) if unk else 0.0
    return {"n_conflict": len(conf), "n_stable": len(stab),
            "current_em": round(st.mean(cur), 4) if cur else None,
            "superseded": round(st.mean(stale_ans(e, j) for e, j in conf), 4) if conf else None,
            "unknown": round(u, 4),
            "current_among_committed": round(st.mean(cur) / (1 - u), 4) if conf and u < 1 else None,
            "stale_only": round(st.mean(so), 4) if so else None,
            "stable_em": round(st.mean(bool(f[e]["hits"][j]) for e, j in stab), 4) if stab else None,
            "overall_em": round(st.mean(bool(f[e]["hits"][j]) for e, j in keys), 4)}


def diff(A, B, keys):
    ea = [{k: float(f[k[0]]["hits"][k[1]]) for k in keys} for f in A]
    eb = [{k: float(f[k[0]]["hits"][k[1]]) for k in keys} for f in B]
    d = st.mean(st.mean(x.values()) for x in ea) - st.mean(st.mean(x.values()) for x in eb)
    lo, hi = boot(ea, eb, keys)
    return {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n_q": len(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = a.runs / "ext" / "dtl"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "test.jsonl"))}
    allkeys = sorted((e, j) for e in eps for j in range(len(eps[e]["questions"])))
    out = {}
    for rd in ("qwen", "phi"):
        sub = json.loads((R / f"subset_{rd}.json").read_text())
        primary = sorted((e, j) for e, j in sub["questions"])
        G = {"no_memory": [load(R / f"eval_nomem_k{k}_{rd}.jsonl", "no_memory", eps) for k in (1, 2, 3)],
             "untrained": [load(R / f"eval_k{k}_{rd}.jsonl", "prompted_1.7b", eps) for k in (1, 2, 3)],
             "fit_terse": [load(R / f"eval_k{k}_{rd}.jsonl", "prompted_1.7b_fit", eps) for k in (1, 2, 3)],
             "oracle": [load(R / f"eval_k1_{rd}.jsonl", "oracle", eps)]}
        for g, pat in GROUPS.items():
            G[g] = [load(R / f"eval_k1_{rd}.jsonl", pat.format(s), eps) for s in range(3)]
        res = {"subset": {"n": len(primary), "of": len(allkeys), "source": sub["source"],
                          "conflict": sum(1 for e, j in primary if eps[e]["hidden"]["categories"][j] == "conflict")},
               "arms": {}, "diffs": {}, "stale_rule": {}}
        for g, v in G.items():
            res["arms"][g] = {"primary": [measures(f, eps, primary) for f in v], "all": [measures(f, eps, allkeys) for f in v]}

        def keys_for(x, y, base, conflict_only):
            ks = [k for k in base if not conflict_only or eps[k[0]]["hidden"]["categories"][k[1]] == "conflict"]
            if rd == "phi":
                ok = set(parsed_ids(G[x] + G[y]))
                ks = [k for k in ks if k[0] in ok]
            return ks
        pairs = [("GRPO", "fit_terse", True), ("GRPO", "untrained", True)]
        pairs += [(g, "no_memory", c) for g in G if g not in ("no_memory", "oracle") for c in (True, False)]
        for x, y, c in pairs:
            for name, base in (("primary", primary), ("all", allkeys)):
                ks = keys_for(x, y, base, c)
                res["diffs"][f"{x} - {y} ({'current-value EM' if c else 'overall EM'}, {name})"] = diff(G[x], G[y], ks)
        g = res["arms"]["GRPO"]["primary"]
        for arm in ("untrained", "fit_terse", "DPO", "iterDPO", "RFT"):
            for m in ("superseded", "stale_only"):
                gv, av = [x[m] for x in g], [x[m] for x in res["arms"][arm]["primary"]]
                res["stale_rule"][f"{arm} vs GRPO: {m}"] = {
                    arm: av, "GRPO": gv, "means": [round(st.mean(av), 4), round(st.mean(gv), 4)],
                    "ranges_overlap": not (min(av) > max(gv) or max(av) < min(gv))}
        out[rd] = res
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({rd: {k: v for k, v in out[rd]["diffs"].items() if "GRPO - " in k and "primary" in k}
                      for rd in out}, indent=1))


if __name__ == "__main__":
    main()
