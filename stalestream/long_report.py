"""E2 long-stream tables (CPU only, read-only; STATUS 2026-11-23 E2 preregistration).

Per stream length and reader: EM per arm (trained arms per seed and 3-seed mean), list-parse failure rate, the
preregistered differences GRPO − fit_terse and GRPO − untrained plus DPO / iterDPO / RFT − fit_terse with a
two-level bootstrap (seeds resampled within arm, episodes resampled jointly, 4,000 draws, seed 0, as in §2.1); for
held-out readers also on the episodes parsed by every seed file of both compared arms (the §4 / §8.1 rule); and
the stale-only share of asked conflict slots per arm and seed (§2.7 class i: a non-current value present, the
current one absent; reader-independent, computed on the Qwen eval rows).

  python -m stalestream.long_report --runs runs/ext/long_streams --data data/long --lens 8 12 20 --out long.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from .diagnostics import Mem, _names, _stream_values

GROUPS = {"oracle": ["oracle"], "no_memory": ["no_memory"], "untrained": ["prompted_1.7b"],
          "fit_terse": ["prompted_1.7b_fit"], "GRPO": ["grpo_s0", "grpo_s1", "grpo_s2"],
          "DPO": ["dpo_s0", "dpo_s1", "dpo_s2"], "iterDPO": ["iterdpo_s0", "iterdpo_s1", "iterdpo_s2"],
          "RFT": ["rft_s0", "rft_s1", "rft_s2"]}
DIFFS = [("GRPO", "fit_terse"), ("GRPO", "untrained"), ("DPO", "fit_terse"), ("iterDPO", "fit_terse"),
         ("RFT", "fit_terse")]


def boot(A, B, ids, n=4000):
    rng = random.Random(0)
    bs = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]
        sb = [rng.choice(B) for _ in B]
        e = [rng.choice(ids) for _ in ids]
        bs.append(st.mean(st.mean(x[i] for i in e) for x in sa) - st.mean(st.mean(x[i] for i in e) for x in sb))
    bs.sort()
    return bs[int(.025 * n)], bs[int(.975 * n) - 1]


def stale_only(rows, eps, al):
    n = k = 0
    for eid, r in rows.items():
        ep = eps[eid]
        h = ep["hidden"]
        sv = _stream_values(ep)
        for sid, cat in zip(h["asked_slots"], h["categories"]):
            if cat != "conflict":
                continue
            t = h["truth"][sid]
            cur = t["value"]
            pres = Mem(r["memory"]).present(_names(h, t["subject"]), [v for _, v in sv[sid]] + [cur], al)
            n += 1
            k += (cur not in pres) and bool(pres - {cur})
    return k / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--lens", nargs="+", default=["8", "12", "20"])
    ap.add_argument("--readers", nargs="+", default=["qwen", "phi"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = {}
    for n in a.lens:
        d = a.data / f"L{n}"
        eps = {e["episode_id"]: e for e in map(json.loads, open(d / "test.jsonl"))}
        al = json.loads((d / "value_aliases.json").read_text())
        ids = sorted(eps)
        res = {}
        for rd in a.readers:
            rows = {}
            for r in map(json.loads, open(a.runs / f"eval_L{n}_{rd}.jsonl")):
                rows.setdefault(r["arm"], {})[r["episode_id"]] = r
            for arm, rr in rows.items():
                if sorted(rr) != ids:
                    raise SystemExit(f"L{n} {rd} {arm}: episode set differs from the data")
                for eid, r in rr.items():
                    if r["gold"] != eps[eid]["hidden"]["answers"]:
                        raise SystemExit(f"L{n} {rd} {arm} {eid}: gold differs from the data")
            em = {arm: {e: r["qa_exact_match"] for e, r in rr.items()} for arm, rr in rows.items()}
            t = {"arms": {}, "diffs": {}}
            for g, arms in GROUPS.items():
                per = [st.mean(em[x].values()) for x in arms]
                pf = [sum(not r["list_parsed"] for r in rows[x].values()) / len(ids) for x in arms]
                t["arms"][g] = {"em": round(st.mean(per), 4), "per_seed": [round(v, 4) for v in per],
                                "parse_fail": round(st.mean(pf), 4)}
            for g in GROUPS:
                t["arms"][g]["fraction_of_oracle"] = round(t["arms"][g]["em"] / t["arms"]["oracle"]["em"], 4)
            for x, y in DIFFS:
                A = [em[s] for s in GROUPS[x]]
                B = [em[s] for s in GROUPS[y]]
                lo, hi = boot(A, B, ids)
                t["diffs"][f"{x} - {y}"] = {"d": round(t["arms"][x]["em"] - t["arms"][y]["em"], 4),
                                            "ci": [round(lo, 4), round(hi, 4)]}
                if rd != a.readers[0]:
                    files = [rows[s] for s in GROUPS[x] + GROUPS[y]]
                    pid = [i for i in ids if all(f[i]["list_parsed"] for f in files)]
                    lo, hi = boot(A, B, pid)
                    d = st.mean(st.mean(e[i] for i in pid) for e in A) - st.mean(st.mean(e[i] for i in pid) for e in B)
                    t["diffs_parsed"] = t.get("diffs_parsed", {})
                    t["diffs_parsed"][f"{x} - {y}"] = {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(pid)}
            if rd == a.readers[0]:
                t["stale_only"] = {g: [round(stale_only(rows[s], eps, al), 4) for s in arms]
                                   for g, arms in GROUPS.items() if g not in ("oracle", "no_memory")}
            res[rd] = t
        out[f"L{n}"] = res
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
