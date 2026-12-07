"""FactConsolidation 3-seed tables with two-level CIs (CPU only, read-only).

Per eval tag: EM on the unseen-subject slice and on all questions, per seed and 3-seed mean, and the
difference to the untrained writer with a two-level bootstrap (seeds resampled within arm, questions
resampled jointly, 4,000 draws, seed 0). Seen flags and gold lists come from the fc_adapter build;
each eval row's gold list is checked against it.

  python -m stalestream.fc_two_level --runs runs/ext/fc_faithful3 --fc-data data/fc       --tags 6k_sh,6k_sh_phi,32k_sh,32k_sh_phi --out fc_faithful3.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

QF = {"6k_sh": "fc6k_sh_qa", "6k_mh": "fc6k_mh_qa", "32k_sh": "fc32k_sh_qa", "32k_mh": "fc32k_mh_qa", "6k_shm": "fc6k_sh_matched"}
GROUPS = {"untrained": ["prompted_1.7b"], "fit_terse": ["prompted_1.7b_fit_terse"], "no_memory": ["no_memory"],
          "fc_full_context": ["fc_full_context"], "GRPO": ["grpo_s0", "grpo_s1", "grpo_s2"],
          "DPO": ["dpo_s0", "dpo_s1", "dpo_s2"], "iterDPO": ["iterdpo_s0", "iterdpo_s1", "iterdpo_s2"]}
def boot(A, B, ids, n=4000):
    rng = random.Random(0); bs = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]; sb = [rng.choice(B) for _ in B]
        e = [rng.choice(ids) for _ in ids]
        bs.append(st.mean(st.mean(x[i] for i in e) for x in sa) - st.mean(st.mean(x[i] for i in e) for x in sb))
    bs.sort(); return bs[int(.025*n)], bs[int(.975*n)-1]
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--fc-data", type=Path, required=True)
    ap.add_argument("--tags", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R, F = a.runs, a.fc_data
    out = {}
    for tag in a.tags.split(","):
        base = tag.removesuffix("_phi")
        qa = {e["episode_id"]: e for e in map(json.loads, (F / f"{QF[base]}.jsonl").open())}
        hits, parse = {}, {}
        seen = {}
        for r in map(json.loads, (R / f"eval_{tag}.jsonl").open()):
            e = qa[r["episode_id"]]
            assert r["gold"] == e["hidden"]["answers"], (tag, r["episode_id"])
            d = hits.setdefault(r["arm"], {})
            for j, (h, s) in enumerate(zip(r["hits"], e["hidden"]["fc_seen"])):
                d[(r["episode_id"], j)] = float(h); seen[(r["episode_id"], j)] = s
            parse.setdefault(r["arm"], []).append(r["list_parsed"])
        allq = sorted(seen); unseen = [k for k in allq if not seen[k]]
        res = {}
        print(f"== {tag}  n={len(allq)} unseen={len(unseen)}")
        for g, arms in GROUPS.items():
            arms = [a for a in arms if a in hits]
            if not arms: continue
            row = {}
            for sl, ids in (("unseen", unseen), ("all", allq)):
                per = [st.mean(hits[a][i] for i in ids) for a in arms]
                row[sl] = {"mean": st.mean(per), "seeds": per}
                if len(arms) > 1:
                    row[sl]["vs_untrained"] = [st.mean(per) - st.mean(hits["prompted_1.7b"][i] for i in ids),
                                               *boot([hits[a] for a in arms], [hits["prompted_1.7b"]], ids)]
            row["parse_fail"] = [round(1 - st.mean(parse[a]), 3) for a in arms]
            res[g] = row
            def f(x):
                s = f"{x['mean']:.3f}"
                if len(x["seeds"]) > 1: s += " (" + "/".join(f"{v:.2f}" for v in x["seeds"]) + ")"
                if "vs_untrained" in x: s += " {:+.3f} [{:+.3f}, {:+.3f}]".format(*x["vs_untrained"])
                return s
            print(f"  {g:16s} unseen {f(row['unseen']):48s} all {f(row['all']):48s} pf {row['parse_fail']}")
        out[tag] = res
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
