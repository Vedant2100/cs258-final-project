"""Survival through the cut (RESULTS §8.4 measure) for untrained and fit_terse at three runs (V12).

Same computation as verification/h_survival.py: per session, of the gold values present in the raw writer output, the
fraction still present in the stored memory (string match with aliases, lower bound); median token position of the
first gold mention; episode-bootstrap CI (1,000 draws, seed 0). Runs on the fresh traces of the original evaluation and
the two V12 reruns (runs/ext/v12_reruns/r1, r2), and on the trained arms' stored fresh traces for reference.

  HF_HUB_OFFLINE=1 python verification/survival_v12.py RUNS ALIASES > verification/out/survival_v12.json
"""
import json
import random
import re
import statistics as st
import sys

from transformers import AutoTokenizer

R, ALP = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
al = json.load(open(ALP))
cache = {}


def ntok(s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def forms(v):
    fs = [v] + [a for a in al.get(v, []) if len(a) >= 3]
    return [re.compile(r"(?<![A-Za-z0-9])" + re.escape(f) + r"(?![A-Za-z0-9])", re.I) for f in fs]


def first(pats, text):
    ps = [m.start() for p in pats for m in [p.search(text)] if m]
    return min(ps) if ps else None


def load(p, arm=None):
    return {r["episode_id"]: r for r in map(json.loads, open(p)) if arm is None or r["arm"] == arm}


def survival(rows):
    surv, pos, rel, per_ep = {}, {}, {}, []
    for eid, r in rows.items():
        ep_s = []
        for c, g in zip(r["categories"], r["gold"]):
            if g == "unknown":
                continue
            pats = cache.setdefault(g, forms(g))
            for t in r["trace"]:
                p = first(pats, t["raw"])
                if p is None:
                    continue
                kept = first(pats, t["stored"]) is not None
                surv.setdefault(c, []).append(kept)
                ep_s.append(kept)
                ti = ntok(t["raw"][:p])
                pos.setdefault(c, []).append(ti)
                rel.setdefault(c, []).append(ti / max(1, t["raw_tokens"]))
        per_ep.append(ep_s)
    allv = [x for v in surv.values() for x in v]
    allp = [x for v in pos.values() for x in v]
    rng = random.Random(0)
    boots = []
    for _ in range(1000):
        s = [x for _ in per_ep for x in per_ep[rng.randrange(len(per_ep))]]
        boots.append(sum(s) / len(s))
    boots.sort()
    return {"survival_all": [round(sum(allv) / len(allv), 3), round(boots[25], 3), round(boots[974], 3)],
            "n_occ": len(allv), "median_tok_pos_all": st.median(allp),
            "by_cat": {c: {"survival": round(st.mean(v), 3), "median_rel_pos": round(st.median(rel[c]), 3)}
                       for c, v in sorted(surv.items())}}


out = {}
for name, arm, orig in (("untrained", "prompted_1.7b", f"{R}/core/baselines_fresh/eval_fresh.jsonl"),
                        ("fit_terse", "prompted_1.7b_fit", f"{R}/core/fit_fresh/eval_fresh.jsonl")):
    files = [orig] + [f"{R}/ext/v12_reruns/{r}/eval_writers.jsonl" for r in ("r1", "r2")]
    out[name] = [survival(load(f, arm)) for f in files]
print(json.dumps(out, indent=1))
