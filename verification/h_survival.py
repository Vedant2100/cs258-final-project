import json, re, sys, statistics as st, random
from transformers import AutoTokenizer
R, ALP = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
al = json.load(open(ALP))
def forms(v):
    fs = [v] + [a for a in al.get(v, []) if len(a) >= 3]
    return [re.compile(r"(?<![A-Za-z0-9])" + re.escape(f) + r"(?![A-Za-z0-9])", re.I) for f in fs]
def first(pats, text):
    ps = [m.start() for p in pats for m in [p.search(text)] if m]
    return min(ps) if ps else None
def load(p, arm=None):
    return {r["episode_id"]: r for r in map(json.loads, open(p)) if arm is None or r["arm"] == arm}
arms = {"grpo_3e-5": load(f"{R}/grpo_lr3e-5_s0/eval_grpo_val.jsonl"),
        "grpo_1e-5": load(f"{R}/grpo_lr1e-5_s0/eval_grpo_val.jsonl"),
        "fit_terse": load(f"{R}/fit_val/eval_val.jsonl", "prompted_1.7b_fit"),
        "untrained": load(f"{R}/baselines_val/eval_val.jsonl", "prompted_1.7b")}
cache = {}
for name, rows in arms.items():
    surv = {}; pos = {}; relpos = {}; last = {}; per_ep = []
    for eid, r in rows.items():
        ns = len(r["trace"]); ep_s = []
        for c, g in zip(r["categories"], r["gold"]):
            if g == "unknown":
                continue
            pats = cache.setdefault(g, forms(g))
            for k, t in enumerate(r["trace"]):
                p = first(pats, t["raw"])
                if p is None:
                    continue
                kept = first(pats, t["stored"]) is not None
                surv.setdefault(c, []).append(kept); ep_s.append(kept)
                ti = ntok(t["raw"][:p])
                pos.setdefault(c, []).append(ti); relpos.setdefault(c, []).append(ti / max(1, t["raw_tokens"]))
                if k == ns - 1:
                    last.setdefault(c, []).append(kept)
        per_ep.append(ep_s)
    allv = [x for v in surv.values() for x in v]
    allp = [x for v in pos.values() for x in v]
    rng = random.Random(0); boots = []
    for _ in range(1000):
        s = [x for _ in per_ep for x in per_ep[rng.randrange(len(per_ep))]]
        boots.append(sum(s) / len(s))
    boots.sort()
    print(name, json.dumps({
        "survival_all": [round(sum(allv) / len(allv), 3), round(boots[25], 3), round(boots[974], 3)], "n_occ": len(allv),
        "median_tok_pos_all": st.median(allp),
        "by_cat": {c: {"survival": round(st.mean(v), 3), "n": len(v), "median_tok_pos": st.median(pos[c]),
                       "median_rel_pos": round(st.median(relpos[c]), 3),
                       "survival_last_session": round(st.mean(last[c]), 3) if c in last else None}
                   for c, v in sorted(surv.items())}}))
