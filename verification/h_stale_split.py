import json, re, sys, random, statistics as st
sys.path.insert(0, sys.argv[1])
from stalestream.diagnostics import Mem, _stream_values, _names
R, DATA = sys.argv[2], sys.argv[3]
al = json.load(open(f"{DATA}/value_aliases.json"))
eps = {e["episode_id"]: e for e in map(json.loads, open(f"{DATA}/val.jsonl"))}
MON = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
MARK = re.compile(r"\b(\d{4}|\d{1,2}/\d{1,2}|(%s)[a-z]*\.? \d|session \d|s\d\b|updated?|now|currently|current|latest|was|previously|formerly|no longer|replaced|changed|corrected|earlier|later|newer|older|old|new|superseded|before|after|until|since|then)\b" % MON, re.I)
def load(p, arm=None):
    return {r["episode_id"]: r for r in map(json.loads, open(p)) if arm is None or r["arm"] == arm}
arms = {"grpo_3e-5": load(f"{R}/grpo_lr3e-5_s0/eval_grpo_val.jsonl"),
        "fit_terse": load(f"{R}/fit_val/eval_val.jsonl", "prompted_1.7b_fit"),
        "untrained": load(f"{R}/baselines_val/eval_val.jsonl", "prompted_1.7b")}
CL = ["i_stale_only", "ii_both_marked", "iii_both_unmarked", "iv_current_only", "v_neither"]
for name, rows in arms.items():
    res = {c: [] for c in CL}; dirs = {}; per_ep = {}
    for eid, r in rows.items():
        ep = eps[eid]; h = ep["hidden"]; sv = _stream_values(ep)
        lines = [l for l in r["memory"].splitlines() if l.strip()]
        for sid, cat, hit in zip(h["asked_slots"], h["categories"], r["hits"]):
            if cat != "conflict":
                continue
            t = h["truth"][sid]; cur = t["value"]; names = _names(h, t["subject"])
            vals = [v for _, v in sv[sid]] + [cur]
            pres = Mem(r["memory"]).present(names, vals, al)
            cur_in = cur in pres; st_in = bool(pres - {cur})
            if cur_in and st_in:
                vlines = [l for l in lines if Mem(l).present(names, vals, al)]
                c = "ii_both_marked" if vlines and all(MARK.search(l) for l in vlines) else "iii_both_unmarked"
            else:
                c = {(False, True): "i_stale_only", (True, False): "iv_current_only", (False, False): "v_neither"}[(cur_in, st_in)]
            cs = [s for s, v in sv[sid] if v == cur]; os_ = [s for s, v in sv[sid] if v != cur]
            d = "gold_earlier" if "out_of_order" in h["difficulty"].get(sid, []) else "gold_later"
            res[c].append(hit); dirs.setdefault((c, d), []).append(hit); per_ep.setdefault(eid, []).append(c)
    n = sum(len(v) for v in res.values())
    ids = list(per_ep); rng = random.Random(0)
    def ci(c):
        b = []
        for _ in range(1000):
            s = [x for _ in ids for x in per_ep[ids[rng.randrange(len(ids))]]]
            b.append(sum(x == c for x in s) / len(s))
        b.sort(); return [round(b[25], 3), round(b[974], 3)]
    print(f"\n{name}  n_slots={n}")
    for c in CL:
        v = res[c]
        dd = {d: (len(dirs.get((c, d), [])), round(st.mean(dirs[(c, d)]), 3) if dirs.get((c, d)) else None) for d in ("gold_later", "gold_earlier")}
        print(f"  {c:18s} share {len(v)/n:.3f} {ci(c)}  EM {st.mean(v) if v else float('nan'):.3f}  by direction (n, EM) {dd}")
