import json, sys, random, statistics as st
sys.path.insert(0, sys.argv[1])
from stalestream.diagnostics import Mem, _names
from stalestream.reader import score
R, DATA = sys.argv[2], sys.argv[3]
al = json.load(open(f"{DATA}/value_aliases.json"))
eps = {e["episode_id"]: e for e in map(json.loads, open(f"{DATA}/" + __import__("os").environ.get("SPLIT", "val") + ".jsonl"))}
def load(spec):
    p, _, arm = spec.partition("@")
    return {r["episode_id"]: r for r in map(json.loads, open(p)) if not arm or r["arm"] == arm}
arms = {a.split("=")[0]: load(a.split("=", 1)[1]) for a in sys.argv[4:]}
def stream(ep):
    h = ep["hidden"]; out = {}
    for sid, t in h["truth"].items():
        if t["kind"] != "conflict":
            continue
        names = set(_names(h, t["subject"])); occ = []
        for si, sess in enumerate(h["must_keep"]):
            for k in sess:
                if len(k) == 4 and k[0] != "Audit-Desk" and k[2] in names:
                    occ.append((si, k[0], k[1], k[3]))
        out[sid] = occ
    return out
def boot(per_ep, key, n=1000):
    ids = list(per_ep); rng = random.Random(0); b = []
    for _ in range(n):
        s = [x for _ in ids for x in per_ep[ids[rng.randrange(len(ids))]]]
        b.append(sum(x == key for x in s) / len(s))
    b.sort(); return [round(b[25], 3), round(b[974], 3)]
for name, rows in arms.items():
    cause = {}; ans = {}; pe_c = {}; pe_a = {}; n = 0; n_i = 0
    for eid, r in rows.items():
        ep = eps[eid]; h = ep["hidden"]; sv = stream(ep); ur = h["unreliable_source"]
        for sid, cat, pred, hit in zip(h["asked_slots"], h["categories"], r["preds"], r["hits"]):
            if cat != "conflict":
                continue
            n += 1
            t = h["truth"][sid]; cur = t["value"]; names = _names(h, t["subject"])
            src = {}
            for _, s, _, v in sv[sid]:
                if v != cur:
                    src.setdefault(v, set()).add("unreliable" if s == ur else "superseded")
            pres = Mem(r["memory"]).present(names, list(src) + [cur], al)
            if cur not in pres and pres - {cur}:
                n_i += 1
                kinds = set().union(*(src.get(v, {"other"}) for v in pres - {cur}))
                c = "both" if len(kinds) > 1 else kinds.pop()
                cause[c] = cause.get(c, 0) + 1; pe_c.setdefault(eid, []).append(c)
            if hit:
                a = "current"
            elif pred.strip().lower() in ("unknown", ""):
                a = "unknown"
            else:
                m = [v for v in src if score([pred], [v], al)[1][0]]
                a = ("stale_" + "/".join(sorted(src[m[0]]))) if m else "wrong_other"
            ans[a] = ans.get(a, 0) + 1; pe_a.setdefault(eid, []).append(a)
    print(f"\n{name}: class (i) n={n_i} of {n} conflict slots; by cause (share of class i, CI):",
          {c: (round(k / n_i, 3), boot(pe_c, c)) for c, k in sorted(cause.items())})
    print(f"  reader answers on asked conflict questions (share of {n}, CI):",
          {a: (round(k / n, 3), boot(pe_a, a)) for a, k in sorted(ans.items())})
