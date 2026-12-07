import json, sys, random
sys.path.insert(0, sys.argv[1])
from stalestream.diagnostics import Mem, _names
R, DATA = sys.argv[2], sys.argv[3]
al = json.load(open(f"{DATA}/value_aliases.json"))
eps = {e["episode_id"]: e for e in map(json.loads, open(f"{DATA}/" + __import__("os").environ.get("SPLIT", "val") + ".jsonl"))}
def load(spec):
    p, _, arm = spec.partition("@")
    return {r["episode_id"]: r for r in map(json.loads, open(p)) if not arm or r["arm"] == arm}
def boot(per_ep, key):
    ids = list(per_ep); rng = random.Random(0); b = []
    for _ in range(1000):
        s = [x for _ in ids for x in per_ep[ids[rng.randrange(len(ids))]]]
        b.append(sum(x == key for x in s) / max(1, len(s)))
    b.sort(); return [round(b[25], 3), round(b[974], 3)]
for spec in sys.argv[4:]:
    name, path = spec.split("=", 1); rows = load(path)
    ev = {"update": {}, "late_stale": {}}; pe = {"update": {}, "late_stale": {}}
    for eid, r in rows.items():
        h = eps[eid]["hidden"]; ur = h["unreliable_source"]; tr = r["trace"]
        for sid, cat in zip(h["asked_slots"], h["categories"]):
            if cat != "conflict":
                continue
            t = h["truth"][sid]; cur = t["value"]; names = list(_names(h, t["subject"]))
            occ = [(si, k[0], k[3]) for si, sess in enumerate(h["must_keep"]) for k in sess
                   if len(k) == 4 and k[0] != "Audit-Desk" and k[2] in names and k[0] != ur]
            sup = {v for _, _, v in occ if v != cur}
            if not sup:
                continue
            vals = list(sup) + [cur]
            first_cur = min(si for si, _, v in occ if v == cur)
            if first_cur >= 1:
                before = Mem(tr[first_cur - 1]["stored"]).present(names, vals, al)
                after = Mem(tr[first_cur]["stored"]).present(names, vals, al)
                if before & sup and cur not in before:
                    old_after = bool(after & sup); new_after = cur in after
                    c = {(False, True): "a_replaced", (True, True): "b_added_alongside", (True, False): "c_new_dropped_old_kept", (False, False): "d_both_dropped"}[(old_after, new_after)]
                    ev["update"][c] = ev["update"].get(c, 0) + 1; pe["update"].setdefault(eid, []).append(c)
            for si in sorted({si for si, _, v in occ if v in sup and si > first_cur}):
                before = Mem(tr[si - 1]["stored"]).present(names, vals, al)
                after = Mem(tr[si]["stored"]).present(names, vals, al)
                if cur in before and not (before & sup):
                    old_after = bool(after & sup); cur_after = cur in after
                    c = {(False, True): "kept_current", (True, True): "added_stale_alongside", (True, False): "replaced_by_stale", (False, False): "both_dropped"}[(old_after, cur_after)]
                    ev["late_stale"][c] = ev["late_stale"].get(c, 0) + 1; pe["late_stale"].setdefault(eid, []).append(c)
                break
    for k in ev:
        n = sum(ev[k].values())
        print(name, k, f"n={n}", {c: (round(v / n, 3), boot(pe[k], c)) for c, v in sorted(ev[k].items())})
