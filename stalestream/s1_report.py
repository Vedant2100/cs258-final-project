"""S1 writer-size competence gate report (STATUS 2026-12-01 preregistration, 2026-12-02 S1 amendment, 2026-12-03
audit 2; CPU only, read-only).

Every prompted arm has 3 runs (writer and reader), used as pseudo-seeds: the 0.6B / 4B / 8B arms from
runs/ext/s1_size_gate_3run (k1-k3); the 1.7B references prompted_1.7b and prompted_1.7b_fit (fit_terse) from the
core files plus, on fresh, the V12 reruns (runs/ext/v12_reruns/r1, r2) and, on val, the S1 runs k2, k3. GRPO is
the core 3e-5 seeds 0-2. Fresh (Qwen3-4B reader) is the headline; val alongside; Phi-3.5 on the episodes parsed by
every file of both compared arms (`phi_parsed.parsed_ids`, §4 / §8.12, G7). Per arm: EM per run, per-category EM,
parse failure, truncation and raw tokens (writer traces), stale measures per run (verification/h_stale_cause.py).
Comparisons for each of {0.6B, 4B, 8B} x {untrained, fit} on overall EM and conflict EM against prompted_1.7b and
against GRPO with the §2.1 two-level bootstrap (runs or seeds within arm, episodes jointly, 4,000 draws, seed 0) at
95%, and against GRPO on conflict EM at 98.75% for the preregistered trigger: any of {4B, 8B} x {untrained, fit}
with fresh conflict EM above GRPO's and the 98.75% CI of the difference excluding 0.

  python -m stalestream.s1_report --runs runs --data data --out s1.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from .matched_report import rows, stale
from .phi_parsed import parsed_ids

SIZES = ["0.6b", "4b", "8b"]
K = (1, 2, 3)


def boot(A, B, ids, level=0.95, n=4000):
    rng = random.Random(0)
    bs = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]
        sb = [rng.choice(B) for _ in B]
        e = [rng.choice(ids) for _ in ids]
        bs.append(st.mean(st.mean(x[i] for i in e) for x in sa) - st.mean(st.mean(x[i] for i in e) for x in sb))
    bs.sort()
    a = (1 - level) / 2
    return bs[int(a * n)], bs[int((1 - a) * n) - 1]


def conflict_em(r):
    h = [x for x, c in zip(r["hits"], r["categories"]) if c == "conflict"]
    return st.mean(h) if h else None


def pick(path, arm):
    out = rows(path, arm)
    if not out:
        raise SystemExit(f"{path}: no rows for {arm}")
    return out


def groups_for(R, C, V, sp, sfx, choice):
    g = {}
    for s in SIZES:
        if sp == "fresh":
            g[f"prompted_{s}"] = [pick(R / f"eval_fresh_k{k}{sfx}.jsonl", f"prompted_{s}") for k in K]
            g[f"prompted_{s}_fit"] = [pick(R / f"eval_fresh_k{k}{sfx}.jsonl", f"prompted_{s}_fit") for k in K]
        else:
            k1 = R / f"eval_val_{s}_k1{sfx}.jsonl"
            g[f"prompted_{s}"] = [pick(k1, f"prompted_{s}")] + [pick(R / f"eval_val_{s}_k{k}{sfx}.jsonl", f"prompted_{s}")
                                                               for k in (2, 3)]
            g[f"prompted_{s}_fit"] = [pick(k1, f"prompted_{s}_{choice[s]}")] + [
                pick(R / f"eval_val_{s}_k{k}{sfx}.jsonl", f"prompted_{s}_fit") for k in (2, 3)]
    g["GRPO"] = [rows(C / f"grpo_lr3e-5_s{s}" / f"eval_grpo_{sp}{sfx}.jsonl") for s in range(3)]
    for arm, core in (("prompted_1.7b", f"baselines_{sp}"), ("prompted_1.7b_fit", f"fit_{sp}")):
        first = pick(C / core / f"eval_{sp}{sfx}.jsonl", arm)
        if sp == "fresh":
            g[arm] = [first] + [pick(V / r / f"eval_writers{sfx}.jsonl", arm) for r in ("r1", "r2")]
        else:
            g[arm] = [first] + [pick(R / f"eval_val_1.7b_k{k}{sfx}.jsonl", arm) for k in (2, 3)]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C, R, V = a.runs / "core", a.runs / "ext" / "s1_size_gate_3run", a.runs / "ext" / "v12_reruns"
    fc = {s: json.loads((R / f"fit_choice_{s}.json").read_text()) for s in SIZES}
    choice = {s: fc[s]["variant"] for s in SIZES}
    out = {"fit_choice": fc, "parity": [json.loads(l) for l in open(R / "progress.log") if l.startswith('{"parity')]}
    for sp, ddir, sfile in (("fresh", "v4_fresh", "test"), ("val", "v4", "val")):
        eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / ddir / f"{sfile}.jsonl"))}
        ids = sorted(eps)
        res = {}
        for rd, sfx in (("qwen", ""), ("phi", "_phi")):
            groups = groups_for(R, C, V, sp, sfx, choice)
            for g, v in groups.items():
                for rr in v:
                    if sorted(rr) != ids:
                        raise SystemExit(f"{sp} {rd} {g}: episode set differs from the data")
                    for eid, r in rr.items():
                        if r["gold"] != eps[eid]["hidden"]["answers"]:
                            raise SystemExit(f"{sp} {rd} {g} {eid}: gold differs from the data")
            t = {"arms": {}, "diffs": {}}
            for g, v in groups.items():
                cats = {}
                for rr in v:
                    for r in rr.values():
                        for h, c in zip(r["hits"], r["categories"]):
                            cats.setdefault(c, []).append(h)
                tr = [x for rr in v for r in rr.values() for x in (r.get("trace") or [])]
                per = [round(st.mean(r["qa_exact_match"] for r in rr.values()), 4) for rr in v]
                t["arms"][g] = {"em": round(st.mean(per), 4), "per_run": per, "range": round(max(per) - min(per), 4),
                                "parse_fail": [round(sum(not r["list_parsed"] for r in rr.values()) / len(ids), 4) for rr in v],
                                "per_category": {c: round(st.mean(h), 4) for c, h in sorted(cats.items())}}
                if tr and isinstance(tr[0], dict) and "raw_tokens" in tr[0]:
                    t["arms"][g]["raw_tokens_mean"] = round(st.mean(x["raw_tokens"] for x in tr), 1)
                    t["arms"][g]["truncated_share"] = round(st.mean(x["raw_tokens"] > 160 for x in tr), 4)

            def em_of(g, key):
                return [{e: (r["qa_exact_match"] if key == "overall" else conflict_em(r)) for e, r in rr.items()}
                        for rr in groups[g]]
            for x in [f"prompted_{s}" for s in SIZES] + [f"prompted_{s}_fit" for s in SIZES]:
                for y in ("prompted_1.7b", "GRPO"):
                    pid = parsed_ids(groups[x] + groups[y]) if rd == "phi" else ids
                    for key in ("overall", "conflict"):
                        A, B = em_of(x, key), em_of(y, key)
                        d = st.mean(st.mean(e[i] for i in pid) for e in A) - st.mean(st.mean(e[i] for i in pid) for e in B)
                        lo, hi = boot(A, B, pid)
                        row = {"d": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(pid)}
                        if y == "GRPO" and key == "conflict":
                            lo2, hi2 = boot(A, B, pid, level=0.9875)
                            row["ci9875"] = [round(lo2, 4), round(hi2, 4)]
                        t["diffs"][f"{x} - {y} ({key})"] = row
            res[rd] = t
        specs = []
        for s in SIZES:
            for k in K:
                if sp == "fresh":
                    f = R / f"eval_fresh_k{k}.jsonl"
                    specs += [f"prompted_{s}_k{k}={f}@prompted_{s}", f"prompted_{s}_fit_k{k}={f}@prompted_{s}_fit"]
                else:
                    f = R / f"eval_val_{s}_k{k}.jsonl"
                    fit_arm = f"prompted_{s}_{choice[s]}" if k == 1 else f"prompted_{s}_fit"
                    specs += [f"prompted_{s}_k{k}={f}@prompted_{s}", f"prompted_{s}_fit_k{k}={f}@{fit_arm}"]
        res["stale"] = stale(Path(__file__).resolve().parents[1], C, a.data / ddir, sfile, specs)
        out[sp] = res
    q = out["fresh"]["qwen"]["diffs"]
    trig = {x: q[f"{x} - GRPO (conflict)"] for x in ("prompted_4b", "prompted_4b_fit", "prompted_8b", "prompted_8b_fit")}
    out["trigger"] = {"rows": trig, "triggered": any(v["d"] > 0 and v["ci9875"][0] > 0 for v in trig.values())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["trigger"], indent=1))


if __name__ == "__main__":
    main()
