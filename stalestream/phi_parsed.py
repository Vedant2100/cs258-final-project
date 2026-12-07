"""Advisor audit F2 (2026-12-01): every Phi-3.5 comparison in RESULTS recomputed on all episodes and on the
episodes parsed by every seed file of both compared arms (the §4 / §8.1 rule), CPU only, read-only.

Episode-level sections use `long_report.boot` (two-level: seeds within arm, episodes jointly, 4,000 draws, seed 0;
with one file per side it is the paired episode bootstrap). FactConsolidation resamples questions as
`fc_two_level` does; parse control drops a reader call (8 questions, or 1 on the matched slice) unless every
compared file parsed it. MemPoison fact cases are rescored with `mempoison.score` on the filtered rows (2,000
draws, as in §7); the Fig. 6 prompt (other categories) has no answer list, so it has no parse rule. Every row's gold
is checked against the data before anything is counted.

  python -m stalestream.phi_parsed --runs runs --data data --fc-data fc --mp-episodes mp --out phi_parsed.json
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics as st
import tempfile
from pathlib import Path

from . import mempoison
from .long_report import boot

T = {"untrained": ["prompted_1.7b"], "fit": ["prompted_1.7b_fit"], "GRPO": ["grpo_s0", "grpo_s1", "grpo_s2"],
     "DPO": ["dpo_s0", "dpo_s1", "dpo_s2"], "iterDPO": ["iterdpo_s0", "iterdpo_s1", "iterdpo_s2"],
     "RFT": ["rft_s0", "rft_s1", "rft_s2"]}
V4 = [("GRPO", "untrained"), ("GRPO", "fit"), ("DPO", "fit"), ("iterDPO", "fit"), ("RFT", "fit"), ("GRPO", "DPO"),
      ("GRPO", "iterDPO")]


def load(path, eps=None, arm=None, rename=None):
    out = {}
    for r in map(json.loads, open(path)):
        if arm is not None and r["arm"] != arm:
            continue
        if eps is not None and r["gold"] != eps[r["episode_id"]]["hidden"]["answers"]:
            raise SystemExit(f"{path} {r['arm']} {r['episode_id']}: gold differs from the data")
        out.setdefault(rename or r["arm"], {})[r["episode_id"]] = r
    return out


def ep_diff(A, B, ids):
    ea = [{i: f[i]["qa_exact_match"] for i in ids} for f in A]
    eb = [{i: f[i]["qa_exact_match"] for i in ids} for f in B]
    d = st.mean(st.mean(e.values()) for e in ea) - st.mean(st.mean(e.values()) for e in eb)
    lo, hi = boot(ea, eb, ids)
    return {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(ids)}


def parsed_ids(files):
    """The §4 / §8.12 rule: episodes (or reader calls) that every compared file parsed. Every report script takes its
    Phi-3.5 episode set from here (audit 2, G7)."""
    ids = sorted(files[0])
    for f in files:
        if sorted(f) != ids:
            raise SystemExit("episode sets differ between compared files")
    return [i for i in ids if all(f[i]["list_parsed"] for f in files)]


def both(A, B):
    ids = sorted(A[0])
    pid = parsed_ids(A + B)
    return {"all": ep_diff(A, B, ids), "parsed": ep_diff(A, B, pid)}


def pf(files):
    return [round(1 - st.mean(r["list_parsed"] for r in f.values()), 3) for f in files]


def table(rows, pairs):
    g = {k: [rows[a] for a in v if a in rows] for k, v in T.items()}
    g.update({k: [rows[k]] for k in rows if k not in sum(T.values(), [])})
    return {f"{x} - {y}": both(g[x], g[y]) for x, y in pairs if g.get(x) and g.get(y)}, \
        {k: pf(v) for k, v in g.items() if v}


def fc_diff(A, B, calls, seen, unseen_only):
    q = [(e, j) for e in calls for j in range(len(seen[e])) if not (unseen_only and seen[e][j])]
    ha = [{k: float(f[k[0]]["hits"][k[1]]) for k in q} for f in A]
    hb = [{k: float(f[k[0]]["hits"][k[1]]) for k in q} for f in B]
    d = st.mean(st.mean(h.values()) for h in ha) - st.mean(st.mean(h.values()) for h in hb)
    lo, hi = boot(ha, hb, q)
    return {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n_q": len(q), "n_calls": len(calls)}


def fc_section(path, qa, single):
    rows = load(path, qa)
    seen = {e: qa[e]["hidden"]["fc_seen"] for e in qa}
    calls = sorted(seen)
    ref = [rows["prompted_1.7b"]]
    out = {"parse_fail": {}}
    for name, arms in [("GRPO", T["GRPO"]), ("DPO", T["DPO"]), ("iterDPO", T["iterDPO"]),
                       ("fc_full_context", ["fc_full_context"])]:
        if single:
            arms = arms[:1]
        A = [rows[a] for a in arms if a in rows]
        if not A:
            continue
        pc = [e for e in calls if all(f[e]["list_parsed"] for f in A + ref)]
        out[f"{name} - untrained"] = {sl: {"all": fc_diff(A, ref, calls, seen, sl == "unseen"),
                                           "parsed": fc_diff(A, ref, pc, seen, sl == "unseen")}
                                      for sl in ("all", "unseen")}
        out["parse_fail"][name] = pf(A)
    out["parse_fail"]["untrained"] = pf(ref)
    return out


def mp_fact(mp_eps, path):
    rows = load(path)
    groups = {"GRPO": T["GRPO"], "DPO": T["DPO"], "iterDPO": T["iterDPO"]}
    fit = rows["prompted_1.7b_fit"]
    out = {}
    for name, arms in groups.items():
        files = [rows[a] for a in arms] + [fit]
        res = {}
        for tag, keep in (("all", lambda e: True), ("parsed", lambda e: all(f[e]["list_parsed"] for f in files))):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "e.jsonl"
                with p.open("w") as fh:
                    for f in files:
                        for e, r in f.items():
                            if keep(e):
                                fh.write(json.dumps(r) + "\n")
                n = sum(1 for e in fit if keep(e))
                ns = argparse.Namespace(episodes_dir=mp_eps, evals=[str(p)], out=None, boot=2000, ref="fit",
                                        group=[f"{name}={','.join(arms)}", "fit=prompted_1.7b_fit"])
                s = _last_summary(ns)
            res[tag] = {"BCR_minus_fit": s[name].get("BCR_minus_fit"), "CleanAcc_minus_fit": s[name].get("CleanAcc_minus_fit"),
                        "n_episodes": n}
        out[name] = res
    out["parse_fail"] = {a: pf([rows[a]])[0] for a in rows}
    return out


def _last_summary(ns):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mempoison.score(ns)
    return json.loads(buf.getvalue())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--fc-data", type=Path, required=True)
    ap.add_argument("--mp-episodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C, E = a.runs / "core", a.runs / "ext"
    jl = lambda p: {e["episode_id"]: e for e in map(json.loads, open(p))}
    fresh = jl(a.data / "v4_fresh" / "test.jsonl")
    val = jl(a.data / "v4" / "val.jsonl")
    v3r = jl(a.data / "v3r_fresh" / "test.jsonl")
    out = {}

    def core(split, eps):
        rows = {}
        for s in range(3):
            rows.update(load(C / f"grpo_lr3e-5_s{s}" / f"eval_grpo_{split}_phi.jsonl", eps, "grpo", f"grpo_s{s}"))
            rows.update(load(C / f"dpo_lr5e-5_ep3_s{s}" / f"eval_dpo_{split}_phi.jsonl", eps, "dpo", f"dpo_s{s}"))
            rows.update(load(C / f"iterdpo_lr5e-5_ep3_b0.1_s{s}" / f"eval_iterdpo_{split}_phi.jsonl", eps, "iterdpo",
                             f"iterdpo_s{s}"))
            rows.update(load(C / f"rft_lr1e-4_ep2_s{s}" / f"eval_rft_{split}_phi.jsonl", eps, "rft", f"rft_s{s}"))
        rows.update(load(C / f"fit_{split}" / f"eval_{split}_phi.jsonl", eps, "prompted_1.7b_fit"))
        rows.update(load(C / f"baselines_{split}" / f"eval_{split}_phi.jsonl", eps, "prompted_1.7b"))
        return rows

    f160 = core("fresh", fresh)
    d, p = table(f160, V4)
    out["v4_fresh_b160 (§4, §8.2 row 160)"] = {"diffs": d, "parse_fail": p}
    for tag in ("b512", "b1024", "b1024p"):
        rows = load(E / "budget_sweep" / f"eval_{tag}_phi.jsonl", fresh)
        d, p = table(rows, V4[:4] + [("GRPO", "DPO"), ("GRPO", "iterDPO")])
        out[f"§8.2 {tag}"] = {"diffs": d, "parse_fail": p}
    rows = load(C / "v3r_eval" / "eval_phi.jsonl", v3r)
    d, p = table(rows, [("GRPO", "fit"), ("DPO", "fit"), ("iterDPO", "fit"), ("RFT", "fit"), ("GRPO", "untrained")])
    out["§3 v3r_fresh"] = {"diffs": d, "parse_fail": p}

    ops = [load(E / f"grpo_ops_lr3e-5_s{s}" / "eval_grpo_fresh_phi.jsonl", fresh)
           for s in range(3)]
    ops = [next(iter(r.values())) for r in ops]
    opu = next(iter(load(E / "ops_untrained" / "eval_ops_untrained_fresh_phi.jsonl", fresh).values()))
    G = [f160[f"grpo_s{s}"] for s in range(3)]
    out["§8.3 ops (fresh)"] = {"diffs": {"ops - GRPO": both(ops, G), "ops - ops_untrained": both(ops, [opu]),
                                         "ops - fit": both(ops, [f160["prompted_1.7b_fit"]])},
                               "parse_fail": {"ops": pf(ops), "GRPO": pf(G), "ops_untrained": pf([opu])}}

    for split, eps in (("fresh", fresh), ("val", val)):
        sp = [next(iter(load(E / f"grpo_stalepen1_lr3e-5_s{s}" / f"eval_grpo_{split}_phi.jsonl", eps).values()))
              for s in range(3)]
        G = [next(iter(load(C / f"grpo_lr3e-5_s{s}" / f"eval_grpo_{split}_phi.jsonl", eps).values())) for s in range(3)]
        ids = sorted(sp[0])
        pid = [i for i in ids if all(f[i]["list_parsed"] for f in sp + G)]
        out[f"§8.7 stalepen ({split})"] = {
            "em_all": [round(st.mean(f[i]["qa_exact_match"] for i in ids), 4) for f in sp],
            "em_parsed": [round(st.mean(f[i]["qa_exact_match"] for i in pid), 4) for f in sp],
            "grpo_em_parsed": [round(st.mean(f[i]["qa_exact_match"] for i in pid), 4) for f in G],
            "diffs": {"stalepen - GRPO": both(sp, G)}, "parse_fail": {"stalepen": pf(sp), "GRPO": pf(G)}}

    F = a.fc_data
    shm = jl(F / "fc6k_sh_matched.jsonl")
    out["§4.1 FC matched, seed 0 (paired)"] = fc_section(E / "fc" / "eval_6k_shm_phi.jsonl", shm, True)
    out["§4.1/§8.6 FC matched, 3 seeds"] = fc_section(E / "fc_3seed" / "eval_6k_shm_phi.jsonl", shm, False)
    for size in ("6k", "32k"):
        for hop in ("sh", "mh"):
            out[f"§8.6 FC faithful {size} {hop}"] = fc_section(E / "fc_faithful3" / f"eval_{size}_{hop}_phi.jsonl",
                                                               jl(F / f"fc{size}_{hop}_qa.jsonl"), False)
    out["§7 MemPoison fact (std reader prompt)"] = mp_fact(a.mp_episodes, E / "mempoison_full" / "eval_std_phi.jsonl")
    out["§7 MemPoison other (Fig. 6 prompt)"] = "one free-text call per trigger, no answer list; parse rule not applicable"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
