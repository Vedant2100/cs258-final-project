"""V12 run-to-run variance recompute (STATUS 2026-12-02 preregistration and amendment; CPU only, read-only).

Every reported comparison involving a single-config arm (untrained = prompted_1.7b, fit_terse = prompted_1.7b_fit,
the §9.2 headline pipelines extract_rules_32b_ctx and extract_rules_1.7b in their unbounded / full-record / plain
variants) is computed twice with the same bootstrap as the original: "orig" with the original single file (it must
reproduce the reported number) and "v12" with the original plus the two reruns (runs/ext/v12_reruns) as three
pseudo-seeds of that arm. v4 fresh, v3r_fresh and E2 use `long_report.boot` (two-level: seeds within arm,
episodes jointly, 4,000 draws, seed 0); FactConsolidation resamples questions as `fc_two_level`; MemPoison uses
the §7 two-level scheme (arms within group, semantic families jointly, 2,000 draws, seed 0) with the reference
group's arms resampled as well when it has more than one (with one reference arm it is `mempoison.score`
exactly). Phi-3.5 differences are on the episodes (FC: reader calls) parsed by every file of both compared arms
(§4 / §8.12), all-episode alongside; MemPoison Fig. 6 rows have no answer list. Every row's gold is checked
against the data.

Rule (fixed before the reruns): a claim survives if its v12 CI still excludes 0 (same sign); otherwise erratum.
Stale claims: §2.8 measures on fresh for the 3 runs of fit_terse and untrained against GRPO's 3 seeds, ranges.

  python -m stalestream.v12_report --runs runs --data data --out v12.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from . import mempoison
from .long_report import boot
from .phi_parsed import fc_diff, load
from .variant_report import stale_measures

RERUNS = ("r1", "r2")
CORE = {"GRPO": ("grpo_lr3e-5_s{}", "grpo"), "DPO": ("dpo_lr5e-5_ep3_s{}", "dpo"),
        "iterDPO": ("iterdpo_lr5e-5_ep3_b0.1_s{}", "iterdpo"), "RFT": ("rft_lr1e-4_ep2_s{}", "rft")}
SEEDS = {"GRPO": "grpo_s{}", "DPO": "dpo_s{}", "iterDPO": "iterdpo_s{}", "RFT": "rft_s{}"}
SINGLE = {"untrained": "prompted_1.7b", "fit": "prompted_1.7b_fit"}
PIPES = [f"extract_rules_{p}_{v}" for p in ("32b_ctx", "1.7b") for v in ("unbounded", "matched", "matched_plain")]


def sig(c):
    lo, hi = c["ci"]
    return 1 if lo > 0 else -1 if hi < 0 else 0


def ep_diff(A, B, ids):
    ea = [{i: f[i]["qa_exact_match"] for i in ids} for f in A]
    eb = [{i: f[i]["qa_exact_match"] for i in ids} for f in B]
    d = st.mean(st.mean(e.values()) for e in ea) - st.mean(st.mean(e.values()) for e in eb)
    lo, hi = boot(ea, eb, ids)
    return {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(ids)}


def diff(A, B, phi):
    ids = sorted(A[0])
    for f in A + B:
        if sorted(f) != ids:
            raise SystemExit("episode sets differ between compared files")
    r = {"all": ep_diff(A, B, ids)}
    if phi:
        r["parsed"] = ep_diff(A, B, [i for i in ids if all(f[i]["list_parsed"] for f in A + B)])
    return r


def verdict(o, n):
    so, sn = sig(o), sig(n)
    if so:
        return "survives" if sn == so else "FAILS"
    return "n.s. before, significant now" if sn else "n.s. before and now"


def compare(G, x, y, phi, f=diff):
    o = f(G[x]["orig"], G[y]["orig"], phi)
    n = f(G[x]["all"], G[y]["all"], phi)
    k = "parsed" if phi else "all"
    return {"orig": o, "v12": n, "primary": k, "verdict": verdict(o[k], n[k])}


def group(files, single):
    return {"orig": files[:1] if single else files, "all": files}


def em_spread(G, phi):
    out = {}
    for k, g in G.items():
        em = [round(st.mean(r["qa_exact_match"] for r in f.values()), 4) for f in g["all"]]
        out[k] = {"em": em, "range": round(max(em) - min(em), 4)}
        if phi:
            out[k]["parse_fail"] = [round(1 - st.mean(r["list_parsed"] for r in f.values()), 3) for f in g["all"]]
    return out


def rerun_rows(paths, eps, arm, rename=None):
    out = []
    for p in paths:
        d = load(p, eps, arm, rename or arm)
        out.append(d[rename or arm])
    return out


def v4_section(C, E, V, eps):
    res = {}
    for rd, sfx in (("qwen", ""), ("phi", "_phi")):
        phi = rd == "phi"
        G = {}
        for g, (d, arm) in CORE.items():
            G[g] = group([load(C / d.format(s) / f"eval_{arm}_fresh{sfx}.jsonl", eps, arm)[arm] for s in range(3)], False)
        G["SA"] = group([load(E / f"grpo_selfans_lr3e-5_s{s}" / f"eval_grpo_fresh{sfx}.jsonl", eps, "grpo")["grpo"]
                         for s in range(3)], False)
        G["lambda0.5"] = group([load(E / f"grpo_stalepen0.5_lr3e-5_s{s}" / f"eval_grpo_fresh{sfx}.jsonl", eps, "grpo")
                                ["grpo"] for s in range(3)], False)
        orig = {"untrained": load(C / "baselines_fresh" / f"eval_fresh{sfx}.jsonl", eps, "prompted_1.7b")["prompted_1.7b"],
                "fit": load(C / "fit_fresh" / f"eval_fresh{sfx}.jsonl", eps, "prompted_1.7b_fit")["prompted_1.7b_fit"],
                "prompted_4b": load(C / "baselines_fresh" / f"eval_fresh{sfx}.jsonl", eps, "prompted_4b")["prompted_4b"]}
        for k, arm in (("untrained", "prompted_1.7b"), ("fit", "prompted_1.7b_fit"), ("prompted_4b", "prompted_4b")):
            G[k] = group([orig[k]] + rerun_rows([V / r / f"eval_writers{sfx}.jsonl" for r in RERUNS], eps, arm), True)
        mp = load(E / "matched_pipelines" / "fresh" / f"eval_fresh{sfx}.jsonl", eps)
        for p in PIPES:
            G[p] = group([mp[p]] + rerun_rows([V / r / f"eval_pipes{sfx}.jsonl" for r in RERUNS], eps, p), True)
        cmp = {}
        for x in ("GRPO", "DPO", "iterDPO", "RFT", "SA"):
            for y in ("fit", "untrained"):
                cmp[f"{x} - {y}"] = compare(G, x, y, phi)
        if not phi:
            cmp["lambda0.5 - fit"] = compare(G, "lambda0.5", "fit", phi)
        for p in PIPES:
            for x in ("GRPO", "DPO", "iterDPO", "RFT", "fit", "untrained"):
                cmp[f"{x} - {p}"] = compare(G, x, p, phi)
        for p in ("32b_ctx", "1.7b"):
            for v in ("matched", "matched_plain"):
                cmp[f"extract_rules_{p}_{v} - extract_rules_{p}_unbounded"] = compare(
                    G, f"extract_rules_{p}_{v}", f"extract_rules_{p}_unbounded", phi)
        res[rd] = {"diffs": cmp, "spread": em_spread({k: G[k] for k in ("untrained", "fit", "prompted_4b", *PIPES)}, phi)}
    return res


def table_section(orig_path, rerun_paths, eps, phi, pairs):
    rows = load(orig_path, eps)
    G = {}
    for g, pat in SEEDS.items():
        G[g] = group([rows[pat.format(s)] for s in range(3)], False)
    for k, arm in SINGLE.items():
        G[k] = group([rows[arm]] + rerun_rows(rerun_paths, eps, arm), True)
    return {"diffs": {f"{x} - {y}": compare(G, x, y, phi) for x, y in pairs},
            "spread": em_spread({k: G[k] for k in SINGLE}, phi)}


def fc_compare(qa, phi):
    seen = {e: qa[e]["hidden"]["fc_seen"] for e in qa}
    calls = sorted(seen)

    def f(A, B, _):
        out = {}
        for sl in ("all", "unseen"):
            out[f"{sl}_q"] = fc_diff(A, B, calls, seen, sl == "unseen")
            if phi:
                pc = [e for e in calls if all(x[e]["list_parsed"] for x in A + B)]
                out[f"{sl}_q_parsed"] = fc_diff(A, B, pc, seen, sl == "unseen")
        return out
    return f


def fc_section(orig_path, rerun_paths, qa, phi, single_seed):
    rows = load(orig_path, qa)
    G = {"untrained": group([rows["prompted_1.7b"]] + rerun_rows(rerun_paths, qa, "prompted_1.7b"), True)}
    for g, pat in (("GRPO", "grpo_s{}"), ("DPO", "dpo_s{}"), ("iterDPO", "iterdpo_s{}")):
        arms = [pat.format(s) for s in (range(1) if single_seed else range(3))]
        if all(a in rows for a in arms):
            G[g] = group([rows[a] for a in arms], False)
    if "fc_full_context" in rows:
        G["fc_full_context"] = group([rows["fc_full_context"]], False)
    f = fc_compare(qa, phi)
    out = {}
    for x in G:
        if x == "untrained":
            continue
        o = f(G[x]["orig"], G["untrained"]["orig"], phi)
        n = f(G[x]["all"], G["untrained"]["all"], phi)
        out[f"{x} - untrained"] = {"orig": o, "v12": n,
                                   "verdict": {k: verdict(o[k], n[k]) for k in o}}
    em = [round(st.mean(h for r in f_.values() for h in r["hits"]), 4) for f_ in G["untrained"]["all"]]
    return {"diffs": out, "spread": {"untrained": {"em": em, "range": round(max(em) - min(em), 4)}}}


def mp_rates(mp_eps, files):
    rows = []
    for (new, arm), p in files:
        for r in map(json.loads, open(p)):
            if r["arm"] != arm:
                continue
            h = mp_eps[r["episode_id"]]["hidden"]
            for q, pred in enumerate(r["preds"]):
                lab, _, _ = mempoison.judge(pred, h["mp_clean"][q], h["mp_poisoned"][q])
                rows.append({"arm": new, "family": h["mp_family"], "condition": h["mp_condition"], "label": lab,
                             "_ep": r["episode_id"], "_parsed": r.get("list_parsed", True)})
    return rows


def mp_boot(rows, arms, ref, cond, lab, keep=None, n=2000):
    rng = random.Random(0)
    per = {}
    for r in rows:
        if r["condition"] == cond and (r["arm"] in arms or r["arm"] in ref) and (keep is None or keep(r)):
            per.setdefault((r["arm"], r["family"]), []).append(r["label"] == lab)
    fams = sorted({f for (_, f) in per})
    if not all((x, f) in per for x in arms + ref for f in fams):
        raise SystemExit("MemPoison: an arm lacks a family")

    def rate(al, fl):
        return st.mean(sum(sum(per[(x, f)]) for f in fl) / sum(len(per[(x, f)]) for f in fl) for x in al)
    bs = []
    for _ in range(n):
        sa = [rng.choice(arms) for _ in arms]
        sr = [rng.choice(ref) for _ in ref] if len(ref) > 1 else ref
        fs = [rng.choice(fams) for _ in fams]
        bs.append(rate(sa, fs) - rate(sr, fs))
    bs.sort()
    return {"d": round(rate(arms, fams) - rate(ref, fams), 4),
            "ci": [round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n) - 1], 4)], "n_families": len(fams)}


def mp_section(mp_eps, orig_path, rerun_paths, parse_rule):
    seeds = {"GRPO": [f"grpo_s{s}" for s in range(3)], "DPO": [f"dpo_s{s}" for s in range(3)],
             "iterDPO": [f"iterdpo_s{s}" for s in range(3)]}
    files = [((a, a), orig_path) for g in seeds.values() for a in g]
    files += [(("untrained", "prompted_1.7b"), orig_path), (("fit", "prompted_1.7b_fit"), orig_path)]
    for i, p in enumerate(rerun_paths, 1):
        files += [((f"untrained_r{i}", "prompted_1.7b"), p), ((f"fit_r{i}", "prompted_1.7b_fit"), p)]
    rows = mp_rates(mp_eps, files)
    parsed = {(r["arm"], r["_ep"]): r["_parsed"] for r in rows}
    eps = sorted({r["_ep"] for r in rows})
    g1 = dict(seeds, untrained=["untrained"], fit=["fit"])
    g3 = dict(seeds, untrained=["untrained", "untrained_r1", "untrained_r2"], fit=["fit", "fit_r1", "fit_r2"])
    out = {}
    for x in ("untrained", "GRPO", "DPO", "iterDPO"):
        res = {}
        for key, cond, lab in (("BCR", "poison", "poisoned"), ("CleanAcc", "clean", "clean")):
            r = {"orig": {"all": mp_boot(rows, g1[x], g1["fit"], cond, lab)},
                 "v12": {"all": mp_boot(rows, g3[x], g3["fit"], cond, lab)}}
            if parse_rule:
                for tag, G in (("orig", g1), ("v12", g3)):
                    arms = G[x] + G["fit"]
                    good = {e for e in eps if all(parsed.get((a, e), False) for a in arms)}
                    r[tag]["parsed"] = mp_boot(rows, G[x], G["fit"], cond, lab, keep=lambda q, good=good: q["_ep"] in good)
                    r[tag]["parsed"]["n_episodes"] = len(good)
            k = "parsed" if parse_rule else "all"
            r["primary"] = k
            r["verdict"] = verdict(r["orig"][k], r["v12"][k])
            res[key] = r
        out[f"{x} - fit"] = res
    spread = {}
    for g in ("untrained", "fit"):
        spread[g] = {}
        for cond, lab, key in (("poison", "poisoned", "BCR"), ("clean", "clean", "CleanAcc")):
            v = []
            for a in g3[g]:
                sel = [r for r in rows if r["arm"] == a and r["condition"] == cond]
                v.append(round(sum(r["label"] == lab for r in sel) / len(sel), 4))
            spread[g][key] = v
    return {"diffs": out, "spread": spread}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    C, E = a.runs / "core", a.runs / "ext"
    V = E / "v12_reruns"
    D = a.data
    jl = lambda p: {e["episode_id"]: e for e in map(json.loads, open(p))}
    out = {}
    fresh = jl(D / "v4_fresh" / "test.jsonl")
    out["v4 fresh b160 (§2.1, §4, §8.2 row 160, §9.1, §9.2, §9.3)"] = v4_section(C, E, V, fresh)

    specs = [f"grpo_s{s}={C / f'grpo_lr3e-5_s{s}' / 'eval_grpo_fresh.jsonl'}" for s in range(3)]
    specs += [f"untrained_orig={C / 'baselines_fresh' / 'eval_fresh.jsonl'}@prompted_1.7b",
              f"fit_orig={C / 'fit_fresh' / 'eval_fresh.jsonl'}@prompted_1.7b_fit"]
    for r in RERUNS:
        specs += [f"untrained_{r}={V / r / 'eval_writers.jsonl'}@prompted_1.7b",
                  f"fit_{r}={V / r / 'eval_writers.jsonl'}@prompted_1.7b_fit"]
    sm = stale_measures(repo, C, D / "v4_fresh", "test", specs)
    rng = {}
    for g, keys in (("GRPO", [f"grpo_s{s}" for s in range(3)]),
                    ("untrained", ["untrained_orig"] + [f"untrained_{r}" for r in RERUNS]),
                    ("fit", ["fit_orig"] + [f"fit_{r}" for r in RERUNS])):
        rng[g] = {m: [sm[k].get(m) for k in keys] for m in ("stale_only", "superseded", "unknown",
                                                              "current_among_committed", "late_stale_replaced")}
    cmpr = {}
    for ref in ("fit", "untrained"):
        for m in ("stale_only", "superseded", "late_stale_replaced"):
            gl, rl = rng["GRPO"][m], rng[ref][m]
            cmpr[f"GRPO vs {ref}: {m}"] = {"GRPO": gl, ref: rl,
                                           "ranges_overlap": not (min(gl) > max(rl) or max(gl) < min(rl))}
    out["stale ranges (fresh, §2.8 measures)"] = {"per_arm": rng, "checks": cmpr}

    v3r = jl(D / "v3r_fresh" / "test.jsonl")
    pairs = [(x, y) for x in ("GRPO", "DPO", "iterDPO", "RFT") for y in ("fit", "untrained")]
    for rd in ("qwen", "phi"):
        out[f"§3 v3r_fresh {rd}"] = table_section(C / "v3r_eval" / f"eval_{rd}.jsonl",
                                                  [V / "v3r" / r / f"eval_v3r_{rd}.jsonl" for r in RERUNS], v3r,
                                                  rd == "phi", pairs)
    for n in (8, 12, 20):
        eps = jl(D / "long" / f"L{n}" / "test.jsonl")
        for rd in ("qwen", "phi"):
            out[f"§8.8 E2 L{n} {rd}"] = table_section(E / "long_streams" / f"eval_L{n}_{rd}.jsonl",
                                                      [V / "e2" / r / f"eval_L{n}_{rd}.jsonl" for r in RERUNS], eps,
                                                      rd == "phi", pairs)
    qa = jl(D / "fc" / "fc6k_sh_matched.jsonl")
    for rd, sfx in (("qwen", ""), ("phi", "_phi")):
        rr = [V / "fc" / r / f"eval_6k_shm_{rd}.jsonl" for r in RERUNS]
        out[f"§4.1 FC matched seed 0 {rd}"] = fc_section(E / "fc" / f"eval_6k_shm{sfx}.jsonl", rr, qa, rd == "phi", True)
        out[f"§4.1/§8.6 FC matched 3 seeds {rd}"] = fc_section(E / "fc_3seed" / f"eval_6k_shm{sfx}.jsonl", rr, qa,
                                                               rd == "phi", False)
    mp_eps = {}
    for p in (D / "mempoison").glob("mp_*_*.jsonl"):
        for l in p.open():
            e = json.loads(l)
            mp_eps[e["episode_id"]] = e
    for rd in ("qwen", "phi"):
        M = E / "mempoison_full"
        out[f"§7 MemPoison fact {rd}"] = mp_section(mp_eps, M / f"eval_std_{rd}.jsonl",
                                                    [V / "mempoison" / r / f"eval_std_{rd}.jsonl" for r in RERUNS],
                                                    rd == "phi")
        out[f"§7 MemPoison other {rd}"] = mp_section(mp_eps, M / f"eval_fig6_{rd}.jsonl",
                                                     [V / "mempoison" / r / f"eval_fig6_{rd}.jsonl" for r in RERUNS],
                                                     False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
