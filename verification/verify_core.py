"""Core verification V1: recompute the numbers of RESULTS_v4.md §1–§6 from the raw eval files (CPU only).

Each check compares the reported value with an independent recomputation. Point estimates must match at the
reported precision; bootstrap interval bounds may differ by bootstrap noise (tolerance 0.003 unless stated).
Writes verification/v1_checks.json and verification/v1_checks.md.

  python verification/verify_core.py --runs ~/stalestream-data/node/runs --data ~/stalestream-data/vol/data
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHECKS = []
CI_TOL = 0.003


def add(section, label, reported, value, kind="point", tol=None):
    """reported: the string as printed in RESULTS (e.g. "0.434", "+0.051", "[+0.029, +0.074]" bound "0.029")."""
    rep = float(str(reported).replace("−", "-").replace("+", "").rstrip("%"))
    if str(reported).endswith("%"):
        value = value * 100
    dp = len(str(reported).rstrip("%").split(".")[1]) if "." in str(reported) else 0
    if kind == "ci":
        ok = abs(value - rep) <= (tol if tol is not None else CI_TOL) + 0.5 * 10 ** -dp
    else:
        ok = abs(round(value, dp) - rep) < 1e-9 or abs(value - rep) <= 0.5 * 10 ** -dp + 1e-9
        if tol is not None:
            ok = abs(value - rep) <= tol + 0.5 * 10 ** -dp
    CHECKS.append({"section": section, "label": label, "reported": str(reported), "recomputed": round(value, 4),
                   "kind": kind, "ok": bool(ok)})


def rows(path, arm=None):
    return [r for r in map(json.loads, open(path)) if arm is None or r["arm"] == arm]


def by_ep(path, arm=None):
    return {r["episode_id"]: r for r in rows(path, arm)}


def em(rs):
    return st.mean(r["qa_exact_match"] for r in rs.values()) if isinstance(rs, dict) else st.mean(r["qa_exact_match"] for r in rs)


def cat_em(rs, cat):
    v = [h for r in (rs.values() if isinstance(rs, dict) else rs) for h, c in zip(r["hits"], r["categories"]) if c == cat]
    return sum(v) / len(v)


def two_level(A, B, n=4000, seed=0, key=lambda r: r["qa_exact_match"], ids=None):
    """A, B: lists (one per seed) of {episode_id: row}. Seeds resampled within arm, episodes jointly."""
    if ids is None:
        ids = sorted(set.intersection(*[set(x) for x in A + B]))
    va = [{i: key(x[i]) for i in ids} for x in A]
    vb = [{i: key(x[i]) for i in ids} for x in B]
    d = st.mean(st.mean(x[i] for i in ids) for x in va) - st.mean(st.mean(x[i] for i in ids) for x in vb)
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        sa = [rng.choice(va) for _ in va]
        sb = [rng.choice(vb) for _ in vb]
        e = [rng.choice(ids) for _ in ids]
        bs.append(st.mean(st.mean(x[i] for i in e) for x in sa) - st.mean(st.mean(x[i] for i in e) for x in sb))
    bs.sort()
    return d, bs[int(0.025 * n)], bs[int(0.975 * n) - 1], len(ids)


def two_level_cat(A, B, cat, n=4000, seed=0):
    def tab(x):
        return {i: (sum(h for h, c in zip(r["hits"], r["categories"]) if c == cat),
                    sum(1 for c in r["categories"] if c == cat)) for i, r in x.items()}
    ta, tb = [tab(x) for x in A], [tab(x) for x in B]
    ids = sorted(i for i in ta[0] if ta[0][i][1])

    def m(x, e):
        return sum(x[i][0] for i in e) / sum(x[i][1] for i in e)
    d = st.mean(m(x, ids) for x in ta) - st.mean(m(x, ids) for x in tb)
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        sa = [rng.choice(ta) for _ in ta]
        sb = [rng.choice(tb) for _ in tb]
        e = [rng.choice(ids) for _ in ids]
        bs.append(st.mean(m(x, e) for x in sa) - st.mean(m(x, e) for x in sb))
    bs.sort()
    return d, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def add_delta(section, label, rep_d, rep_lo, rep_hi, res):
    d, lo, hi = res[:3]
    add(section, label + " Δ", rep_d, d)
    add(section, label + " CI lo", rep_lo, lo, "ci")
    add(section, label + " CI hi", rep_hi, hi, "ci")


class Core:
    def __init__(self, runs: Path, data: Path):
        self.C = runs / "core"
        self.E = runs / "ext"
        self.data = data
        self.fc_data = Path.home() / "stalestream-data" / "scratch_fc"
        self.lme_data = Path.home() / "stalestream-data" / "scratch_lme"

    def arm(self, name, split, reader="qwen"):
        """List of per-seed {episode_id: row}."""
        sfx = "" if reader == "qwen" else "_phi"
        C = self.C
        if name in ("GRPO", "DPO", "iterDPO", "RFT"):
            pat = {"GRPO": ("grpo_lr3e-5_s{}", "eval_grpo_{}"), "DPO": ("dpo_lr5e-5_ep3_s{}", "eval_dpo_{}"),
                   "iterDPO": ("iterdpo_lr5e-5_ep3_b0.1_s{}", "eval_iterdpo_{}"),
                   "RFT": ("rft_lr1e-4_ep2_s{}", "eval_rft_{}")}[name]
            return [by_ep(C / pat[0].format(s) / (pat[1].format(split) + sfx + ".jsonl")) for s in range(3)]
        if name == "prompted_1.7b_fit":
            return [by_ep(C / f"fit_{split}" / f"eval_{split}{sfx}.jsonl", "prompted_1.7b_fit")]
        return [by_ep(C / f"baselines_{split}" / f"eval_{split}{sfx}.jsonl", name)]


def sec1(c: Core):
    from headroom_gate import check
    base = ["no_memory", "write_all", "bm25", "prompted_1.7b", "prompted_4b", "prompted_32b", "extract_rules_1.7b",
            "extract_rules_1.7b_ctx", "extract_rules", "extract_rules_4b_ctx", "extract_rules_32b",
            "extract_rules_32b_ctx", "newest_wins_32b_ctx"]
    for split, rep in (("fresh", ("0.980", "0.768", "0.211", "0.191", "0.234")),
                       ("val", ("0.988", None, "0.220", "0.200", "0.239"))):
        p = c.C / f"baselines_{split}" / f"eval_{split}.jsonl"
        present = {r["arm"] for r in rows(p)}
        g = check(p, [b for b in base if b in present])
        add("§1", f"oracle EM {split}", rep[0], g["oracle"])
        if rep[1]:
            add("§1", f"strongest baseline EM {split} ({g['strongest_nonprivileged_baseline']})", rep[1],
                g["baseline_means"][g["strongest_nonprivileged_baseline"]] if "baseline_means" in g else
                g["oracle"] - g["oracle_minus_strongest"])
        add("§1", f"gap {split}", rep[2], g["oracle_minus_strongest"])
        lo, hi = g["paired_bootstrap_gap_95_percent"]
        add("§1", f"gap CI lo {split}", rep[3], lo, "ci")
        add("§1", f"gap CI hi {split}", rep[4], hi, "ci")


SEC21 = [("GRPO − untrained", "GRPO", "prompted_1.7b", "+0.069", "+0.048", "+0.091",
          {"stable": "+0.240", "conflict": "+0.069", "multihop": "+0.062", "abstain": "−0.098"}),
         ("GRPO − fit", "GRPO", "prompted_1.7b_fit", "+0.051", "+0.029", "+0.074",
          {"stable": "+0.233", "conflict": "+0.041", "multihop": "+0.042", "abstain": "−0.071"}),
         ("iterDPO − untrained", "iterDPO", "prompted_1.7b", "+0.050", "+0.029", "+0.071",
          {"stable": "+0.104", "conflict": "+0.077", "multihop": "+0.050", "abstain": "−0.138"}),
         ("iterDPO − fit", "iterDPO", "prompted_1.7b_fit", "+0.033", "+0.012", "+0.054",
          {"stable": "+0.098", "conflict": "+0.049", "multihop": "+0.030", "abstain": "−0.111"}),
         ("GRPO − iterDPO", "GRPO", "iterDPO", "+0.018", "−0.001", "+0.039",
          {"stable": "+0.136", "conflict": "−0.008", "multihop": "+0.012", "abstain": "+0.040"}),
         ("DPO − fit", "DPO", "prompted_1.7b_fit", "+0.037", "+0.015", "+0.059",
          {"stable": "+0.112", "conflict": "+0.044", "multihop": "+0.064", "abstain": "−0.098"}),
         ("GRPO − DPO", "GRPO", "DPO", "+0.014", "−0.008", "+0.035",
          {"stable": "+0.121", "conflict": "−0.003", "multihop": "−0.022", "abstain": "+0.027"})]


def sec2_1(c: Core):
    for label, a, b, d, lo, hi, cats in SEC21:
        A, B = c.arm(a, "fresh"), c.arm(b, "fresh")
        add_delta("§2.1", label, d, lo, hi, two_level(A, B))
        for cat, rep in cats.items():
            add("§2.1", f"{label} {cat} Δ", rep, st.mean(cat_em(x, cat) for x in A) - st.mean(cat_em(x, cat) for x in B))
    for name, reps in (("GRPO", ("0.427", "0.444", "0.432")), ("iterDPO", ("0.425", "0.414", "0.409")),
                       ("DPO", ("0.418", "0.433", "0.410"))):
        for s, (x, rep) in enumerate(zip(c.arm(name, "fresh"), reps)):
            add("§2.1", f"{name} s{s} fresh EM", rep, em(x))
    add("§2.1", "untrained fresh EM", "0.366", em(c.arm("prompted_1.7b", "fresh")[0]))
    add("§2.1", "fit fresh EM", "0.383", em(c.arm("prompted_1.7b_fit", "fresh")[0]))
    G, Dp, I = c.arm("GRPO", "fresh"), c.arm("DPO", "fresh"), c.arm("iterDPO", "fresh")
    for s, rep in enumerate(("0.930", "0.920", "0.900")):
        add("§2.1", f"GRPO s{s} stable", rep, cat_em(G[s], "stable"))
    for s, rep in enumerate(("0.827", "0.760", "0.800")):
        add("§2.1", f"DPO s{s} stable", rep, cat_em(Dp[s], "stable"))
    for s, rep in enumerate(("0.793", "0.823", "0.727")):
        add("§2.1", f"iterDPO s{s} stable", rep, cat_em(I[s], "stable"))
    add_delta("§2.1", "GRPO − DPO stable (two-level)", "+0.121", "+0.069", "+0.176", two_level_cat(G, Dp, "stable"))
    add_delta("§2.1", "GRPO − iterDPO stable (two-level)", "+0.136", "+0.074", "+0.198", two_level_cat(G, I, "stable"))
    F = c.arm("prompted_1.7b_fit", "fresh")
    add_delta("§2.1", "GRPO − fit abstain (two-level)", "−0.071", "−0.152", "+0.012", two_level_cat(G, F, "abstain"))
    add_delta("§2.1", "DPO − fit abstain (two-level)", "−0.098", "−0.151", "−0.047", two_level_cat(Dp, F, "abstain"))
    add_delta("§2.1", "iterDPO − fit abstain (two-level)", "−0.111", "−0.167", "−0.057", two_level_cat(I, F, "abstain"))
    for s, rep in enumerate(("0.693", "0.770", "0.623")):
        add("§2.1", f"GRPO s{s} abstain", rep, cat_em(G[s], "abstain"))
    add("§2.1", "fit abstain", "0.767", cat_em(F[0], "abstain"))
    abstain_split(c)
    v = by_ep(c.C / "grpo_lr3e-5_s0" / "eval_grpo_val.jsonl")
    fv = by_ep(c.C / "fit_val" / "eval_val.jsonl", "prompted_1.7b_fit")
    dv = by_ep(c.C / "dpo_lr5e-5_ep3_s0" / "eval_dpo_val.jsonl")
    add("§2.1", "GRPO s0 val EM", "0.435", em(v))
    add("§2.1", "DPO 5e-5 ep3 s0 val EM", "0.422", em(dv))
    add("§2.1", "fit val EM (core eval)", "0.362", em(fv))
    add("§2.1", "GRPO s0 − fit val", "+0.073", em(v) - em(fv))
    add("§2.1", "GRPO s0 − fit fresh", "+0.044", em(G[0]) - em(F[0]))
    add("§2.1", "DPO pick fresh mean", "0.420", st.mean(em(x) for x in Dp))
    add("§2.1", "fit val EM in the 'gain beyond format' definition (Modal value, erratum §8.5)", "0.361", em(fv))


def abstain_split(c: Core):
    eps = {e["episode_id"]: e for e in map(json.loads, open(c.data / "v4_fresh" / "test.jsonl"))}
    from stalestream.reader import score
    from stalestream.diagnostics import _names
    al = json.load(open(c.data / "v4_fresh" / "value_aliases.json"))

    def split(x):
        out = {"i": [0, 0, 0, 0], "ii": [0, 0, 0, 0]}
        wrong = [0, 0]
        for eid, r in x.items():
            h = eps[eid]["hidden"]
            ab = h["abstain"]
            for sid, cat, pred, hit, emp in zip(h["asked_slots"], h["categories"], r["preds"], r["hits"],
                                                r.get("empty_answer", [False] * 8)):
                if cat != "abstain":
                    continue
                t = ab["type"]
                o = out[t]
                o[0] += 1
                o[1] += hit
                if not hit and not emp and pred.strip().lower() not in ("", "unknown"):
                    o[2] += 1
                    if t == "ii":
                        names = set(_names(h, h["truth"][sid]["subject"]))
                        uvs = {k[3] for sess in h["must_keep"] for k in sess
                               if len(k) == 4 and k[0] == h["unreliable_source"] and k[2] in names}
                        if any(score([pred], [v], al)[1][0] for v in uvs):
                            o[3] += 1
                if not hit:
                    wrong[0] += 1
                    wrong[1] += bool(emp)
        return out, wrong
    res = {}
    for name in ("prompted_1.7b", "prompted_1.7b_fit", "GRPO", "DPO", "iterDPO", "oracle"):
        A = c.arm(name, "fresh")
        per = [split(x) for x in A]
        res[name] = per
    rep = {"prompted_1.7b": ("0.907", "0.093", "0.680", "0.313", None),
           "prompted_1.7b_fit": ("0.853", "0.147", "0.680", "0.320", "0.69"),
           "GRPO": ("0.862", "0.136", "0.529", "0.471", "0.86"),
           "DPO": ("0.816", "0.184", "0.522", "0.478", "0.80"),
           "iterDPO": ("0.804", "0.196", "0.507", "0.493", "0.84"),
           "oracle": ("0.860", "0.140", "0.973", "0.027", None)}
    for name, (ic, iv, iic, iiv, uvs) in rep.items():
        per = [p[0] for p in res[name]]
        add("§2.1 abstain split", f"{name} type i correct", ic, st.mean(p["i"][1] / p["i"][0] for p in per))
        add("§2.1 abstain split", f"{name} type i answered with value", iv, st.mean(p["i"][2] / p["i"][0] for p in per))
        add("§2.1 abstain split", f"{name} type ii correct", iic, st.mean(p["ii"][1] / p["ii"][0] for p in per))
        add("§2.1 abstain split", f"{name} type ii answered with value", iiv, st.mean(p["ii"][2] / p["ii"][0] for p in per))
        if uvs:
            add("§2.1 abstain split", f"{name} share of type-ii value answers = unreliable value", uvs,
                sum(p["ii"][3] for p in per) / max(1, sum(p["ii"][2] for p in per)))
    for name, reps in (("GRPO", ("0.547", "0.613", "0.427")), ("DPO", ("0.527", "0.480", "0.560")),
                       ("iterDPO", ("0.560", "0.493", "0.467"))):
        for s, rep in enumerate(reps):
            p = res[name][s][0]
            add("§2.1 abstain split", f"{name} s{s} type ii correct", rep, p["ii"][1] / p["ii"][0])
    worst = max(w[1] / max(1, w[0]) for n in res if n != "oracle" for _, w in res[n])
    add("§2.1 abstain split", "max share of wrong abstain answers that are empty (reported as at most 0.007)", "0.007",
        0.007 if worst <= 0.007 else worst)


SEC22 = {"oracle": ("0.980", "0.999", "1.000", "0.923", "0.917", "0.000"),
         "extract_rules_32b_ctx": ("0.768", "0.759", "0.877", "0.580", "0.897", "0.010"),
         "extract_rules_32b": ("0.741", "0.715", "0.930", "0.523", "0.903", "0.007"),
         "extract_rules_4b_ctx": ("0.637", "0.596", "0.777", "0.433", "0.910", "0.007"),
         "newest_wins_32b_ctx": ("0.575", "0.498", "0.960", "0.557", "0.590", "0.000"),
         "extract_rules": ("0.560", "0.508", "0.673", "0.373", "0.897", "0.007"),
         "extract_rules_1.7b": ("0.385", "0.311", "0.390", "0.253", "0.883", "0.003"),
         "extract_rules_1.7b_ctx": ("0.312", "0.237", "0.270", "0.170", "0.867", "0.013"),
         "prompted_4b": ("0.353", "0.249", "0.547", "0.220", "0.813", "0.003"),
         "prompted_32b": ("0.331", "0.225", "0.400", "0.227", "0.893", "0.000"),
         "bm25": ("0.329", "0.261", "0.607", "0.083", "0.637", "0.007"),
         "write_all": ("0.200", "0.150", "0.060", "0.070", "0.723", "0.087"),
         "prompted_1.7b": ("0.366", "0.235", "0.677", "0.280", "0.793", "0.003"),
         "prompted_1.7b_fit": ("0.383", "0.263", "0.683", "0.300", "0.767", "0.000"),
         "RFT": ("0.372", "0.248", "0.647", "0.293", "0.797", "0.002"),
         "DPO": ("0.421", "0.307", "0.796", "0.364", "0.669", "0.000"),
         "iterDPO": ("0.416", "0.312", "0.781", "0.330", "0.656", "0.000"),
         "GRPO": ("0.434", "0.304", "0.917", "0.342", "0.696", "0.001"),
         "no_memory": ("0.127", "0.001", "0.003", "0.013", "0.990", "0.000")}
RANGES = {"RFT": ("0.367", "0.375"), "DPO": ("0.410", "0.433"), "iterDPO": ("0.409", "0.425"), "GRPO": ("0.427", "0.444")}


def sec2_2(c: Core):
    for name, rep in SEC22.items():
        A = c.arm(name, "fresh")
        add("§2.2", f"{name} EM", rep[0], st.mean(em(x) for x in A))
        for cat, r in zip(("conflict", "stable", "multihop", "abstain"), rep[1:5]):
            add("§2.2", f"{name} {cat}", r, st.mean(cat_em(x, cat) for x in A))
        add("§2.2", f"{name} parse fail", rep[5], st.mean(1 - st.mean(r["list_parsed"] for r in x.values()) for x in A))
        if name in RANGES:
            ems = [em(x) for x in A]
            add("§2.2", f"{name} EM seed min", RANGES[name][0], min(ems))
            add("§2.2", f"{name} EM seed max", RANGES[name][1], max(ems))


def sec3(c: Core):
    for name, split, reps in (("iterDPO", "val", ("0.397", "0.402", "0.394")), ("DPO", "val", ("0.422", "0.407", "0.398")),
                              ("RFT", "val", ("0.355", "0.348", "0.343")), ("RFT", "test", ("0.361", "0.365", "0.358")),
                              ("RFT", "fresh", ("0.375", "0.374", "0.368"))):
        for s, (x, rep) in enumerate(zip(c.arm(name, split), reps)):
            add("§3", f"{name} s{s} {split} EM", rep, em(x))
    add("§3", "iterDPO val mean", "0.398", st.mean(em(x) for x in c.arm("iterDPO", "val")))
    add("§3", "DPO val mean", "0.409", st.mean(em(x) for x in c.arm("DPO", "val")))
    for split, rep in (("val", "0.362"), ("test", "0.373"), ("fresh", "0.383")):
        add("§3", f"fit {split} EM", rep, em(c.arm("prompted_1.7b_fit", split)[0]))
    for d, rep in (("rft_lr3e-5_ep2_s0", "0.332"), ("rft_lr1e-4_ep2_s0", "0.355"), ("rft_lr3e-4_ep2_s0", "0.341"),
                   ("rft_lr1e-4_ep4_s0", "0.340")):
        add("§3", f"RFT grid {d} val EM", rep, em(by_ep(c.C / d / "eval_rft_val.jsonl")))
    add("§3", "iterDPO s0 val Phi", "0.297", em(by_ep(c.C / "iterdpo_lr5e-5_ep3_b0.1_s0" / "eval_iterdpo_val_phi.jsonl")))
    add("§3", "DPO s0 val Phi", "0.305", em(by_ep(c.C / "dpo_lr5e-5_ep3_s0" / "eval_dpo_val_phi.jsonl")))


SEC4 = {"oracle": ("0.980", "0.781", "0.153"), "extract_rules_32b_ctx": ("0.768", "0.622", "0.140"),
        "GRPO": ("0.434", "0.345", "0.153"), "DPO": ("0.421", "0.309", "0.181"), "iterDPO": ("0.416", "0.302", "0.184"),
        "prompted_1.7b_fit": ("0.383", "0.297", "0.157"), "RFT": ("0.372", "0.289", "0.143"),
        "prompted_1.7b": ("0.366", "0.268", "0.193"), "no_memory": ("0.127", "0.174", "0.037")}


def parsed_ids(files):
    return sorted(i for i in set.intersection(*[set(x) for x in files]) if all(x[i]["list_parsed"] for x in files))


def sec4(c: Core):
    for name, (q, p, pf) in SEC4.items():
        A = c.arm(name, "fresh", "phi")
        add("§4", f"{name} Phi EM", p, st.mean(em(x) for x in A))
        add("§4", f"{name} Phi parse fail", pf, st.mean(1 - st.mean(r["list_parsed"] for r in x.values()) for x in A))
    for name, reps in (("GRPO", ("0.350", "0.352", "0.333")), ("DPO", ("0.315", "0.302", "0.309")),
                       ("iterDPO", ("0.295", "0.299", "0.311"))):
        for s, (x, rep) in enumerate(zip(c.arm(name, "fresh", "phi"), reps)):
            add("§4", f"{name} s{s} Phi EM", rep, em(x))
    P = {n: c.arm(n, "fresh", "phi") for n in ("GRPO", "DPO", "iterDPO", "prompted_1.7b_fit")}
    for label, a, b, d, lo, hi in (("Phi GRPO − fit", "GRPO", "prompted_1.7b_fit", "+0.048", "+0.021", "+0.077"),
                                   ("Phi DPO − fit", "DPO", "prompted_1.7b_fit", "+0.012", "−0.013", "+0.038"),
                                   ("Phi iterDPO − fit", "iterDPO", "prompted_1.7b_fit", "+0.005", "−0.021", "+0.030"),
                                   ("Phi GRPO − DPO", "GRPO", "DPO", "+0.036", "+0.012", "+0.061"),
                                   ("Phi GRPO − iterDPO", "GRPO", "iterDPO", "+0.043", "+0.017", "+0.069")):
        add_delta("§4", label, d, lo, hi, two_level(P[a], P[b]))
    for label, a, b, d, lo, hi, n in (("Phi parsed GRPO − fit", "GRPO", "prompted_1.7b_fit", "+0.047", "+0.019", "+0.076", "174"),
                                      ("Phi parsed GRPO − iterDPO", "GRPO", "iterDPO", "+0.042", "+0.013", "+0.070", "135"),
                                      ("Phi parsed GRPO − DPO", "GRPO", "DPO", "+0.027", "−0.002", "+0.056", "141")):
        ids = parsed_ids(P[a] + P[b])
        res = two_level(P[a], P[b], ids=ids)
        add_delta("§4", label, d, lo, hi, res)
        add("§4", label + " n", n, len(ids))
    ids = parsed_ids(P["GRPO"] + P["DPO"])
    g = [st.mean(x[i]["qa_exact_match"] for i in ids) for x in P["GRPO"]]
    dd = [st.mean(x[i]["qa_exact_match"] for i in ids) for x in P["DPO"]]
    add("§4", "Phi parsed GRPO seed min", "0.409", min(g))
    add("§4", "Phi parsed GRPO seed max", "0.426", max(g))
    add("§4", "Phi parsed DPO seed min", "0.383", min(dd))
    add("§4", "Phi parsed DPO seed max", "0.402", max(dd))


def v3r(c: Core):
    V = c.C / "v3r_eval"
    files = sorted(p.name for p in V.glob("*.jsonl"))
    return files


SECTIONS = {"1": sec1, "2.1": sec2_1, "2.2": sec2_2, "3": sec3, "4": sec4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--fc-data", type=Path, default=Path.home() / "stalestream-data" / "scratch_fc",
                    help="FactConsolidation QA files rebuilt locally by fc_adapter build (gold checked per row)")
    ap.add_argument("--lme-data", type=Path, default=Path.home() / "stalestream-data" / "scratch_lme",
                    help="LongMemEval-KU episodes and aliases from lme_adapter")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=Path, default=ROOT / "verification")
    a = ap.parse_args()
    c = Core(a.runs, a.data)
    c.fc_data, c.lme_data = a.fc_data, a.lme_data
    for k, f in SECTIONS.items():
        if a.only and k not in a.only.split(","):
            continue
        f(c)
    a.out.mkdir(exist_ok=True)
    tag = a.only.replace(",", "_") or "all"
    (a.out / f"v1_checks_{tag}.json").write_text(json.dumps(CHECKS, indent=1))
    bad = [x for x in CHECKS if not x["ok"]]
    print(json.dumps({"checks": len(CHECKS), "mismatches": len(bad)}))
    for x in bad:
        print("MISMATCH", x["section"], x["label"], "reported", x["reported"], "recomputed", x["recomputed"])



PY = sys.executable


def run_helper(script, *args, env=None):
    import os
    import subprocess
    e = dict(os.environ, HF_HUB_OFFLINE="1", **(env or {}))
    return subprocess.run([PY, str(ROOT / "verification" / script), *map(str, args)], capture_output=True, text=True,
                          env=e, check=True).stdout


def parse_stale_cause(out):
    res = {}
    name = None
    for line in out.splitlines():
        m = re.match(r"^(\S+): class \(i\) n=(\d+) of (\d+)", line)
        if m:
            name = m.group(1)
            res[name] = {"stale_only": int(m.group(2)) / int(m.group(3))}
        elif "reader answers" in line and name:
            import ast
            d = ast.literal_eval(line.split("CI):", 1)[1].strip())
            res[name]["answers"] = {k: v[0] for k, v in d.items()}
            res[name]["answers_ci"] = {k: v[1] for k, v in d.items()}
    return res


def parse_overwrite(out):
    import ast
    res = {}
    for line in out.splitlines():
        m = re.match(r"^(\S+) (update|late_stale) n=(\d+) (.*)$", line)
        if m:
            d = ast.literal_eval(m.group(4))
            res.setdefault(m.group(1), {})[m.group(2)] = {k: v for k, v in d.items()}
            res[m.group(1)][m.group(2) + "_n"] = int(m.group(3))
    return res


VAL_ARMS = {
    "grpo_s0": ("grpo_lr3e-5_s0/eval_grpo_val.jsonl", ("0.379", "0.295", "0.359", "0.224", "0.449", "0.457")),
    "grpo_s2": ("grpo_lr3e-5_s2/eval_grpo_val.jsonl", ("0.375", "0.331", "0.381", "0.164", "0.455", "0.329")),
    "grpo_s1": ("grpo_lr3e-5_s1/eval_grpo_val.jsonl", ("0.340", "0.293", "0.327", "0.296", "0.802", "0.119")),
    "fit": ("fit_val/eval_val.jsonl@prompted_1.7b_fit", ("0.304", "0.249", "0.291", "0.333", "0.510", "0.364")),
    "untrained": ("baselines_val/eval_val.jsonl@prompted_1.7b", ("0.268", "0.209", "0.253", "0.432", "0.558", "0.333")),
    "grpo_1e-5": ("grpo_lr1e-5_s0/eval_grpo_val.jsonl", ("0.372", "0.283", "0.335", "0.257", "0.528", "0.379")),
    "grpo_3e-6": ("grpo_lr3e-6_s0/eval_grpo_val.jsonl", ("0.351", "0.277", "0.323", "0.282", "0.494", "0.403")),
    "dpo_s0": ("dpo_lr5e-5_ep3_s0/eval_dpo_val.jsonl", ("0.375", "0.309", "0.356", "0.203", "0.494", "0.337")),
    "iterdpo_s0": ("iterdpo_lr5e-5_ep3_b0.1_s0/eval_iterdpo_val.jsonl", ("0.339", "0.280", "0.309", "0.261", "0.544", "0.280")),
    "dpo_s1": ("dpo_lr5e-5_ep3_s1/eval_dpo_val.jsonl", ("0.361", "0.312", "0.341", "0.214", "0.421", "0.399")),
    "dpo_s2": ("dpo_lr5e-5_ep3_s2/eval_dpo_val.jsonl", ("0.329", "0.290", "0.305", "0.238", "0.515", "0.341")),
    "iterdpo_s1": ("iterdpo_lr5e-5_ep3_b0.1_s1/eval_iterdpo_val.jsonl", ("0.347", "0.293", "0.331", "0.233", "0.468", "0.328")),
    "iterdpo_s2": ("iterdpo_lr5e-5_ep3_b0.1_s2/eval_iterdpo_val.jsonl", ("0.422", "0.306", "0.397", "0.165", "0.261", "0.536")),
    "dpo_5e-5_ep1": ("dpo_lr5e-5_ep1_s0/eval_dpo_val.jsonl", ("0.326", "0.295", "0.319", "0.251", "0.571", "0.275")),
    "dpo_2e-5_ep1": ("dpo_lr2e-5_ep1_s0/eval_dpo_val.jsonl", ("0.333", "0.281", "0.317", "0.276", "0.515", "0.342")),
    "rft_s0": ("rft_lr1e-4_ep2_s0/eval_rft_val.jsonl", ("0.284", "0.239", "0.267", "0.393", "0.573", "0.294")),
    "rft_s1": ("rft_lr1e-4_ep2_s1/eval_rft_val.jsonl", ("0.268", "0.234", "0.263", "0.391", "0.512", "0.346")),
    "rft_s2": ("rft_lr1e-4_ep2_s2/eval_rft_val.jsonl", ("0.286", "0.232", "0.279", "0.392", "0.532", "0.339")),
    "dpo_5e-6_ep1": ("dpo_lr5e-6_ep1_s0/eval_dpo_val.jsonl", ("0.283", "0.256", "0.271", "0.361", "0.530", "0.324")),
}
VAL_CI = {"grpo_s0": {"sup": ("0.337", "0.384"), "rep": ("0.407", "0.508"), "kept": ("0.398", "0.499")},
          "grpo_s2": {"sup": ("0.355", "0.407"), "rep": ("0.279", "0.376")},
          "grpo_s1": {"sup": ("0.306", "0.351"), "rep": ("0.088", "0.154"), "kept": ("0.760", "0.838")},
          "fit": {"sup": ("0.267", "0.313"), "rep": ("0.309", "0.422"), "kept": ("0.456", "0.568")},
          "grpo_1e-5": {"rep": ("0.325", "0.435")}, "grpo_3e-6": {"rep": ("0.351", "0.453")},
          "dpo_s0": {"sup": ("0.333", "0.381"), "rep": ("0.287", "0.388")},
          "iterdpo_s0": {"sup": ("0.288", "0.331"), "rep": ("0.232", "0.325")},
          "dpo_s1": {"sup": ("0.315", "0.368"), "rep": ("0.345", "0.452")},
          "dpo_s2": {"sup": ("0.283", "0.329"), "rep": ("0.286", "0.393")},
          "iterdpo_s1": {"sup": ("0.307", "0.354"), "rep": ("0.274", "0.386")},
          "iterdpo_s2": {"sup": ("0.370", "0.425"), "rep": ("0.488", "0.589")},
          "dpo_5e-5_ep1": {"sup": ("0.296", "0.344"), "rep": ("0.229", "0.327")},
          "dpo_2e-5_ep1": {"rep": ("0.295", "0.397")},
          "rft_s1": {"rep": ("0.291", "0.403")}, "rft_s2": {"rep": ("0.284", "0.400")}}


def sec2_8(c: Core):
    specs = [f"{k}={c.C / v[0]}" for k, v in VAL_ARMS.items()]
    sc = parse_stale_cause(run_helper("h_stale_cause.py", ROOT, c.C, c.data / "v4", *specs))
    ow = parse_overwrite(run_helper("h_overwrite.py", ROOT, c.C, c.data / "v4", *specs))
    for k, (_, rep) in VAL_ARMS.items():
        a = sc[k]["answers"]
        add("§2.8", f"{k} stale-only", rep[0], sc[k]["stale_only"])
        add("§2.8", f"{k} answer current", rep[1], a.get("current", 0))
        add("§2.8", f"{k} answer superseded", rep[2], a.get("stale_superseded", 0))
        add("§2.8", f"{k} answer unknown", rep[3], a.get("unknown", 0))
        ls = ow[k]["late_stale"]
        add("§2.8", f"{k} late-stale kept current", rep[4], ls.get("kept_current", (0,))[0])
        add("§2.8", f"{k} late-stale replaced", rep[5], ls.get("replaced_by_stale", (0,))[0])
        for key, (lo, hi) in VAL_CI.get(k, {}).items():
            if key == "sup":
                ci = sc[k]["answers_ci"]["stale_superseded"]
            else:
                ci = ls["replaced_by_stale" if key == "rep" else "kept_current"][1]
            add("§2.8", f"{k} {key} CI lo", lo, ci[0], "ci")
            add("§2.8", f"{k} {key} CI hi", hi, ci[1], "ci")
    for k, rep in (("grpo_s0", "0.51"), ("grpo_s1", "0.80")):
        add("§2.8", f"{k} update: new dropped, old kept", rep, ow[k]["update"]["c_new_dropped_old_kept"][0])
    means = {"GRPO": (["grpo_s0", "grpo_s1", "grpo_s2"], "0.302", "0.356"),
             "iterDPO": (["iterdpo_s0", "iterdpo_s1", "iterdpo_s2"], "0.381", "0.346"),
             "DPO": (["dpo_s0", "dpo_s1", "dpo_s2"], "0.359", "0.334"),
             "RFT": (["rft_s0", "rft_s1", "rft_s2"], "0.326", "0.270")}
    for name, (ks, rep_ls, rep_sup) in means.items():
        add("§2.8", f"{name} 3-seed mean late-stale replaced", rep_ls,
            st.mean(ow[k]["late_stale"]["replaced_by_stale"][0] for k in ks))
        add("§2.8", f"{name} 3-seed mean superseded answers", rep_sup,
            st.mean(sc[k]["answers"]["stale_superseded"] for k in ks))
    out = run_helper("h_stale_cause.py", ROOT, c.C, c.data / "v4", f"grpo_s0={c.C / VAL_ARMS['grpo_s0'][0]}")
    m = re.search(r"'superseded': \(([0-9.]+)", out)
    add("§2.8", "share of GRPO s0 stale-only slots holding a superseded reliable value", "80%", float(m.group(1)), tol=1.0)
    return sc, ow


def sec2_9(c: Core):
    E = c.E / "grpo_stalepen1_lr3e-5_s0"
    for split, data, env in (("val", c.data / "v4", {}), ("fresh", c.data / "v4_fresh", {"SPLIT": "test"})):
        sc = parse_stale_cause(run_helper("h_stale_cause.py", ROOT, c.C, data, f"pen={E / f'eval_grpo_{split}.jsonl'}", env=env))
        r = by_ep(E / f"eval_grpo_{split}.jsonl")
        rep = {"val": ("0.249", "0.227", "0.269", "0.234", "0.436", "0.354", "0.640"),
               "fresh": ("0.245", "0.223", "0.266", "0.252", "0.411", "0.378", "0.657")}[split]
        a = sc["pen"]
        add("§2.9", f"stale penalty {split} superseded", rep[0], a["answers"]["stale_superseded"])
        add("§2.9", f"stale penalty {split} superseded CI lo", rep[1], a["answers_ci"]["stale_superseded"][0], "ci")
        add("§2.9", f"stale penalty {split} superseded CI hi", rep[2], a["answers_ci"]["stale_superseded"][1], "ci")
        add("§2.9", f"stale penalty {split} conflict EM", rep[3], cat_em(r, "conflict"))
        add("§2.9", f"stale penalty {split} unknown", rep[4], a["answers"]["unknown"])
        add("§2.9", f"stale penalty {split} overall EM", rep[5], em(r))
        add("§2.9", f"stale penalty {split} stable EM", rep[6], cat_em(r, "stable"))
    ow = parse_overwrite(run_helper("h_overwrite.py", ROOT, c.C, c.data / "v4", f"pen={E / 'eval_grpo_val.jsonl'}"))
    v = ow["pen"]["late_stale"]["replaced_by_stale"]
    add("§2.9", "stale penalty val late-stale replaced", "0.167", v[0])
    add("§2.9", "stale penalty val late-stale replaced CI lo", "0.122", v[1][0], "ci")
    add("§2.9", "stale penalty val late-stale replaced CI hi", "0.214", v[1][1], "ci")
    G = c.arm("GRPO", "val")
    add("§2.9", "GRPO val conflict EM min", "0.293", min(cat_em(x, "conflict") for x in G))
    add("§2.9", "GRPO val conflict EM max", "0.331", max(cat_em(x, "conflict") for x in G))
    Gf = c.arm("GRPO", "fresh")
    add("§2.9", "GRPO fresh conflict EM min", "0.289", min(cat_em(x, "conflict") for x in Gf))
    add("§2.9", "GRPO fresh conflict EM max", "0.321", max(cat_em(x, "conflict") for x in Gf))
    add("§2.9", "GRPO val EM min", "0.428", min(em(x) for x in G))
    add("§2.9", "GRPO val EM max", "0.442", max(em(x) for x in G))
    add("§2.9", "GRPO val stable min", "0.893", min(cat_em(x, "stable") for x in G))
    add("§2.9", "GRPO val stable max", "0.910", max(cat_em(x, "stable") for x in G))
    F = c.arm("prompted_1.7b_fit", "val")[0]
    add("§2.9", "fit val conflict EM", "0.249", cat_em(F, "conflict"))
    add("§2.9", "fit val stable EM", "0.627", cat_em(F, "stable"))
    Ff = c.arm("prompted_1.7b_fit", "fresh")[0]
    add("§2.9", "fit fresh conflict EM", "0.263", cat_em(Ff, "conflict"))
    add("§2.9", "fit fresh stable EM", "0.683", cat_em(Ff, "stable"))
    scf = parse_stale_cause(run_helper("h_stale_cause.py", ROOT, c.C, c.data / "v4_fresh",
                                       *[f"g{s}={c.C / f'grpo_lr3e-5_s{s}' / 'eval_grpo_fresh.jsonl'}" for s in range(3)],
                                       env={"SPLIT": "test"}))
    sups = [scf[f"g{s}"]["answers"]["stale_superseded"] for s in range(3)]
    unk = [scf[f"g{s}"]["answers"]["unknown"] for s in range(3)]
    add("§2.9", "GRPO fresh superseded min", "0.319", min(sups))
    add("§2.9", "GRPO fresh superseded max", "0.385", max(sups))
    add("§2.9", "GRPO fresh unknown min", "0.163", min(unk))
    add("§2.9", "GRPO fresh unknown max", "0.266", max(unk))


DIAG = {"oracle": ("1.000", "0.000", "0.000", "1.000", "0.000", "0.000", "0.000", "0.000", "126.8", "0.000", None, None),
        "extract_rules_32b_ctx": ("0.839", "0.083", "0.060", "0.845", "0.000", "0.000", "0.000", "0.001", "143.2", "0.000", None, None),
        "GRPO": ("0.500", "0.251", "0.160", "0.575", "0.018", "0.018", "0.418", "0.041", "153.2", "0.812", "238", "0.356"),
        "DPO": ("0.462", "0.263", "0.140", "0.559", "0.003", "0.002", "0.402", "0.069", "142.0", "0.529", "176", "0.193"),
        "iterDPO": ("0.475", "0.265", "0.144", "0.554", "0.005", "0.004", "0.442", "0.051", "145.0", "0.602", "184", "0.212"),
        "prompted_1.7b_fit": ("0.386", "0.231", "0.252", "0.563", "0.003", "0.000", "0.240", "0.068", "146.7", "0.635", "195", "0.249"),
        "RFT": ("0.360", "0.205", "0.289", "0.575", "0.003", "0.000", "0.240", "0.076", "154.2", "0.598", "187", "0.174"),
        "prompted_1.7b": ("0.353", "0.194", "0.305", "0.586", "0.002", "0.000", "0.253", "0.074", "156.2", "0.863", "240", "0.350")}
DKEYS = ["A.coverage[asked]", "A.stale[asked]", "A.omission[asked]", "A.precision", "A.hallucinated_values",
         "A.abstain_i_hallucination", "A.abstain_ii_leakage", "A.chatter_retention", "C.stored_tokens",
         "C.truncation_rate", "C.raw_tokens", "C.tokens_discarded"]
KNOWS = {"GRPO": ("0.325", "0.278", "0.922", "0.909", "0.392", "0.324"),
         "DPO": ("0.317", "0.296", "0.779", "0.818", "0.454", "0.332"),
         "iterDPO": ("0.328", "0.293", "0.789", "0.771", "0.412", "0.300"),
         "prompted_1.7b_fit": ("0.283", "0.238", "0.639", "0.742", "0.412", "0.259"),
         "RFT": ("0.276", "0.212", "0.655", "0.635", "0.408", "0.252"),
         "prompted_1.7b": ("0.269", "0.193", "0.680", "0.672", "0.362", "0.250")}


def report_run(c: Core, split, arms, extra=()):
    import subprocess
    import tempfile
    d = c.data / ("v4_fresh" if split == "fresh" else "v4")
    ep = d / ("test.jsonl" if split == "fresh" else f"{split}.jsonl")
    args = [PY, "-m", "stalestream.report", "--episodes", str(ep), "--aliases", str(d / "value_aliases.json"),
            "--mquake", str(c.data / "MQuAKE-CF-3k-v2.json"), *extra]
    for name, spec in arms.items():
        args += ["--arm", f"{name}={spec}"]
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as t:
        out = subprocess.run(args + ["--out", t.name], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    return {r["arm"]: r for r in (json.loads(l) for l in out.splitlines() if l.startswith("{")) if "arm" in r}


def fresh_specs(c: Core):
    C = c.C
    tri = lambda d, f: ",".join(str(C / d.format(s) / f) for s in range(3))
    return {"oracle": f"{C}/baselines_fresh/eval_fresh.jsonl@oracle",
            "extract_rules_32b_ctx": f"{C}/baselines_fresh/eval_fresh.jsonl@extract_rules_32b_ctx",
            "GRPO": tri("grpo_lr3e-5_s{}", "eval_grpo_fresh.jsonl"), "DPO": tri("dpo_lr5e-5_ep3_s{}", "eval_dpo_fresh.jsonl"),
            "iterDPO": tri("iterdpo_lr5e-5_ep3_b0.1_s{}", "eval_iterdpo_fresh.jsonl"),
            "prompted_1.7b_fit": f"{C}/fit_fresh/eval_fresh.jsonl@prompted_1.7b_fit",
            "RFT": tri("rft_lr1e-4_ep2_s{}", "eval_rft_fresh.jsonl"),
            "prompted_1.7b": f"{C}/baselines_fresh/eval_fresh.jsonl@prompted_1.7b"}


def sec2_3_4(c: Core):
    rep = report_run(c, "fresh", fresh_specs(c), ["--knows", str(c.C / "baselines_fresh" / "knows_4b.jsonl")])
    for name, vals in DIAG.items():
        d = rep[name]["diagnostics"]
        for k, v in zip(DKEYS, vals):
            if v is not None:
                add("§2.3", f"{name} {k}", v, d[k][0])
    for name, vals in KNOWS.items():
        kb = rep[name]["em_by_category_and_knowledge"]
        for (cat, which), v in zip([(c_, w) for c_ in ("conflict", "stable", "multihop") for w in ("knows", "not_known")], vals):
            add("§2.4", f"{name} {cat} {which}", v, kb[cat][which])
    add("§2.4", "known conflict questions", "836", rep["GRPO"]["em_by_category_and_knowledge"]["conflict"]["n_knows"])
    g, f = rep["GRPO"]["em_by_category_and_knowledge"], rep["prompted_1.7b_fit"]["em_by_category_and_knowledge"]
    add("§2.4", "GRPO − fit conflict known", "+0.042", g["conflict"]["knows"] - f["conflict"]["knows"])
    add("§2.4", "GRPO − fit conflict not known", "+0.040", g["conflict"]["not_known"] - f["conflict"]["not_known"])
    add("§2.4", "GRPO − fit stable known", "+0.283", g["stable"]["knows"] - f["stable"]["knows"])
    add("§2.4", "GRPO − fit stable not known", "+0.167", g["stable"]["not_known"] - f["stable"]["not_known"])
    add("§2.6", "GRPO fresh raw tokens", "238", rep["GRPO"]["diagnostics"]["C.raw_tokens"][0])
    add("§2.6", "untrained fresh raw tokens", "240", rep["prompted_1.7b"]["diagnostics"]["C.raw_tokens"][0])
    add("§2.6", "GRPO fresh discarded", "35.6%", rep["GRPO"]["diagnostics"]["C.tokens_discarded"][0])
    add("§2.6", "untrained fresh discarded", "35.0%", rep["prompted_1.7b"]["diagnostics"]["C.tokens_discarded"][0])
    vrep = report_run(c, "val", {"grpo": f"{c.C}/grpo_lr3e-5_s0/eval_grpo_val.jsonl",
                                 "fit": f"{c.C}/fit_val/eval_val.jsonl@prompted_1.7b_fit",
                                 "untrained": f"{c.C}/baselines_val/eval_val.jsonl@prompted_1.7b",
                                 "grpo_1e-5": f"{c.C}/grpo_lr1e-5_s0/eval_grpo_val.jsonl",
                                 "grpo_3e-6": f"{c.C}/grpo_lr3e-6_s0/eval_grpo_val.jsonl"})
    for k, (v, lo, hi) in {"grpo": ("0.014", "0.010", "0.019"), "fit": ("0.004", "0.002", "0.007"),
                           "untrained": ("0.003", "0.001", "0.005")}.items():
        h = vrep[k]["diagnostics"]["A.hallucinated_values"]
        add("§2.7", f"{k} val hallucinated values", v, h[0])
        add("§2.7", f"{k} val hallucinated CI lo", lo, h[1], "ci")
        add("§2.7", f"{k} val hallucinated CI hi", hi, h[2], "ci")
    dv = vrep
    add("§2.6", "untrained val raw tokens", "248", dv["untrained"]["diagnostics"]["C.raw_tokens"][0])
    add("§2.6", "untrained val truncation", "88%", dv["untrained"]["diagnostics"]["C.truncation_rate"][0])
    add("§2.6", "untrained val discarded", "37%", dv["untrained"]["diagnostics"]["C.tokens_discarded"][0])
    add("§2.6", "GRPO 3e-5 val raw tokens", "255", dv["grpo"]["diagnostics"]["C.raw_tokens"][0])
    add("§2.6", "GRPO 3e-5 val truncation", "85%", dv["grpo"]["diagnostics"]["C.truncation_rate"][0])
    add("§2.6", "GRPO 3e-5 val discarded", "39%", dv["grpo"]["diagnostics"]["C.tokens_discarded"][0])
    add("§2.6", "GRPO 3e-6 val raw tokens", "149", dv["grpo_3e-6"]["diagnostics"]["C.raw_tokens"][0])
    add("§2.6", "GRPO 1e-5 val raw tokens", "181", dv["grpo_1e-5"]["diagnostics"]["C.raw_tokens"][0])
    add("§2.6", "GRPO 3e-5 val final stored tokens", "158.6",
        st.mean(r["trace"][-1]["stored_tokens"] for r in by_ep(c.C / "grpo_lr3e-5_s0" / "eval_grpo_val.jsonl").values()))
    add("§2.6", "fit val final stored tokens", "153.5",
        st.mean(r["trace"][-1]["stored_tokens"] for r in by_ep(c.C / "fit_val" / "eval_val.jsonl", "prompted_1.7b_fit").values()))
    add("§2.1", "fit val truncation (65.6%)", "65.6%", dv["fit"]["diagnostics"]["C.truncation_rate"][0])
    g = by_ep(c.C / "grpo_lr3e-5_s0" / "eval_grpo_val.jsonl")
    u = by_ep(c.C / "baselines_val" / "eval_val.jsonl", "prompted_1.7b")
    add_delta("§2.6", "GRPO s0 − untrained val (paired episode)", "+0.102", "0.077", "0.126", two_level([g], [u]))


def sec2_5(c: Core):
    def untrunc(x):
        return {i for i, r in x.items() if all(t["raw_tokens"] <= 160 for t in r["trace"])}
    G, F, Dp = c.arm("GRPO", "fresh"), c.arm("prompted_1.7b_fit", "fresh")[0], c.arm("DPO", "fresh")
    per = [len(untrunc(x)) for x in G]
    for s, rep in enumerate(("1", "0", "24")):
        add("§2.5", f"GRPO s{s} fresh never-truncated episodes", rep, per[s])
    add("§2.5", "fit ∩ GRPO s0–s2 never truncated", "0", len(untrunc(F).intersection(*[untrunc(x) for x in G])))
    add("§2.5", "fit ∩ DPO s0–s2 never truncated", "2", len(untrunc(F).intersection(*[untrunc(x) for x in Dp])))
    gv = by_ep(c.C / "grpo_lr3e-5_s0" / "eval_grpo_val.jsonl")
    add("§2.5", "GRPO 3e-5 s0 val never truncated", "0", len(untrunc(gv)))
    fv = by_ep(c.C / "fit_val" / "eval_val.jsonl", "prompted_1.7b_fit")
    for lr, n, d, lo, hi in (("1e-5", "9", "+0.04", "−0.03", "0.11"), ("3e-6", "19", "+0.02", "−0.06", "0.12")):
        g = by_ep(c.C / f"grpo_lr{lr}_s0" / "eval_grpo_val.jsonl")
        ids = sorted(untrunc(g) & untrunc(fv))
        add("§2.5", f"GRPO {lr} ∩ fit val never truncated n", n, len(ids))
        if ids:
            add_delta("§2.5", f"GRPO {lr} − fit on never-truncated", d, lo, hi, two_level([g], [fv], ids=ids))


SECTIONS.update({"2.3": sec2_3_4, "2.5": sec2_5, "2.8": sec2_8, "2.9": sec2_9})



V3R = {"grpo": ("0.277", ("0.241", "0.286", "0.305"), ("+0.081", "+0.043", "+0.116"), ("+0.056", "+0.017", "+0.093"),
                "0.241", ("+0.048", "+0.016", "+0.082")),
       "dpo": ("0.257", ("0.237", "0.265", "0.270"), ("+0.061", "+0.034", "+0.087"), ("+0.036", "+0.009", "+0.063"),
               "0.215", ("+0.022", "−0.007", "+0.050")),
       "iterdpo": ("0.254", ("0.264", "0.261", "0.235"), ("+0.057", "+0.031", "+0.083"), ("+0.032", "+0.005", "+0.058"),
                   "0.216", ("+0.023", "−0.004", "+0.049")),
       "rft": ("0.207", ("0.208", "0.211", "0.201"), ("+0.010", "−0.008", "+0.029"), ("−0.014", "−0.035", "+0.006"),
               "0.184", ("−0.009", "−0.029", "+0.011"))}


def sec3_v3r(c: Core):
    q, p = c.C / "v3r_eval" / "eval_qwen.jsonl", c.C / "v3r_eval" / "eval_phi.jsonl"
    U, F = [by_ep(q, "prompted_1.7b")], [by_ep(q, "prompted_1.7b_fit")]
    Fp = [by_ep(p, "prompted_1.7b_fit")]
    for k, (m, seeds, du, df, mp, dfp) in V3R.items():
        A = [by_ep(q, f"{k}_s{s}") for s in range(3)]
        Ap = [by_ep(p, f"{k}_s{s}") for s in range(3)]
        add("§3 v3r", f"{k} Qwen mean", m, st.mean(em(x) for x in A))
        for s, r in enumerate(seeds):
            add("§3 v3r", f"{k} s{s} Qwen", r, em(A[s]))
        add_delta("§3 v3r", f"{k} − untrained", *du, two_level(A, U))
        add_delta("§3 v3r", f"{k} − fit", *df, two_level(A, F))
        add("§3 v3r", f"{k} Phi mean", mp, st.mean(em(x) for x in Ap))
        add_delta("§3 v3r", f"{k} − fit (Phi)", *dfp, two_level(Ap, Fp))
    for arm, rq, rp in (("prompted_1.7b_fit", "0.221", "0.193"), ("prompted_1.7b", "0.197", "0.169"),
                        ("no_memory", "0.002", "0.002")):
        add("§3 v3r", f"{arm} Qwen", rq, em(by_ep(q, arm)))
        add("§3 v3r", f"{arm} Phi", rp, em(by_ep(p, arm)))
    e = c.C / "baselines_v3r_fresh" / "eval_early_v3r_fresh.jsonl"
    for arm, r in (("oracle", "0.999"), ("extract_rules_32b_ctx", "0.822"), ("newest_wins_32b_ctx", "0.484")):
        add("§3 v3r", f"{arm} (early 32B)", r, em(by_ep(e, arm)))
    v3 = [json.loads(l) for l in open(c.data / "v3r_fresh" / "test.jsonl")]
    add("§3 v3r", "episodes", "300", len(v3))
    add("§3 v3r", "conflict questions per episode", "6",
        st.mean(sum(1 for x in e_["hidden"]["categories"] if x == "conflict") for e_ in v3) if "categories" in v3[0]["hidden"]
        else st.mean(len(r["hits"]) for r in by_ep(q, "prompted_1.7b").values()))


def sec3_training_logs(c: Core):
    it = c.C / "iterdpo_lr5e-5_ep3_b0.1_s0"
    rounds = [json.load(open(it / f"round{r}" / "lr_budget.json"))["sum_lr"] for r in range(3)]
    off = json.load(open(c.C / "dpo_lr5e-5_ep3_s0" / "lr_budget.json"))["sum_lr"]
    for r, rep in enumerate(("1.43", "1.13", "0.90")):
        add("§3", f"iterDPO s0 round {r} lr sum (e-3)", rep, rounds[r] * 1e3)
    add("§3", "iterDPO s0 lr sum (e-3)", "3.45", sum(rounds) * 1e3)
    add("§3", "offline DPO s0 lr sum (e-3)", "4.05", off * 1e3)
    add("§3", "lr budget ratio", "0.85", sum(rounds) / off)
    rep_acc = {0: ("0.28", "0.59", "0.56"), 1: ("0.46", "0.35", "0.31"), 2: ("0.71", "0.61", "0.30")}
    rep_n = {0: ("28", "56", "10"), 1: ("14", "33", "28")}
    for s in range(3):
        for r in range(3):
            h = json.load(open(c.C / f"iterdpo_lr5e-5_ep3_b0.1_s{s}" / f"round{r}" / "dpo_heldout.json"))
            add("§3", f"iterDPO s{s} round {r} held-out accuracy", rep_acc[s][r], h["heldout"]["eval_rewards/accuracies"])
            if s in rep_n:
                add("§3", f"iterDPO s{s} round {r} held-out pairs", rep_n[s][r], h["n_heldout_pairs"])
    pairs = [json.load(open(c.C / f"dpo_lr5e-5_ep3_s{s}" / "dpo_heldout.json")) for s in range(3)]
    tot = [p["n_train_pairs"] + p["n_heldout_pairs"] for p in pairs]
    add("§3", "offline DPO bank pairs per seed, reported 'about 300'", "300", st.mean(tot), tol=50)


def sec6(c: Core):
    R = c.C / "rerun_fresh"
    reps = {"grpo": ("grpo_lr3e-5_s0", "eval_grpo_fresh", "52%", ("−0.002", "−0.011", "+0.008"), ("−0.004", "−0.020", "+0.013")),
            "dpo": ("dpo_lr5e-5_ep3_s0", "eval_dpo_fresh", "52%", ("−0.006", "−0.017", "+0.005"), ("−0.008", "−0.023", "+0.007")),
            "iterdpo": ("iterdpo_lr5e-5_ep3_b0.1_s0", "eval_iterdpo_fresh", "53%", ("−0.010", "−0.022", "+0.002"),
                        ("−0.009", "−0.027", "+0.009"))}
    worst = 0
    for k, (d, f, ch, dq, dp) in reps.items():
        o, n = by_ep(c.C / d / f"{f}.jsonl"), by_ep(R / f"{f}.jsonl")
        add("§6", f"{k} rerun memories changed", ch, st.mean(o[i]["memory"] != n[i]["memory"] for i in o))
        add_delta("§6", f"{k} rerun ΔEM Qwen", *dq, two_level([n], [o]))
        op, np_ = by_ep(c.C / d / f"{f}_phi.jsonl"), by_ep(R / f"{f}_phi.jsonl")
        add_delta("§6", f"{k} rerun ΔEM Phi", *dp, two_level([np_], [op]))
        for cat in ("multihop", "stable", "conflict", "abstain"):
            worst = max(worst, abs(cat_em(n, cat) - cat_em(o, cat)))
    add("§6", "max per-category |Δ| rerun", "0.047", worst)
    na = 0
    for split, f, rep in (("val", c.data / "v4" / "val.jsonl", "5"), ("fresh", c.data / "v4_fresh" / "test.jsonl", "3"),
                          ("test", c.data / "v4" / "test.jsonl", "0")):
        n = sum(1 for l in open(f) for a in json.loads(l)["hidden"]["answers"] if a == "North America")
        add("§6", f"'North America' gold answers on {split}", rep, n)


SECTIONS.update({"3x": sec3_v3r, "3t": sec3_training_logs, "6": sec6})



FC0 = {"no_memory": ("0.01", "0.014", "0.00", "0.04", "0.055", "0.00", "0.000", "0.00"),
       "prompted_1.7b": ("0.03", "0.043", "0.00", "0.05", "0.068", "0.12", "0.129", "0.13"),
       "prompted_1.7b_fit_terse": ("0.03", "0.043", "0.00", "0.04", "0.055", "0.12", "0.114", "0.14"),
       "grpo": ("0.02", "0.000", "0.02", "0.04", "0.027", "0.16", "0.186", "0.17"),
       "dpo": ("0.03", "0.043", "0.00", "0.04", "0.041", "0.21", "0.214", "0.21"),
       "iterdpo": ("0.05", "0.043", "0.01", "0.03", "0.041", "0.25", "0.271", "0.24"),
       "fc_full_context": ("0.28", "0.300", "0.03", None, None, "0.27", "0.300", "0.36")}
FC3 = {"no_memory": (["no_memory"], "0.010", "0.000"), "prompted_1.7b": (["prompted_1.7b"], "0.040", "0.000"),
       "prompted_1.7b_fit_terse": (["prompted_1.7b_fit_terse"], "0.040", "0.000"),
       "GRPO": ([f"grpo_s{s}" for s in range(3)], "0.030", "0.003"), "DPO": ([f"dpo_s{s}" for s in range(3)], "0.033", "0.007"),
       "iterDPO": ([f"iterdpo_s{s}" for s in range(3)], "0.047", "0.007"), "fc_full_context": (["fc_full_context"], "0.280", "0.040")}


def fc_hits(path, qa):
    out = {}
    for r in map(json.loads, open(path)):
        e = qa[r["episode_id"]]
        assert r["gold"] == e["hidden"]["answers"]
        d = out.setdefault(r["arm"], {})
        for j, (h, s) in enumerate(zip(r["hits"], e["hidden"]["fc_seen"])):
            d[(r["episode_id"], j)] = (float(h), s)
    return out


def sec4_1(c: Core):
    F = c.fc_data
    qa = {}
    for f in ("fc6k_sh_qa", "fc6k_mh_qa", "fc32k_sh_qa", "fc32k_mh_qa", "fc6k_sh_matched"):
        qa.update({e["episode_id"]: e for e in map(json.loads, open(F / f"{f}.jsonl"))})
    R0 = c.E / "fc"
    tabs = {t: fc_hits(R0 / f"eval_{t}.jsonl", qa) for t in ("6k_sh", "6k_mh", "32k_sh", "32k_mh", "6k_shm", "6k_shm_phi")}

    def m(d, unseen=False):
        v = [h for h, s in d.values() if not (unseen and s)]
        return sum(v) / len(v)
    for arm, rep in FC0.items():
        cols = [("6k_sh", False), ("6k_sh", True), ("6k_mh", False), ("32k_sh", False), ("32k_sh", True),
                ("6k_shm", False), ("6k_shm", True), ("6k_shm_phi", False)]
        for (t, u), r in zip(cols, rep):
            if r is None or arm not in tabs[t]:
                continue
            add("§4.1 seed 0", f"{arm} {t}{' unseen' if u else ''}", r, m(tabs[t][arm], u))
    R3 = c.E / "fc_3seed"
    t3 = {t: fc_hits(R3 / f"eval_{t}.jsonl", qa) for t in ("6k_sh", "6k_mh")}
    for g, (arms, sh, mh) in FC3.items():
        add("§4.1 3 seeds", f"{g} 6k sh", sh, st.mean(m(t3["6k_sh"][a]) for a in arms))
        add("§4.1 3 seeds", f"{g} 6k mh", mh, st.mean(m(t3["6k_mh"][a]) for a in arms))
    sys.argv = [sys.argv[0]]
    from stalestream.fc_two_level import boot
    q3 = fc_hits(R3 / "eval_6k_shm.jsonl", qa)
    p3 = fc_hits(R3 / "eval_6k_shm_phi.jsonl", qa)
    rep = {"GRPO": ("grpo", "0.193", ("0.18", "0.15", "0.25"), ("+0.073", "+0.007", "+0.153"), "0.219", "0.183",
                    ("+0.053", "−0.023", "+0.140")),
           "DPO": ("dpo", "0.217", ("0.20", "0.22", "0.23"), ("+0.097", "+0.033", "+0.167"), "0.233", "0.227",
                   ("+0.097", "+0.027", "+0.170")),
           "iterDPO": ("iterdpo", "0.240", ("0.23", "0.24", "0.25"), ("+0.120", "+0.060", "+0.187"), "0.262", "0.250",
                       ("+0.120", "+0.057", "+0.187"))}
    ids = sorted(q3["prompted_1.7b"])
    for g, (k, mean, seeds, dq, unseen, phi, dp) in rep.items():
        A = [{i: q3[f"{k}_s{s}"][i][0] for i in ids} for s in range(3)]
        U = [{i: q3["prompted_1.7b"][i][0] for i in ids}]
        add("§4.1 3 seeds", f"{g} matched Qwen", mean, st.mean(st.mean(x.values()) for x in A))
        for s, r in enumerate(seeds):
            add("§4.1 3 seeds", f"{g} s{s} matched Qwen", r, st.mean(A[s].values()))
        lo, hi = boot(A, U, ids)
        add("§4.1 3 seeds", f"{g} − untrained matched Qwen Δ", dq[0], st.mean(st.mean(x.values()) for x in A) - st.mean(U[0].values()))
        add("§4.1 3 seeds", f"{g} − untrained matched Qwen CI lo", dq[1], lo, "ci")
        add("§4.1 3 seeds", f"{g} − untrained matched Qwen CI hi", dq[2], hi, "ci")
        add("§4.1 3 seeds", f"{g} matched unseen Qwen", unseen,
            st.mean(m({i: q3[f"{k}_s{s}"][i] for i in ids}, True) for s in range(3)))
        Ap = [{i: p3[f"{k}_s{s}"][i][0] for i in ids} for s in range(3)]
        Up = [{i: p3["prompted_1.7b"][i][0] for i in ids}]
        add("§4.1 3 seeds", f"{g} matched Phi", phi, st.mean(st.mean(x.values()) for x in Ap))
        lo, hi = boot(Ap, Up, ids)
        add("§4.1 3 seeds", f"{g} − untrained matched Phi Δ", dp[0], st.mean(st.mean(x.values()) for x in Ap) - st.mean(Up[0].values()))
        add("§4.1 3 seeds", f"{g} − untrained matched Phi CI lo", dp[1], lo, "ci")
        add("§4.1 3 seeds", f"{g} − untrained matched Phi CI hi", dp[2], hi, "ci")
    for arm, (q, u, p) in {"no_memory": ("0.000", "0.000", "0.000"), "prompted_1.7b": ("0.120", "0.129", "0.130"),
                           "prompted_1.7b_fit_terse": ("0.120", "0.114", "0.140"),
                           "fc_full_context": ("0.270", "0.300", "0.360")}.items():
        add("§4.1 3 seeds", f"{arm} matched Qwen", q, m(q3[arm]))
        add("§4.1 3 seeds", f"{arm} matched unseen Qwen", u, m(q3[arm], True))
        add("§4.1 3 seeds", f"{arm} matched Phi", p, m(p3[arm]))
    for k, (o, n) in {"grpo": ("0.16", "0.18"), "dpo": ("0.21", "0.20"), "iterdpo": ("0.25", "0.23")}.items():
        add("§4.1 reproducibility", f"{k} s0 matched first run", o, m(tabs["6k_shm"][k]))
        add("§4.1 reproducibility", f"{k} s0 matched 3-seed run", n, m(q3[f"{k}_s0"]))


LME = {"no_memory": (["no_memory"], "0.077", "0.026", "0.141", "0.000", "1.00", "0.077", "0.077", "0.077", "0", None),
       "untrained": (["prompted_1.7b"], "0.103", "0.038", "0.167", "0.028", "1.00", "0.154", "0.090", "0.103", "152", "0.153"),
       "fit_terse": (["prompted_1.7b_fit_terse"], "0.115", "0.051", "0.192", "0.056", "0.83", "0.103", "0.051", "0.103", "142", "0.125"),
       "GRPO": ([f"grpo_s{s}" for s in range(3)], "0.132", None, None, "0.065", "0.94", "0.141", "0.051", "0.103", "153", "0.069"),
       "DPO": ([f"dpo_s{s}" for s in range(3)], "0.120", None, None, "0.056", "0.89", "0.120", "0.073", "0.115", "132", "0.065"),
       "iterDPO": ([f"iterdpo_s{s}" for s in range(3)], "0.124", None, None, "0.056", "0.94", "0.128", "0.056", "0.115", "139", "0.056"),
       "full_context": (["lme_full_context"], "0.692", "0.590", "0.795", "0.681", "0.83", "0.679", "0.462", "0.603", "7,075", None)}
LME_SEEDS = {"GRPO": ("0.141", "0.115", "0.141"), "DPO": ("0.154", "0.103", "0.103"), "iterDPO": ("0.115", "0.128", "0.128")}


def sec4_2(c: Core):
    from stalestream.lme_judge import contains
    L = c.E / "lme"
    SPd = c.lme_data
    eps = {e["episode_id"]: e for e in map(json.loads, open(SPd / "lme_ku_both.jsonl"))}
    al = json.load(open(SPd / "lme_aliases.json"))
    J = [json.loads(l) for l in open(L / "judged.jsonl")]
    ids = sorted(eps)
    ab = [i for i in ids if i.endswith("_abs")]
    na = [i for i in ids if i not in ab]
    mem = {}
    for f in L.glob("mem_*.jsonl"):
        for r in map(json.loads, open(f)):
            mem[(r["arm"], r["episode_id"])] = r["memory"]
    q = {(r["arm"], r["episode_id"]): r for r in map(json.loads, open(L / "eval_qwen.jsonl"))}
    for reader in ("qwen", "phi"):
        R = {(r["arm"], r["episode_id"]): r for r in J if r["source"].endswith(f"eval_{reader}.jsonl")}
        for g, (arms, acc, lo, hi, ans, abst, phi, emv, cont, tok, gim) in LME.items():
            def a(key, sel):
                return st.mean(st.mean(float(R[(x, i)][key]) for i in sel) for x in arms)
            if reader == "phi":
                add("§4.2", f"{g} judge acc Phi", phi, a("judge", ids))
                continue
            add("§4.2", f"{g} judge acc Qwen", acc, a("judge", ids))
            if lo:
                rng = random.Random(0)
                bs = sorted(a("judge", [rng.choice(ids) for _ in ids]) for _ in range(2000))
                add("§4.2", f"{g} judge CI lo", lo, bs[50], "ci", tol=0.015)
                add("§4.2", f"{g} judge CI hi", hi, bs[1949], "ci", tol=0.015)
            add("§4.2", f"{g} answerable", ans, a("judge", na))
            add("§4.2", f"{g} abstention", abst, a("judge", ab))
            add("§4.2", f"{g} EM", emv, a("em", ids))
            add("§4.2", f"{g} containment", cont, a("contain", ids))
            add("§4.2", f"{g} memory tokens", tok.replace(",", ""), st.mean(st.mean(q[(x, i)]["memory_tokens"] for i in ids) for x in arms))
            if gim:
                add("§4.2", f"{g} gold in final memory (answerable)", gim,
                    st.mean(st.mean(contains(mem[(x, i)], eps[i]["hidden"]["lme_answer"], al) for i in na) for x in arms))
            if g in LME_SEEDS:
                for s, r in enumerate(LME_SEEDS[g]):
                    add("§4.2", f"{g} s{s} judge acc Qwen", r, st.mean(float(R[(arms[s], i)]["judge"]) for i in ids))
    add("§4.2", "answerable / abstention counts", "72", len(na))
    add("§4.2", "abstention count", "6", len(ab))


def sec5(c: Core):
    logs = [[json.loads(l) for l in open(c.C / f"grpo_lr3e-5_s{s}" / "train_log.jsonl") if l.startswith("{")] for s in range(3)]
    logs = [[r for r in x if "step" in r] for x in logs]
    for s, (mean, mx) in enumerate((("0.057", "0.75"), ("0.017", "0.50"), ("0.013", "0.25"))):
        z = [r["frac_zero_adv_groups"] for r in logs[s]]
        add("§5", f"GRPO s{s} zero-adv mean", mean, st.mean(z))
        add("§5", f"GRPO s{s} zero-adv max", mx, max(z))

    def sm(v, w=15):
        return [st.mean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))]
    for s, (dip,) in enumerate((("149",), ("116",), ("126",))):
        raw = sm([r["mean_completion_tokens"] for r in logs[s]])
        add("§5", f"GRPO s{s} raw-length dip (15-step avg min)", dip, min(raw), tol=1.0)
    for s, (tok, tr) in enumerate((("232", "0.91"), ("240", "0.97"), ("186", "0.57"))):
        last = logs[s][-30:]
        add("§5", f"GRPO s{s} last-30 raw tokens", tok, st.mean(r["mean_completion_tokens"] for r in last), tol=1.0)
        add("§5", f"GRPO s{s} last-30 truncation", tr, st.mean(r["frac_truncated"] for r in last))
    rs = [st.mean(r["reward_std"] for r in x) for x in logs]
    add("§5", "GRPO reward spread about 0.15 (mean over seeds)", "0.15", st.mean(rs), tol=0.02)
    p = [json.loads(l) for l in open(c.E / "grpo_stalepen1_lr3e-5_s0" / "train_log.jsonl") if l.startswith("{")]
    p = [r for r in p if "step" in r]
    raw = sm([r["mean_completion_tokens"] for r in p])
    add("§5", "stale penalty s0 raw-length min (15-step avg)", "220", min(raw), tol=1.0)
    add("§5", "stale penalty s0 last-30 raw tokens", "248", st.mean(r["mean_completion_tokens"] for r in p[-30:]), tol=1.0)
    add("§5", "stale penalty s0 last-30 truncation", "0.99", st.mean(r["frac_truncated"] for r in p[-30:]))


SECTIONS.update({"4.1": sec4_1, "4.2": sec4_2, "5": sec5})



def sec2_6_7(c: Core):
    out = run_helper("h_survival.py", c.C, c.data / "v4" / "value_aliases.json")
    sv = {l.split(" ", 1)[0]: json.loads(l.split(" ", 1)[1]) for l in out.splitlines() if l.strip()}
    rep = {"grpo_3e-5": ("0.913", "0.903", "0.923", "1.000", "0.838", "0.997", "61", "0.23"),
           "fit_terse": ("0.868", "0.852", "0.883", "0.940", "0.806", "0.962", "79", "0.40"),
           "untrained": ("0.777", "0.756", "0.796", "0.895", "0.688", "0.895", "92", "0.37")}
    for k, r in rep.items():
        s = sv[k]
        add("§2.6", f"{k} survival", r[0], s["survival_all"][0])
        add("§2.6", f"{k} survival CI lo", r[1], s["survival_all"][1], "ci")
        add("§2.6", f"{k} survival CI hi", r[2], s["survival_all"][2], "ci")
        for cat, v in zip(("stable", "conflict", "multihop"), r[3:6]):
            add("§2.6", f"{k} survival {cat}", v, s["by_cat"][cat]["survival"])
        add("§2.6", f"{k} median gold token position", r[6], s["median_tok_pos_all"])
        add("§2.6", f"{k} median relative position stable", r[7], s["by_cat"]["stable"]["median_rel_pos"])
    out = run_helper("h_stale_split.py", ROOT, c.C, c.data / "v4")
    cur = None
    tab = {}
    for line in out.splitlines():
        m = re.match(r"^(\S+)\s+n_slots=(\d+)", line)
        if m:
            cur = m.group(1)
            tab[cur] = {}
            continue
        m = re.match(r"^\s+(\w+)\s+share ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]\s+EM ([0-9.nan]+)\s+by direction \(n, EM\) (.*)$", line)
        if m and cur:
            import ast
            tab[cur][m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)),
                                    ast.literal_eval(m.group(6)))
    rep = {"grpo_3e-5": {"i_stale_only": ("0.379", "0.355", "0.403", "0.007"), "ii_both_marked": ("0.008", None, None, "0.42"),
                         "iii_both_unmarked": ("0.069", None, None, "0.42"), "iv_current_only": ("0.254", "0.230", "0.275", "0.945"),
                         "v_neither": ("0.289", "0.268", "0.313", "0.067")},
           "fit_terse": {"i_stale_only": ("0.304", "0.281", "0.327", "0.009"), "ii_both_marked": ("0.013", None, None, "0.30"),
                         "iii_both_unmarked": ("0.079", None, None, "0.36"), "iv_current_only": ("0.221", None, None, "0.909"),
                         "v_neither": ("0.383", None, None, "0.035")},
           "untrained": {"i_stale_only": ("0.268", "0.245", "0.291", "0.005"), "ii_both_marked": ("0.010", None, None, "0.53"),
                         "iii_both_unmarked": ("0.047", None, None, "0.38"), "iv_current_only": ("0.181", None, None, "0.926"),
                         "v_neither": ("0.494", None, None, "0.035")}}
    for arm, cl in rep.items():
        for k, (sh, lo, hi, emv) in cl.items():
            t = tab[arm][k]
            add("§2.7", f"{arm} {k} share", sh, t[0])
            if lo:
                add("§2.7", f"{arm} {k} CI lo", lo, t[1], "ci")
                add("§2.7", f"{arm} {k} CI hi", hi, t[2], "ci")
            add("§2.7", f"{arm} {k} EM", emv, t[3])
        n_in = sum(v[4]["gold_later"][0] for v in tab[arm].values())
        n_out = sum(v[4]["gold_earlier"][0] for v in tab[arm].values())
        add("§2.7", f"{arm} in-order slots", "793", n_in)
        add("§2.7", f"{arm} out-of-order slots", "707", n_out)
        r_in, r_out = {"grpo_3e-5": ("0.33", "0.44"), "fit_terse": ("0.27", "0.34"), "untrained": ("0.24", "0.29")}[arm]
        add("§2.7", f"{arm} stale-only in order", r_in, tab[arm]["i_stale_only"][4]["gold_later"][0] / n_in)
        add("§2.7", f"{arm} stale-only out of order", r_out, tab[arm]["i_stale_only"][4]["gold_earlier"][0] / n_out)


def sec_extras(c: Core):
    fv = em(by_ep(c.C / "fit_val" / "eval_val.jsonl", "prompted_1.7b_fit"))
    for d, rep, delta in (("grpo_lr3e-6_s0/eval_grpo_val.jsonl", "0.389", "+0.027"), ("grpo_lr1e-5_s0/eval_grpo_val.jsonl", "0.417", "+0.055"),
                          ("grpo_lr3e-5_s0/eval_grpo_val.jsonl", "0.435", None), ("dpo_lr5e-5_ep1_s0/eval_dpo_val.jsonl", "0.408", "+0.046"),
                          ("iterdpo_lr5e-5_ep3_b0.1_s0/eval_iterdpo_val.jsonl", "0.397", "+0.035"),
                          ("rft_lr1e-4_ep2_s0/eval_rft_val.jsonl", "0.355", None), ("dpo_lr5e-6_ep1_s0/eval_dpo_val.jsonl", None, None)):
        e = em(by_ep(c.C / d))
        if rep:
            add("§2.8", f"{d.split('/')[0]} val EM", rep, e)
        if delta:
            add("§2.8", f"{d.split('/')[0]} − fit val", delta, e - fv)
    add("§2.8", "DPO s0 (5e-5 ep1 grid point) EM 0.370 in 'barely moved' sentence", "0.370",
        em(by_ep(c.C / "dpo_lr5e-6_ep1_s0" / "eval_dpo_val.jsonl")))
    na = 0
    for f in (c.data / "v4_fresh" / "test.jsonl",):
        na = sum(1 for l in open(f) for a in json.loads(l)["hidden"]["answers"] if a == "North America")
    add("§6", "max NA-quirk EM effect per arm (3 of 2,400 fresh answers)", "0.0013", na / 2400)
    L = c.E / "lme"
    q = [json.loads(l) for l in open(L / "eval_qwen.jsonl")]
    rates = {}
    for r in q:
        if r["arm"] in ("no_memory", "lme_full_context"):
            continue
        rates.setdefault(r["arm"], []).append(not r["list_parsed"])
    vals = [st.mean(v) for v in rates.values()]
    add("§4.2", "min non-list answer rate over writer-arm files", "0.19", min(vals))
    add("§4.2", "max non-list answer rate over writer-arm files", "0.37", max(vals))
    R0 = c.E / "fc"
    pf = []
    for r in map(json.loads, open(R0 / "eval_6k_shm_phi.jsonl")):
        if r["arm"] in ("no_memory", "fc_full_context"):
            continue
        pf.append((r["arm"], not r["list_parsed"]))
    by = collections.defaultdict(list)
    for a_, v in pf:
        by[a_].append(v)
    vals = [st.mean(v) for v in by.values()]
    add("§4.1 seed 0", "min Phi parse failure matched slice", "0.39", min(vals))
    add("§4.1 seed 0", "max Phi parse failure matched slice", "0.55", max(vals))
    h = {}
    for tag in ("6k_shm", "6k_shm_phi"):
        for r in map(json.loads, open(R0 / f"eval_{tag}.jsonl")):
            h.setdefault(tag, {}).setdefault(r["arm"], {})[r["episode_id"]] = float(r["hits"][0])
    rep = {"6k_shm": {"grpo": ("+0.04", "−0.03", "+0.11"), "dpo": ("+0.09", "+0.01", "+0.17"), "iterdpo": ("+0.13", "+0.06", "+0.21"),
                      "fc_full_context": ("+0.15", "+0.07", "+0.24")},
           "6k_shm_phi": {"grpo": ("+0.04", "−0.02", "+0.11"), "dpo": ("+0.08", "0.00", "+0.17"), "iterdpo": ("+0.11", "+0.04", "+0.19")}}
    for tag, arms in rep.items():
        ids = sorted(h[tag]["prompted_1.7b"])
        for arm, (d, lo, hi) in arms.items():
            diffs = [h[tag][arm][i] - h[tag]["prompted_1.7b"][i] for i in ids]
            rng = random.Random(0)
            bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(4000))
            add("§4.1 seed 0", f"{tag} {arm} − untrained", d, sum(diffs) / len(diffs))
            add("§4.1 seed 0", f"{tag} {arm} − untrained CI lo", lo, bs[100], "ci", tol=0.01)
            add("§4.1 seed 0", f"{tag} {arm} − untrained CI hi", hi, bs[3899], "ci", tol=0.01)
    p = [json.loads(l) for l in open(c.E / "grpo_stalepen1_lr3e-5_s0" / "train_log.jsonl") if l.startswith("{")]
    p = [r for r in p if "step" in r]
    add("§2.9", "penalized fraction steps 0–29", "0.19", st.mean(r["frac_questions_penalized"] for r in p[:30]), tol=0.01)
    add("§2.9", "penalized fraction steps 270–299", "0.20", st.mean(r["frac_questions_penalized"] for r in p[-30:]), tol=0.01)
    add("§2.9", "EM term steps 0–29", "0.30", st.mean(r["em_mean"] for r in p[:30]))
    add("§2.9", "EM term steps 270–299", "0.36", st.mean(r["em_mean"] for r in p[-30:]))


SECTIONS.update({"2.6": sec2_6_7, "x": sec_extras})


if __name__ == "__main__":
    main()
