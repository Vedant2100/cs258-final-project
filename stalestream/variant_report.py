"""Reward-variant GRPO report: b3 (stale penalty λ < 1) and b4a/b4b (STATUS 2026-11-24 preregistrations; CPU only).

Per variant seed, on val and fresh (Qwen3-4B reader): overall, conflict and stable EM; on conflict questions the
§2.8 measures from verification/h_stale_cause.py (superseded answers, "unknown", current among committed
conflict answers = current / (1 − unknown), stale-only) and late-stale replaced from verification/h_overwrite.py;
the same for the reference arms (core GRPO 3e-5 seeds, λ = 1 seeds, fit_terse). Fresh comparisons with the
two-level bootstrap of §2.1: variant − core GRPO, − fit_terse and − untrained (overall EM), with fit_terse and
untrained as 3 pseudo-seeds (original + V12 reruns; audit 2, G2), Qwen3-4B and Phi-3.5 (episodes parsed by every
compared file, `phi_parsed.parsed_ids`; G7). The b3 rule per λ is applied on both splits against the core GRPO
seed range.

b4a (--b3-rule, the same labels): adds abstain-question EM per arm. b4b (--b4b): duplicate-line share (grpo.dup_share's
metric on every session's raw writer output), share of sessions at the generation cap (320 at 160, 2,048 at 1,024),
EM and correct values per 100 stored tokens (diagnostics) on fresh at 160 and at 1,024 (b4b re-eval vs the §8.2
b1024 traces of the core seeds); "repetition removed" iff every b4b seed's 1,024 duplicate-line share is below the
core GRPO minimum; "no EM cost" iff the 160 fresh CI against core GRPO includes 0 or is above it (em_cost false).

  python -m stalestream.variant_report --runs runs --data data --variant grpo_stalepen0.5 --out b3_05.json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

from .long_report import boot
from .matched_report import rows
from .diagnostics import Mem, episode_diagnostics
from .phi_parsed import parsed_ids

SPLITS = {"val": ("v4", "val"), "fresh": ("v4_fresh", "test")}


def helper(repo, script, core, data_dir, split_file, specs):
    return subprocess.run([sys.executable, str(repo / "verification" / script), str(repo), str(core), str(data_dir),
                           *specs], capture_output=True, text=True, check=True,
                          env=dict(os.environ, SPLIT=split_file, HF_HUB_OFFLINE="1")).stdout


def stale_measures(repo, core, data_dir, split_file, specs):
    res, name = {}, None
    for line in helper(repo, "h_stale_cause.py", core, data_dir, split_file, specs).splitlines():
        m = re.match(r"^(\S+): class \(i\) n=(\d+) of (\d+)", line)
        if m:
            name = m.group(1)
            res[name] = {"stale_only": round(int(m.group(2)) / int(m.group(3)), 4)}
        elif "reader answers" in line and name:
            a = {k: v[0] for k, v in ast.literal_eval(line.split("CI):", 1)[1].strip()).items()}
            u = a.get("unknown", 0)
            res[name].update({"superseded": a.get("stale_superseded", 0), "unknown": u,
                              "current_among_committed": round(a.get("current", 0) / (1 - u), 4) if u < 1 else None})
    for line in helper(repo, "h_overwrite.py", core, data_dir, split_file, specs).splitlines():
        m = re.match(r"^(\S+) late_stale n=(\d+) (.*)$", line)
        if m and m.group(1) in res:
            res[m.group(1)]["late_stale_replaced"] = ast.literal_eval(m.group(3)).get("replaced_by_stale", (0,))[0]
    return res


def cat_em(rr, cat):
    h = [x for r in rr.values() for x, c in zip(r["hits"], r["categories"]) if c == cat]
    return round(st.mean(h), 4)


def dup_share(text):
    """Same metric as grpo.dup_share (b4b preregistration): (lines - unique lines) / lines after Mem normalisation."""
    lines = Mem(text).lines
    return (len(lines) - len(set(lines))) / len(lines) if lines else 0.0


def rep_measures(rows, cap, eps, al, budget):
    dups = [dup_share(t["raw"]) for r in rows.values() for t in (r.get("trace") or [])]
    caps = [t["gen_tokens"] >= cap for r in rows.values() for t in (r.get("trace") or [])]
    if not dups:
        raise SystemExit("eval rows have no writer traces")
    num = den = 0
    for e, r in rows.items():
        n, d = episode_diagnostics(eps[e], r, al, budget=budget)["C.correct_per_100_tokens"]
        num, den = num + n, den + d
    return {"em": round(st.mean(r["qa_exact_match"] for r in rows.values()), 4), "dup_share": round(st.mean(dups), 4),
            "sessions_with_dup": round(st.mean(x > 0 for x in dups), 4), "cap_share": round(st.mean(caps), 4),
            "correct_per_100_tokens": round(num / den, 3)}


def b4b_block(runs, data, arms):
    eps = {e["episode_id"]: e for e in map(json.loads, open(data / "v4_fresh" / "test.jsonl"))}
    al = json.loads((data / "v4" / "value_aliases.json").read_text())
    E = runs / "ext"
    res = {"b160": {}, "b1024": {}}
    for k in [f"var_s{s}" for s in range(3)] + [f"grpo_s{s}" for s in range(3)]:
        res["b160"][k] = rep_measures(rows(arms[k] / "eval_grpo_fresh.jsonl"), 320, eps, al, 160)
    for s in range(3):
        res["b1024"][f"var_s{s}"] = rep_measures(rows(E / "b4b_reeval_b1024" / "eval_b1024_qwen.jsonl", f"reppen_s{s}"),
                                                  2048, eps, al, 1024)
        res["b1024"][f"grpo_s{s}"] = rep_measures(rows(E / "budget_sweep" / "eval_b1024_qwen.jsonl", f"grpo_s{s}"),
                                                   2048, eps, al, 1024)
    gmin = min(res["b1024"][f"grpo_s{s}"]["dup_share"] for s in range(3))
    res["repetition_removed"] = all(res["b1024"][f"var_s{s}"]["dup_share"] < gmin for s in range(3))
    res["rule_note"] = "repetition removed iff every b4b seed's 1,024 duplicate-line share < the core GRPO minimum at 1,024"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--variant", required=True, help="run-dir prefix under runs/ext, e.g. grpo_stalepen0.5")
    ap.add_argument("--b3-rule", action="store_true", help="apply the b3 resolution/caution rule (also used for b4a)")
    ap.add_argument("--b4b", action="store_true", help="b4b repetition measures at 160 and 1,024 and the b4b rules")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    C, E = a.runs / "core", a.runs / "ext"
    V12 = E / "v12_reruns"
    arms = {f"var_s{s}": E / f"{a.variant}_lr3e-5_s{s}" for s in range(3)}
    arms.update({f"grpo_s{s}": C / f"grpo_lr3e-5_s{s}" for s in range(3)})
    arms.update({f"pen1_s{s}": E / f"grpo_stalepen1_lr3e-5_s{s}" for s in range(3)})
    out = {"variant": a.variant}
    for sp, (ddir, sfile) in SPLITS.items():
        eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / ddir / f"{sfile}.jsonl"))}
        ids = sorted(eps)
        files = {k: d / f"eval_grpo_{sp}.jsonl" for k, d in arms.items()}
        files["fit"] = C / f"fit_{sp}" / f"eval_{sp}.jsonl"
        rr = {k: rows(f, "prompted_1.7b_fit" if k == "fit" else None) for k, f in files.items()}
        for k, v in rr.items():
            if sorted(v) != ids:
                raise SystemExit(f"{sp} {k}: episode set differs from the data")
            for eid, r in v.items():
                if r["gold"] != eps[eid]["hidden"]["answers"]:
                    raise SystemExit(f"{sp} {k} {eid}: gold differs from the data")
        specs = [f"{k}={f}" + ("@prompted_1.7b_fit" if k == "fit" else "") for k, f in files.items()]
        sm = stale_measures(repo, C, a.data / ddir, sfile, specs)
        per = {k: {"em": round(st.mean(r["qa_exact_match"] for r in v.values()), 4), "conflict_em": cat_em(v, "conflict"),
                   "stable_em": cat_em(v, "stable"), "abstain_em": cat_em(v, "abstain"), **sm.get(k, {})}
               for k, v in rr.items()}
        res = {"per_arm": per}
        if sp == "fresh":
            for rd, sfx in (("qwen", ""), ("phi", "_phi")):
                G = {"var": [rows(arms[f"var_s{s}"] / f"eval_grpo_{sp}{sfx}.jsonl") for s in range(3)],
                     "core_grpo": [rows(arms[f"grpo_s{s}"] / f"eval_grpo_{sp}{sfx}.jsonl") for s in range(3)]}
                for ref, arm, core in (("fit_terse", "prompted_1.7b_fit", "fit_fresh"),
                                       ("untrained", "prompted_1.7b", "baselines_fresh")):
                    G[ref] = [rows(C / core / f"eval_fresh{sfx}.jsonl", arm)] + [
                        rows(V12 / r / f"eval_writers{sfx}.jsonl", arm) for r in ("r1", "r2")]
                for k, v in G.items():
                    for f in v:
                        if sorted(f) != ids or any(f[e]["gold"] != eps[e]["hidden"]["answers"] for e in ids):
                            raise SystemExit(f"{sp} {rd} {k}: episodes or gold differ from the data")
                use = parsed_ids if rd == "phi" else (lambda fs: ids)
                for ref in ("core_grpo", "fit_terse", "untrained"):
                    pid = use(G["var"] + G[ref])
                    Vv = [{e: f[e]["qa_exact_match"] for e in pid} for f in G["var"]]
                    Rr = [{e: f[e]["qa_exact_match"] for e in pid} for f in G[ref]]
                    lo, hi = boot(Vv, Rr, pid)
                    d = st.mean(st.mean(x.values()) for x in Vv) - st.mean(st.mean(x.values()) for x in Rr)
                    key = f"variant - {ref}" if rd == "qwen" else f"variant - {ref} (phi, parsed)"
                    res[key] = {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(pid)}
            res["refs_note"] = "fit_terse and untrained: original + V12 reruns r1, r2 as pseudo-seeds (audit 2, G2)"
        if a.b3_rule:
            g = [per[f"grpo_s{s}"] for s in range(3)]
            v = [per[f"var_s{s}"] for s in range(3)]
            gmin = lambda k: min(x[k] for x in g)
            gmax = lambda k: max(x[k] for x in g)
            resolution = all(x["superseded"] < gmin("superseded") and x["conflict_em"] >= gmin("conflict_em") for x in v)
            caution = all(x["superseded"] < gmin("superseded") and x["conflict_em"] < gmin("conflict_em")
                          and x["unknown"] > gmax("unknown") for x in v)
            res["b3_rule"] = "resolution" if resolution else "caution" if caution else "no consistent effect"
        out[sp] = res
    if a.b3_rule:
        out["b3_verdict_both_splits"] = (out["val"]["b3_rule"] if out["val"]["b3_rule"] == out["fresh"]["b3_rule"]
                                         else "no consistent effect (splits disagree)")
    out["em_cost"] = out["fresh"]["variant - core_grpo"]["ci"][1] < 0
    if a.b4b:
        out["b4b"] = b4b_block(a.runs, a.data, arms)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
