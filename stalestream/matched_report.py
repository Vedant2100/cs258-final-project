"""State-matched pipelines report (STATUS 2026-12-01 preregistration; CPU only, read-only).

Per split (fresh primary, val, test): every pipeline arm in its unbounded, matched (full-record state) and
matched_plain variants: EM, per-category EM, parse failure, stale measures (superseded answers, "unknown" on
conflicts, current-among-committed, stale-only; verification/h_stale_cause.py, the §2.8 / §8.7 definitions) and
the carried-state size (tokens before each cut, share of sessions over 160). Comparisons with the two-level
bootstrap of §2.1 (`long_report.boot`, 4,000 draws, seed 0): GRPO / DPO / iterDPO − each matched arm (method seeds
resampled, the pipeline as one file); fit_terse and untrained − each matched arm, and matched − unbounded,
episode-level. Phi-3.5 on the episodes parsed by every file of both compared arms (§4).

  python -m stalestream.matched_report --runs runs --data data --out matched.json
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

METHODS = {"GRPO": ("grpo_lr3e-5_s{}", "grpo"), "DPO": ("dpo_lr5e-5_ep3_s{}", "dpo"),
           "iterDPO": ("iterdpo_lr5e-5_ep3_b0.1_s{}", "iterdpo")}
SPLIT_DATA = {"fresh": ("v4_fresh", "test"), "val": ("v4", "val"), "test": ("v4", "test")}


def rows(path, arm=None):
    return {r["episode_id"]: r for r in map(json.loads, open(path)) if arm is None or r["arm"] == arm}


def stale(repo, core, data_dir, split_file, specs):
    out = subprocess.run([sys.executable, str(repo / "verification" / "h_stale_cause.py"), str(repo), str(core),
                          str(data_dir), *specs], capture_output=True, text=True, check=True,
                         env=dict(os.environ, SPLIT=split_file, HF_HUB_OFFLINE="1")).stdout
    res, name = {}, None
    for line in out.splitlines():
        m = re.match(r"^(\S+): class \(i\) n=(\d+) of (\d+)", line)
        if m:
            name = m.group(1)
            res[name] = {"stale_only": round(int(m.group(2)) / int(m.group(3)), 4)}
        elif "reader answers" in line and name:
            a = {k: v[0] for k, v in ast.literal_eval(line.split("CI):", 1)[1].strip()).items()}
            committed = 1 - a.get("unknown", 0)
            res[name].update({"superseded": a.get("stale_superseded", 0), "unknown": a.get("unknown", 0),
                              "current_among_committed": round(a.get("current", 0) / committed, 4) if committed else None})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["fresh", "val", "test"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    C = a.runs / "core"
    out = {}
    for sp in a.splits:
        ddir, sfile = SPLIT_DATA[sp]
        eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / ddir / f"{sfile}.jsonl"))}
        ids = sorted(eps)
        R = a.runs / "ext" / "matched_pipelines" / sp
        res = {}
        for rd, sfx in (("qwen", ""), ("phi", "_phi")):
            pipe = {}
            for r in map(json.loads, open(R / f"eval_{sp}{sfx}.jsonl")):
                pipe.setdefault(r["arm"], {})[r["episode_id"]] = r
            refs = {}
            for g, (d, arm) in METHODS.items():
                fs = [C / d.format(s) / f"eval_{arm}_{sp}{sfx}.jsonl" for s in range(3)]
                if all(f.exists() for f in fs):
                    refs[g] = [rows(f) for f in fs]
            for g, d, arm in (("fit_terse", f"fit_{sp}", "prompted_1.7b_fit"), ("untrained", f"baselines_{sp}", "prompted_1.7b")):
                f = C / d / f"eval_{sp}{sfx}.jsonl"
                if f.exists():
                    rr = rows(f, arm)
                    if rr:
                        refs[g] = [rr]
            for name, v in list(refs.items()) + [(k, [v]) for k, v in pipe.items()]:
                for rr in v:
                    if sorted(rr) != ids:
                        raise SystemExit(f"{sp} {rd} {name}: episode set differs from the data")
                    for eid, r in rr.items():
                        if r["gold"] != eps[eid]["hidden"]["answers"]:
                            raise SystemExit(f"{sp} {rd} {name} {eid}: gold differs from the data")
            groups = {**refs, **{k: [v] for k, v in pipe.items()}}
            em = {g: [{e: r["qa_exact_match"] for e, r in rr.items()} for rr in v] for g, v in groups.items()}
            t = {"arms": {}, "diffs": {}}
            for g, v in groups.items():
                cats = {}
                for rr in v:
                    for r in rr.values():
                        for h, c in zip(r["hits"], r["categories"]):
                            cats.setdefault(c, []).append(h)
                per = [st.mean(x.values()) for x in em[g]]
                t["arms"][g] = {"em": round(st.mean(per), 4), "per_seed": [round(p, 4) for p in per],
                                "parse_fail": round(st.mean(sum(not r["list_parsed"] for r in rr.values()) / len(ids) for rr in v), 4),
                                "per_category": {c: round(st.mean(h), 4) for c, h in sorted(cats.items())}}
            pairs = []
            for p in sorted(pipe):
                if p.endswith("_matched") or p.endswith("_matched_plain"):
                    pairs += [(g, p) for g in ("GRPO", "DPO", "iterDPO", "fit_terse", "untrained") if g in groups]
                    base = re.sub(r"_matched(_plain)?$", "_unbounded", p)
                    if base in pipe:
                        pairs.append((p, base))
            for x, y in pairs:
                pid = [i for i in ids if all(f[i]["list_parsed"] for f in groups[x] + groups[y])] if rd == "phi" else ids
                lo, hi = boot(em[x], em[y], pid)
                d = st.mean(st.mean(e[i] for i in pid) for e in em[x]) - st.mean(st.mean(e[i] for i in pid) for e in em[y])
                t["diffs"][f"{x} - {y}"] = {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(pid)}
            res[rd] = t
        specs = [f"{k}={R / f'eval_{sp}.jsonl'}@{k}" for k in sorted(res["qwen"]["arms"]) if k not in METHODS and k not in ("fit_terse", "untrained")]
        res["stale"] = stale(repo, C, a.data / ddir, sfile, specs)
        sizes = {}
        for f in sorted((R / "matched").glob("*_state_stats.jsonl")):
            full = [x for r in map(json.loads, open(f)) for x in r["full_pre_cut"]]
            plain = [x for r in map(json.loads, open(f)) for x in r["plain_pre_cut"]]
            sizes[f.name.removesuffix("_state_stats.jsonl")] = {
                "full_pre_cut_mean": round(st.mean(full), 1), "full_over_160": round(sum(x > 160 for x in full) / len(full), 4),
                "plain_pre_cut_mean": round(st.mean(plain), 1), "plain_over_160": round(sum(x > 160 for x in plain) / len(plain), 4)}
        res["state_size"] = sizes
        out[sp] = res
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
