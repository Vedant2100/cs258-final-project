"""Report-script smoke tests (audit 2, G7; CPU only).

(1) Static: every v4 report script that compares arms with the Phi-3.5 reader takes its episode set from
`phi_parsed.parsed_ids` (imports it and calls it). (2) s1_report on a synthetic S1 tree built from real eval files
(core 1.7B files and the V12 reruns, arms renamed to the S1 names; all runs at 3 pseudo-seeds), checking that it
runs end to end, that every comparison has a Phi parsed n below the all-episode n, and that the 1.7B fresh
references have 3 runs. (3) parsed_ids equals the rule computed by hand on the real fit/untrained Phi files.

  python verification/report_smoke.py ~/stalestream-data/node/runs ~/stalestream-data/node_full/data
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stalestream.phi_parsed import parsed_ids

REPORTS = ["variant_report.py", "s1_report.py", "v12_report.py", "dtl_report.py", "s2_report.py", "s3_report.py",
           "lme_report.py", "inject_report.py", "b2_report.py", "mem0_report.py"]
SIZES = ["0.6b", "4b", "8b"]


def static():
    import ast
    bad = []
    for f in REPORTS:
        tree = ast.parse((REPO / "stalestream" / f).read_text())
        imported = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "phi_parsed"
                    for a in n.names}
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} & imported
        if not used:
            bad.append(f)
    return bad


def build_s1(runs, tmp):
    R = tmp / "runs" / "ext" / "s1_size_gate_3run"
    R.mkdir(parents=True)
    (tmp / "runs" / "core").symlink_to(runs / "core")
    (tmp / "runs" / "ext" / "v12_reruns").symlink_to(runs / "ext" / "v12_reruns")
    V = runs / "ext" / "v12_reruns"
    C = runs / "core"
    src_fresh = {1: C / "baselines_fresh" / "eval_fresh{}.jsonl", 2: V / "r1" / "eval_writers{}.jsonl",
                 3: V / "r2" / "eval_writers{}.jsonl"}
    fit_fresh = {1: C / "fit_fresh" / "eval_fresh{}.jsonl", 2: V / "r1" / "eval_writers{}.jsonl",
                 3: V / "r2" / "eval_writers{}.jsonl"}
    for sfx in ("", "_phi"):
        for k in (1, 2, 3):
            out = R / f"eval_fresh_k{k}{sfx}.jsonl"
            with open(out, "w") as fh:
                for s in SIZES:
                    for path, arm, new in ((src_fresh[k], "prompted_1.7b", f"prompted_{s}"),
                                           (fit_fresh[k], "prompted_1.7b_fit", f"prompted_{s}_fit")):
                        for line in open(str(path).format(sfx)):
                            r = json.loads(line)
                            if r["arm"] == arm:
                                r["arm"] = new
                                fh.write(json.dumps(r) + "\n")
        for s in SIZES:
            for k in (1, 2, 3):
                with open(R / f"eval_val_{s}_k{k}{sfx}.jsonl", "w") as fh:
                    for path, arm, new in ((C / "baselines_val" / f"eval_val{sfx}.jsonl", "prompted_1.7b", f"prompted_{s}"),
                                           (C / "fit_val" / f"eval_val{sfx}.jsonl", "prompted_1.7b_fit",
                                            f"prompted_{s}_fit_terse" if k == 1 else f"prompted_{s}_fit")):
                        for line in open(path):
                            r = json.loads(line)
                            if r["arm"] == arm:
                                r["arm"] = new
                                fh.write(json.dumps(r) + "\n")
        for k in (2, 3):
            with open(R / f"eval_val_1.7b_k{k}{sfx}.jsonl", "w") as fh:
                for path, arm in ((C / "baselines_val" / f"eval_val{sfx}.jsonl", "prompted_1.7b"),
                                  (C / "fit_val" / f"eval_val{sfx}.jsonl", "prompted_1.7b_fit")):
                    for line in open(path):
                        if json.loads(line)["arm"] == arm:
                            fh.write(line)
    for s in SIZES:
        (R / f"fit_choice_{s}.json").write_text(json.dumps({"size": s, "variant": "fit_terse"}))
    (R / "progress.log").write_text(json.dumps({"parity_prompted_4b_fresh_em_runs": [0, 0, 0], "pass": True}) + "\n")
    return tmp / "runs"


def main():
    runs, data = Path(sys.argv[1]), Path(sys.argv[2])
    res = {"static_missing_phi_parsed": static()}
    C, V = runs / "core", runs / "ext" / "v12_reruns"
    load = lambda p, arm: {r["episode_id"]: r for r in map(json.loads, open(p)) if r["arm"] == arm}
    files = [load(C / "fit_fresh" / "eval_fresh_phi.jsonl", "prompted_1.7b_fit"),
             load(V / "r1" / "eval_writers_phi.jsonl", "prompted_1.7b_fit"),
             load(C / "baselines_fresh" / "eval_fresh_phi.jsonl", "prompted_1.7b")]
    hand = sorted(e for e in files[0] if all(f[e]["list_parsed"] for f in files))
    res["parsed_ids_matches_hand"] = parsed_ids(files) == hand
    with tempfile.TemporaryDirectory() as td:
        tr = build_s1(runs, Path(td))
        out = Path(td) / "s1.json"
        p = subprocess.run([sys.executable, "-m", "stalestream.s1_report", "--runs", str(tr), "--data", str(data),
                            "--out", str(out)], cwd=REPO, capture_output=True, text=True,
                           env=dict(os.environ, HF_HUB_OFFLINE="1"))
        res["s1_report_rc"] = p.returncode
        if p.returncode == 0:
            d = json.loads(out.read_text())
            q, ph = d["fresh"]["qwen"]["diffs"], d["fresh"]["phi"]["diffs"]
            res["s1_phi_parsed_n_below_all"] = all(ph[k]["n"] < q[k]["n"] for k in q)
            res["s1_ref_runs"] = {g: len(d["fresh"]["qwen"]["arms"][g]["per_run"])
                                  for g in ("prompted_1.7b", "prompted_1.7b_fit", "GRPO", "prompted_4b_fit")}
            res["s1_trigger_keys"] = sorted(d["trigger"]["rows"])
        else:
            res["s1_stderr"] = p.stderr[-2000:]
    ok = (not res["static_missing_phi_parsed"] and res["parsed_ids_matches_hand"] and res["s1_report_rc"] == 0
          and res.get("s1_phi_parsed_n_below_all") and set(res.get("s1_ref_runs", {}).values()) == {3})
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
