"""GPU-hours by report item from Slurm accounting (CPU only, read-only).

Sums AllocTRES gres/gpu x ElapsedRaw over every StaleStream job (name ss-*) that holds a GPU, from the given start
date, grouped by the item each job belongs to (first matching pattern). Failed and cancelled jobs are counted in
their item and also reported separately. Output: a JSON table, and a LaTeX table body with --tex.

  python verification/gpu_hours.py --since 2026-11-01 --out gpu_hours.json [--tex gpu_hours.tex]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
from pathlib import Path

ITEMS = [
    ("Core training: GRPO (grid, seeds)", r"grpo_grid|grpo_pick|grpo_9e-5|grpo_lr|grpo_seed"),
    ("Core training: DPO, iterDPO, RFT, banks", r"dpo|rft|bank|fit_banks"),
    ("Baselines and pipelines", r"bl_|baseline|backfill|pipeline|matched|extract"),
    ("Stale penalty and reward variants (b3, b4a, b4b, lambda=1)", r"stalepen|b3_|b4a_|b4b_"),
    ("Operations writer", r"grpo_ops|ops_"),
    ("Reader-in-loop vs self-answer (b1)", r"b1_|replay|selfans"),
    ("Budget sweep and S2 budgets", r"budget|s2_"),
    ("Longer streams (E2)", r"e2_"),
    ("Held-out readers (32B, Llama) and V12 reruns", r"reader32b|llama|v12_|x32"),
    ("Transfer: FactConsolidation, LME, LoCoMo, v3r", r"fc_|lme|locomo|v3r|mp_|mempoison"),
    ("S1 writer-size gate", r"s1_"),
    ("Replay gates and probes", r"v2_|probe|gpu_probe|smoke"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-01")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tex", type=Path)
    a = ap.parse_args()
    raw = subprocess.run(["sacct", "-X", "-n", "-P", "-S", a.since, "-E", "now",
                          "-o", "JobID,JobName,State,ElapsedRaw,AllocTRES"], capture_output=True, text=True, check=True).stdout
    by = collections.defaultdict(lambda: {"gpu_h": 0.0, "jobs": 0, "failed_or_cancelled_gpu_h": 0.0})
    total = bad = 0.0
    for line in raw.splitlines():
        jid, name, state, el, tres = line.split("|")
        m = re.search(r"gres/gpu=(\d+)", tres)
        if not name.startswith("ss-") or not m or not el:
            continue
        h = int(m.group(1)) * int(el) / 3600
        item = next((t for t, p in ITEMS if re.search(p, name[3:])), "Other")
        by[item]["gpu_h"] += h
        by[item]["jobs"] += 1
        if not state.startswith("COMPLETED") and not state.startswith("RUNNING"):
            by[item]["failed_or_cancelled_gpu_h"] += h
            bad += h
        total += h
    out = {"since": a.since, "total_gpu_h": round(total, 1), "failed_or_cancelled_gpu_h": round(bad, 1),
           "items": {k: {x: round(y, 1) if isinstance(y, float) else y for x, y in v.items()}
                     for k, v in sorted(by.items(), key=lambda kv: -kv[1]["gpu_h"])}}
    a.out.write_text(json.dumps(out, indent=1))
    if a.tex:
        rows = [f"{k} & {v['gpu_h']:.1f} & {v['jobs']} \\\\" for k, v in out["items"].items()]
        rows.append(f"\\midrule Total & {total:.1f} & {sum(v['jobs'] for v in by.values())} \\\\")
        a.tex.write_text("\n".join(rows).replace("lambda=1", "$\\lambda{=}1$") + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
