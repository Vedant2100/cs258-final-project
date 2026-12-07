"""Markdown tables from a report.py output (CPU only, read-only).

  python -m stalestream.results_table runs/core/results_val/report_qwen.jsonl --title "val / reader qwen"

Prints three tables: overall EM (with the paired delta vs the --ref arm when present), EM by question
category, and the memory-content diagnostics. Arms are sorted by overall EM, highest first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CATS = ["conflict", "stable", "multihop", "abstain"]
DIAG = ["A.coverage[asked]", "A.stale[asked]", "A.omission[asked]", "A.precision", "A.hallucinated_values",
        "A.abstain_i_hallucination", "A.abstain_ii_leakage", "A.chatter_retention", "C.stored_tokens",
        "C.truncation_rate"]


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def ci(v, d=3):
    return "–" if not v else f"{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]"


def tables(reps, title):
    reps = sorted(reps, key=lambda r: -r["em_mean"])
    refkey = next((k for r in reps for k in r if k.startswith("vs_")), None)
    out = [f"### {title}", ""]
    head = ["arm", "seeds", "EM", "sd", "parse fail"] + ([f"Δ {refkey[3:]} (seed+episode CI)"] if refkey else [])
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in reps:
        row = [r["arm"], str(r["seeds"]), f(r["em_mean"]), f(r.get("em_sd")), f(r.get("list_parse_failure_rate"))]
        if refkey:
            row.append(ci(r.get(refkey, {}).get("seed_and_episode")) if r["arm"] != refkey[3:] else "ref")
        out.append("| " + " | ".join(row) + " |")
    if any("em_by_category" in r for r in reps):
        n = next(r["n_by_category_per_seed"] for r in reps if "n_by_category_per_seed" in r)
        out += ["", "| arm | " + " | ".join(f"{c} (n={n.get(c, 0)})" for c in CATS) + " | abstain literal / empty |",
                "|" + "---|" * (len(CATS) + 2)]
        for r in reps:
            c = r.get("em_by_category", {})
            a = r.get("abstain_correct_split", {})
            out.append("| " + " | ".join([r["arm"]] + [f(c.get(k)) for k in CATS]
                                         + [f"{f(a.get('literal_unknown'))} / {f(a.get('empty_slot'))}"]) + " |")
    if any("diagnostics" in r for r in reps):
        out += ["", "| arm | " + " | ".join(DIAG) + " |", "|" + "---|" * (len(DIAG) + 1)]
        for r in reps:
            d = r.get("diagnostics", {})
            out.append("| " + " | ".join([r["arm"]] + [f(d[k][0], 1 if k == "C.stored_tokens" else 3) if d.get(k) else "–"
                                                        for k in DIAG]) + " |")
        out += ["", "Diagnostics are string-match lower bounds (point estimates; CIs are in the report JSON)."]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    print(tables([json.loads(l) for l in a.report.open()], a.title or a.report.stem))


if __name__ == "__main__":
    main()
