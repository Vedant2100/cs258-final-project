"""V12 reader completion (2026-12-03, job 331253; CPU only, read-only). The reader rows the V12 reruns lacked:
Qwen3-1.7B (§9.1 crossed reader), Llama-3.1-8B-Instruct (§8.10 E1) and Qwen3-32B-AWQ (§8.1). For each, every
reported comparison with untrained or fit_terse is computed with the original single run ("orig", which must
reproduce the reported CI) and with the original plus the V12 reruns r1 / r2 read by that reader as 3 pseudo-seeds
("v12"); same bootstrap as v12_report (long_report.boot, 4,000 draws, seed 0), all episodes (these readers' parse
failure is <= 0.013 in every arm, so the §4 rule changes nothing, §8.12). Rule as V12: a claim survives if its v12 CI
still excludes 0 with the same sign.

  python -m stalestream.v12_readers_report --runs runs --data data --out v12_readers.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .phi_parsed import load
from .v12_report import compare, group

TRAINED = ("grpo", "dpo", "iterdpo", "rft")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    C, E = a.runs / "core", a.runs / "ext"
    V = E / "v12_reruns"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "v4_fresh" / "test.jsonl"))}
    out = {}

    def reruns(tag, arm):
        return [load(V / r / f"eval_writers_{tag}.jsonl", eps, arm)[arm] for r in ("r1", "r2")]

    B = E / "b1_self_answer"
    G = {"untrained": group([load(B / "eval_base_fresh_17b.jsonl", eps, "prompted_1.7b")["prompted_1.7b"]] + reruns("17b", "prompted_1.7b"), True),
         "fit": group([load(B / "eval_fit_fresh_17b.jsonl", eps, "prompted_1.7b_fit")["prompted_1.7b_fit"]] + reruns("17b", "prompted_1.7b_fit"), True),
         "SA": group([load(B / f"eval_sa_s{s}_fresh_17b.jsonl", eps, "grpo")["grpo"] for s in range(3)], False),
         "RIL": group([load(B / f"eval_ril_s{s}_fresh_17b.jsonl", eps, "grpo")["grpo"] for s in range(3)], False)}
    out["Qwen3-1.7B (§9.1)"] = {f"{x} - {y}": compare(G, x, y, False) for x in ("SA", "RIL") for y in ("fit", "untrained")}
    L = E / "llama_reader"
    G = {"untrained": group([load(L / "eval_baselines_fresh.jsonl", eps, "prompted_1.7b")["prompted_1.7b"]] + reruns("llama", "prompted_1.7b"), True),
         "fit": group([load(L / "eval_fit_fresh.jsonl", eps, "prompted_1.7b_fit")["prompted_1.7b_fit"]] + reruns("llama", "prompted_1.7b_fit"), True)}
    for m in TRAINED:
        G[m] = group([load(L / f"eval_{m}_s{s}_fresh.jsonl", eps, m)[m] for s in range(3)], False)
    out["Llama-3.1-8B (§8.10)"] = {f"{x} - {y}": compare(G, x, y, False) for x in TRAINED for y in ("fit", "untrained")}
    R32 = load(E / "reader32b" / "eval_32b.jsonl", eps)
    G = {"untrained": group([R32["prompted_1.7b"]] + reruns("32b", "prompted_1.7b"), True),
         "fit": group([R32["prompted_1.7b_fit"]] + reruns("32b", "prompted_1.7b_fit"), True)}
    for m in TRAINED:
        G[m] = group([R32[f"{m}_s{s}"] for s in range(3)], False)
    out["Qwen3-32B-AWQ (§8.1)"] = {f"{x} - {y}": compare(G, x, y, False) for x in TRAINED for y in ("fit", "untrained")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for sec, d in out.items():
        for k, c in d.items():
            o, n = c["orig"]["all"], c["v12"]["all"]
            print(f"{sec} | {k} | {o['d']:+.3f} [{o['ci'][0]:+.3f}, {o['ci'][1]:+.3f}] | {n['d']:+.3f} [{n['ci'][0]:+.3f}, {n['ci'][1]:+.3f}] | {c['verdict']}")


if __name__ == "__main__":
    main()
