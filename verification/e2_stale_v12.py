"""Stale-only share on the longer streams (RESULTS §8.8–§8.9) with fit_terse and untrained at three runs (V12).

For 8, 12 and 20 sessions: the stale-only share (§2.7 class i) of the original long-stream evaluation and the two V12
reruns (runs/ext/v12_reruns/e2/{r1,r2}) of fit_terse and untrained, and of every GRPO seed, with the Qwen3-4B reader,
through stalestream.variant_report.stale_measures (the §8.8 measure). The original rows must reproduce §8.8.

  HF_HUB_OFFLINE=1 python verification/e2_stale_v12.py RUNS DATA > verification/out/e2_stale_v12.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stalestream.variant_report import stale_measures

RUNS, DATA = Path(sys.argv[1]), Path(sys.argv[2])
repo = Path(__file__).resolve().parents[1]
E = RUNS / "ext"
out = {}
for n in (8, 12, 20):
    orig = E / "long_streams" / f"eval_L{n}_qwen.jsonl"
    specs = [f"grpo_s{s}={orig}@grpo_s{s}" for s in range(3)]
    for g, arm in (("fit", "prompted_1.7b_fit"), ("untrained", "prompted_1.7b")):
        specs.append(f"{g}_orig={orig}@{arm}")
        specs += [f"{g}_{r}={E / 'v12_reruns' / 'e2' / r / f'eval_L{n}_qwen.jsonl'}@{arm}" for r in ("r1", "r2")]
    res = stale_measures(repo, RUNS / "core", DATA / "long" / f"L{n}", "test", specs)
    out[f"L{n}"] = {k: v.get("stale_only") for k, v in res.items()}
print(json.dumps(out, indent=1))
