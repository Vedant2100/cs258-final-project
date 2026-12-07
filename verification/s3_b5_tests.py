"""CPU tests for the S3 / b5 training knobs (STATUS 2026-12-01 S3 and b5 preregistrations; 2026-12-03 audit 2).

(1) `--save-at` is default-off: its default is empty and its only use is a save after the step's log record,
so the training loop at default is unchanged. (2) grpo_writer.sh with GROUP, EPS_PER_STEP, LORA_R and SAVE_AT unset
renders exactly the core flags (--lora-r 16 --episodes-per-step 4 --group 8, no --save-at); with b5 / S3 values
it renders those. (3) eval_lora passes --lora-r, 16 by default. (4) `writer.lora_cap` maps r to the smallest vLLM
rank size >= r: 16 stays 16 (core unchanged), 4 -> 8, 64 -> 64.

  python verification/s3_b5_tests.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stalestream.writer import lora_cap


def render(env):
    line = [l for l in (REPO / "scripts/core/grpo_writer.sh").read_text().splitlines() if "--lora-r" in l][0]
    frag = line[line.index("--lora-r"):line.index("--sampler-gpu-mem")] + line[line.index("--rep-penalty $REP"):
                                                                              line.index("--out $R")]
    frag = frag.replace("$REP", "0")
    out = subprocess.run(["bash", "-c", f"echo {frag}"], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", **env}).stdout.split()
    return " ".join(out)


def main():
    g = (REPO / "stalestream/grpo.py").read_text()
    res = {}
    res["save_at_default_empty"] = bool(re.search(r'"--save-at", type=int, nargs="\*", default=\[\]', g))
    uses = [m.start() for m in re.finditer(r"args\.save_at", g)]
    res["save_at_single_use_after_log"] = (len(uses) == 1 and g.rfind("print(json.dumps(rec), flush=True)", 0, uses[0]) > 0
                                           and "if step + 1 in args.save_at:" in g)
    core = render({})
    res["writer_default"] = core
    res["writer_default_ok"] = core == "--lora-r 16 --episodes-per-step 4 --group 8 --rep-penalty 0"
    b5 = render({"GROUP": "16", "EPS_PER_STEP": "2", "LORA_R": "64", "SAVE_AT": "100 300 600"})
    res["writer_b5_s3"] = b5
    res["writer_b5_s3_ok"] = b5 == "--lora-r 64 --episodes-per-step 2 --group 16 --rep-penalty 0 --save-at 100 300 600"
    c = (REPO / "scripts/core/common.sh").read_text()
    res["eval_lora_rank_ok"] = "--lora-r ${LORA_R:-16} --arm $arm" in c
    res["lora_cap"] = {r: lora_cap(r) for r in (4, 8, 16, 32, 64)}
    res["lora_cap_ok"] = res["lora_cap"] == {4: 8, 8: 8, 16: 16, 32: 32, 64: 64}
    ok = all(v for k, v in res.items() if k.endswith("_ok") or k.startswith("save_at"))
    res["pass"] = ok
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
