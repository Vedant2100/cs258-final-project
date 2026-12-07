"""V1 coverage: every decimal number printed in RESULTS_v4.md §1–§6, with whether a V1 check reproduces it.

  python verification/coverage.py verification/v1_checks_all.json
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def norm(x):
    return x.replace("−", "-").replace("+", "").lstrip("-").rstrip("%")


def main():
    checks = json.load(open(sys.argv[1]))
    text = (ROOT / "RESULTS_v4.md").read_text().split("\n## 7.")[0]
    sec = "§0"
    found = collections.defaultdict(list)
    for line in text.splitlines():
        m = re.match(r"^#+ (\d+(?:\.\d+)?)", line)
        if m:
            sec = "§" + m.group(1)
        for num in re.findall(r"[−+-]?\d+\.\d+%?", line):
            found[sec].append(norm(num))
    rep = {norm(c["reported"]) for c in checks if c["ok"]}
    out = {}
    for s, nums in found.items():
        miss = [n for n in nums if n not in rep]
        out[s] = {"numbers": len(nums), "reproduced": len(nums) - len(miss), "not_reproduced": sorted(set(miss), key=float)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
