"""b4 reward flags, CPU unit tests: unknown_credited at credit 0 equals EM; at 0.25 matches the spec; dup_share is the
preflight metric (Mem-normalised duplicate-line share).

  python verification/b4_reward_tests.py ~/stalestream-data/vol/data
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stalestream.grpo import dup_share, unknown_credited
from stalestream.reader import normalize, score


def main():
    D = Path(sys.argv[1])
    al = json.loads((D / "v4" / "value_aliases.json").read_text())
    eps = [json.loads(l) for l in open(D / "v4" / "val.jsonl")][:200]
    rng = random.Random(0)
    n = bad = 0
    for ep in eps:
        h = ep["hidden"]
        g = h["answers"]
        for _ in range(5):
            preds = [rng.choice([x, "unknown", "Paris", ""]) for x in g]
            em, hits = score(preds, g, al)
            r0 = unknown_credited(preds, g, h["categories"], al, 0.0)[0]
            r1, e1, _ = unknown_credited(preds, g, h["categories"], al, 0.25)
            exp = sum(1.0 if hit else (0.25 if c == "conflict" and normalize(p) == "unknown" else 0.0)
                      for p, hit, c in zip(preds, hits, h["categories"])) / len(g)
            n += 1
            bad += abs(r0 - em) > 1e-12 or abs(r1 - exp) > 1e-12 or e1 != em
    cases = {"a.\nb.\na.\n": 1 / 3, "": 0.0, "x\ny": 0.0}
    dbad = sum(abs(dup_share(t) - v) > 1e-12 for t, v in cases.items())
    print(json.dumps({"unknown_credited_cases": n, "mismatches": bad, "dup_share_mismatches": dbad}))
    sys.exit(1 if bad or dbad else 0)


if __name__ == "__main__":
    main()
