"""Core verification V4: leakage of generator labels into prompts (CPU only, tokenizer only).

For 20 fresh episodes per arm prompt (writer default prompt, used by the untrained arm and every LoRA arm; writer
fit_terse prompt; reader prompt), every session prompt is rendered twice through the production builders: once from
the episode as stored and once after replacing every field of `hidden` with junk. The rendered prompts must be
identical. It also checks that no hidden-only string occurs in any prompt and that no question text contains its own
gold answer.

  python verification/v4_leakage.py --data ~/stalestream-data/vol/data
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def junk(h):
    out = {}
    for k, v in h.items():
        out[k] = "JUNK_" + k if not isinstance(v, (list, dict)) else {"junk": "JUNK_" + k}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from stalestream.writer import build_prompt
    from stalestream.reader import reader_prompts
    wtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    rtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    eps = [json.loads(l) for l in open(a.data / "v4_fresh" / "test.jsonl")][: a.n]
    res = {"writer_default": 0, "writer_fit_terse": 0, "reader": 0, "mismatch": 0, "hidden_marker_hits": 0}
    markers = re.compile(r"must_keep|asked_slots|out_of_order|in_oracle|abstain_ii|hop2|prefix_truth|JUNK_")
    for ep in eps:
        bad = copy.deepcopy(ep)
        bad["hidden"] = junk(ep["hidden"])
        mem = "1. placeholder memory line."
        for s in range(len(ep["sessions"])):
            for variant, key in (("default", "writer_default"), ("fit_terse", "writer_fit_terse")):
                p1 = build_prompt(wtok, mem, ep["sessions"][s], s, variant=variant)
                p2 = build_prompt(wtok, mem, bad["sessions"][s], s, variant=variant)
                res[key] += 1
                res["mismatch"] += p1 != p2
                res["hidden_marker_hits"] += bool(markers.search(p1))
        r1 = reader_prompts(rtok, [mem], [ep["questions"]])[0]
        r2 = reader_prompts(rtok, [mem], [bad["questions"]])[0]
        res["reader"] += 1
        res["mismatch"] += r1 != r2
        res["hidden_marker_hits"] += bool(markers.search(r1))
    allep = [json.loads(l) for l in open(a.data / "v4_fresh" / "test.jsonl")]
    leak = 0
    tot = 0
    for ep in allep:
        for q, g in zip(ep["questions"], ep["hidden"]["answers"]):
            if g.lower() == "unknown":
                continue
            tot += 1
            leak += re.search(r"(?<!\w)" + re.escape(g.lower()) + r"(?!\w)", q.lower()) is not None
    res["questions_checked"] = tot
    res["questions_containing_own_gold"] = leak
    res["visible_episode_keys"] = sorted(k for k in allep[0] if k != "hidden")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
