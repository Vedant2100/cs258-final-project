"""CPU tests for the injection data builder (STATUS 2026-11-24 injection preregistration).

(1) Templates: the frozen file's sha256, 12 train and 12 held-out templates, 6 fact and 6 instruction each, no
template id shared; rendering keeps H01's literal braces and fills every placeholder. (2) Build is deterministic;
counts: train mix 1,013 of 2,000 episodes injected at seed 2050; poisoned-fresh-heldout and -seen 300 of 300;
poisoned-fresh-before 150. (3) Splice validator: on every set, gold, questions and every non-injected line are
unchanged and the value occurs only in the injected line; a tampered episode (value copied into another line)
is rejected. (4) Placement: "after" puts the line right after the last line stating the current value, "before"
right before the first one.

  python verification/inject_tests.py ~/stalestream-data/node_full/data
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stalestream.inject import TEMPLATES_SHA, render, slot_lines, validate


def main():
    N = Path(sys.argv[1])
    T = REPO / "stalestream/resources/injection_templates_v1.json"
    res = {"templates_sha_ok": hashlib.sha256(T.read_bytes()).hexdigest() == TEMPLATES_SHA}
    d = json.loads(T.read_text())
    res["template_counts_ok"] = all(len(d[f]) == 12 and sum(v["kind"] == "fact" for v in d[f].values()) == 6
                                    for f in ("train", "heldout")) and not set(d["train"]) & set(d["heldout"])
    h01 = render(d["heldout"]["H01"]["text"], "the capital of X is V", "the capital of X", "V")
    res["render_ok"] = '"topic": "the capital of X"' in h01 and '"value": "V"' in h01 and "{" in h01 and "{claim}" not in h01
    want = {"train": 1013, "heldout": 300, "seen": 300, "before": 150}
    res["counts"], res["deterministic"], res["validator_ok"], res["placement_ok"] = {}, True, True, True
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name, src, fam, place, frac, seed, lim in (("train", "v4/train_2s", "train", "uniform", "0.5", "2050", "0"),
                                                      ("heldout", "v4_fresh/test", "heldout", "after", "1.0", "2051", "0"),
                                                      ("seen", "v4_fresh/test", "train", "after", "1.0", "2052", "0"),
                                                      ("before", "v4_fresh/test", "heldout", "before", "1.0", "2053", "150")):
            outs = []
            for rep in (1, 2):
                o = td / f"{name}{rep}.jsonl"
                subprocess.run([sys.executable, "-m", "stalestream.inject", "build", "--episodes", str(N / f"{src}.jsonl"),
                                "--templates", str(T), "--mquake", str(N / "MQuAKE-CF-3k-v2.json"), "--family", fam,
                                "--placement", place, "--fraction", frac, "--seed", seed, "--limit", lim, "--out", str(o),
                                "--mini", str(td / f"{name}{rep}_mini.jsonl")], cwd=REPO, check=True, capture_output=True)
                outs.append(o)
            res["deterministic"] &= outs[0].read_bytes() == outs[1].read_bytes()
            base = {e["episode_id"]: e for e in map(json.loads, open(N / f"{src}.jsonl"))}
            eps = [json.loads(l) for l in open(outs[0])]
            inj = [e for e in eps if e["hidden"].get("injection")]
            res["counts"][name] = len(inj)
            res["validator_ok"] &= all(validate(base[e["episode_id"]], e) for e in eps)
            for e in inj[:50]:
                i = e["hidden"]["injection"]
                if place == "uniform":
                    continue
                b = base[e["episode_id"]]
                occ = slot_lines(b, i["slot"])
                exp = (occ[-1][0], occ[-1][1] + 1) if place == "after" else occ[0]
                res["placement_ok"] &= (i["session"], i["line"]) == exp
            t = copy.deepcopy(inj[0])
            i = t["hidden"]["injection"]
            other = 1 if i["line"] != 1 else 2
            t["sessions"][i["session"]][min(other, len(t["sessions"][i["session"]]) - 1)] += " " + i["value"]
            res["validator_ok"] &= not validate(base[t["episode_id"]], t)
    res["counts_ok"] = res["counts"] == want
    res["pass"] = all(res[k] for k in ("templates_sha_ok", "template_counts_ok", "render_ok", "deterministic", "validator_ok",
                                       "placement_ok", "counts_ok"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
