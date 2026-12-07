"""CPU tests for Dynamic-TempLAMA (STATUS 2026-12-01 preregistration; audit 2 G5, G7).

(1) build: 300 episodes of 6 conflict + 2 stable facts, distinct subjects within an episode, no fact reused, no gold
string in any question, deterministic for the seed; conflict facts have a non-empty stale set that excludes the
gold; each session line carries its quarter. (2) subset refuses an eval file that holds any arm other than
no_memory. (3) dtl_report on a synthetic 20-episode tree: a writer that answers every gold scores current-value EM 1
and superseded 0; one that answers the first stale value scores superseded 1; no_memory answering "unknown" puts
every question in the subset; Phi rows use phi_parsed.parsed_ids (an unparsed episode is dropped from the Phi
comparison only).

  python verification/dtl_tests.py ~/stalestream-data/data/DynamicTempLAMA
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(*a, check=True):
    return subprocess.run([sys.executable, "-m", *a], cwd=REPO, capture_output=True, text=True, check=check)


def main():
    D = Path(sys.argv[1])
    res = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for i in (1, 2):
            run("stalestream.dtl", "build", "--data", str(D / "test_2019-2022-12_quarter.jsonl"), "--templates",
                str(D / "my_templates.csv"), "--out-dir", str(td / f"b{i}"))
        res["deterministic"] = (td / "b1/test.jsonl").read_bytes() == (td / "b2/test.jsonl").read_bytes()
        eps = [json.loads(l) for l in open(td / "b1/test.jsonl")]
        ids = [f["id"] for e in eps for f in e["hidden"]["dtl_facts"]]
        res["episodes_300"] = len(eps) == 300
        res["shape_ok"] = all(e["hidden"]["categories"].count("conflict") == 6 and e["hidden"]["categories"].count("stable") == 2
                              and len({f["subject"] for f in e["hidden"]["dtl_facts"]}) == 8 for e in eps)
        res["no_fact_reused"] = len(ids) == len(set(ids))
        res["no_gold_in_question"] = not any(g.lower() in q.lower() for e in eps for g in e["hidden"]["answers"] for q in e["questions"])
        res["stale_sets_ok"] = all((f["stale"] and e["hidden"]["answers"][j] not in f["stale"]) if c == "conflict" else not f["stale"]
                                   for e in eps for j, (f, c) in enumerate(zip(e["hidden"]["dtl_facts"], e["hidden"]["categories"])))
        res["lines_dated"] = all(l.startswith("[20") for e in eps for s in e["sessions"] for l in s)
        data = td / "d"
        data.mkdir()
        small = eps[:20]
        (data / "test.jsonl").write_text("".join(json.dumps(e) + "\n" for e in small))
        R = td / "runs/ext/dtl"
        R.mkdir(parents=True)

        def rows(arm, pred, parsed=lambda e: True):
            out = []
            for e in small:
                h = e["hidden"]
                p = [pred(e, j) for j in range(8)]
                out.append({"episode_id": e["episode_id"], "arm": arm, "preds": p, "gold": h["answers"],
                            "hits": [x == g for x, g in zip(p, h["answers"])], "list_parsed": parsed(e),
                            "memory": "\n".join(f"{f['subject']} {p[j]}" for j, f in enumerate(h["dtl_facts"]))})
            return out
        gold = lambda e, j: e["hidden"]["answers"][j]
        stale = lambda e, j: (e["hidden"]["dtl_facts"][j]["stale"] or [e["hidden"]["answers"][j]])[0]
        for rd in ("qwen", "phi"):
            for k in (1, 2, 3):
                (R / f"eval_nomem_k{k}_{rd}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows("no_memory", lambda e, j: "unknown")))
                ev = rows("prompted_1.7b", stale) + rows("prompted_1.7b_fit", stale)
                if k == 1:
                    ev += rows("oracle", gold)
                    for s in range(3):
                        for g, f in (("grpo", gold), ("dpo", gold), ("iterdpo", stale), ("rft", stale)):
                            ev += rows(f"{g}_s{s}", f, (lambda e: e["episode_id"] != small[0]["episode_id"]) if rd == "phi" else (lambda e: True))
                (R / f"eval_k{k}_{rd}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
            bad = R / "bad.jsonl"
            bad.write_text((R / f"eval_k1_{rd}.jsonl").read_text())
            res["subset_refuses_writer_file"] = run("stalestream.dtl", "subset", "--eval", str(bad), "--out", str(R / "x.json"),
                                                    check=False).returncode != 0
            run("stalestream.dtl", "subset", "--eval", str(R / f"eval_nomem_k1_{rd}.jsonl"), "--out", str(R / f"subset_{rd}.json"))
        p = run("stalestream.dtl_report", "--runs", str(td / "runs"), "--data", str(data), "--out", str(td / "o.json"), check=False)
        res["report_rc"] = p.returncode
        if p.returncode:
            res["stderr"] = p.stderr[-1500:]
        else:
            o = json.loads((td / "o.json").read_text())
            q = o["qwen"]
            res["subset_all"] = q["subset"]["n"] == q["subset"]["of"] == 160
            g = q["arms"]["GRPO"]["primary"][0]
            u = q["arms"]["untrained"]["primary"][0]
            res["gold_writer_ok"] = g["current_em"] == 1.0 and g["superseded"] == 0.0
            res["stale_writer_ok"] = u["superseded"] == 1.0 and u["current_em"] == 0.0 and u["stale_only"] == 1.0
            res["phi_parse_control"] = (o["phi"]["diffs"]["GRPO - fit_terse (current-value EM, primary)"]["n_q"]
                                        == q["diffs"]["GRPO - fit_terse (current-value EM, primary)"]["n_q"] - 6)
    keys = ["deterministic", "episodes_300", "shape_ok", "no_fact_reused", "no_gold_in_question", "stale_sets_ok",
            "lines_dated", "subset_refuses_writer_file", "subset_all", "gold_writer_ok", "stale_writer_ok", "phi_parse_control"]
    res["pass"] = res.get("report_rc") == 0 and all(res.get(k) for k in keys)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
