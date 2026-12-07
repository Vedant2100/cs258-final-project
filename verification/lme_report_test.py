"""CPU test for stalestream/lme_report.py on a synthetic judged file (no model numbers involved).

Builds the 500-question all-type data with lme_adapter, writes judged rows for every arm and reader call the job
produces (judge = 1 on a fixed fraction per arm: GRPO 0.6, everything else 0.3, no_memory 0.1; Phi marks 10% of
questions unparsed for GRPO), and memory files. Checks: GRPO − fit_terse is about +0.3 with a CI above 0; the floor
rule is not triggered; Phi comparisons drop the unparsed questions; the audit sheet has 60 items, 10 per type, with no
arm, reader or verdict field, and agree() reports 1.0 when the labels equal the key.

  python verification/lme_report_test.py ~/stalestream-data/data/LongMemEval
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    src = Path(sys.argv[1])
    res = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        data = td / "lme_all"
        subprocess.run([sys.executable, "-m", "stalestream.lme_adapter", "--data", str(src / "longmemeval_oracle.json"),
                        "--out-dir", str(data), "--types", "all"], cwd=REPO, check=True, capture_output=True)
        eps = [json.loads(l) for l in open(data / "lme_all_both.jsonl")]
        R = td / "runs/ext/lme_oracle"
        R.mkdir(parents=True)
        rng = random.Random(1)
        arms_k1 = ["no_memory", "prompted_1.7b", "prompted_1.7b_fit_terse", "lme_full_context"] + \
                  [f"{m}_s{s}" for m in ("grpo", "dpo", "iterdpo", "rft") for s in range(3)]
        rows = []
        for rd in ("qwen", "phi"):
            for k in (1, 2, 3):
                arms = arms_k1 if k == 1 else ["no_memory", "prompted_1.7b", "prompted_1.7b_fit_terse"]
                for arm in arms:
                    p = 0.6 if arm.startswith("grpo") else 0.1 if arm == "no_memory" else 0.3
                    for e in eps:
                        j = rng.random() < p
                        rows.append({"source": str(R / f"eval_k{k}_{rd}.jsonl"), "episode_id": e["episode_id"], "arm": arm,
                                     "pred": "x", "gold": e["hidden"]["answers"][0], "category": e["hidden"]["categories"][0],
                                     "em": j, "contain": j, "judge": j, "memory_tokens": 150,
                                     "list_parsed": not (rd == "phi" and arm.startswith("grpo") and rng.random() < 0.1)})
        (R / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        for name in ["untrained_k1", "grpo_s0"]:
            (R / f"mem_{name}.jsonl").write_text("".join(json.dumps({"episode_id": e["episode_id"], "memory": e["hidden"]["answers"][0]}) + "\n" for e in eps))
        p = subprocess.run([sys.executable, "-m", "stalestream.lme_report", "report", "--runs", str(td / "runs"), "--data", str(data),
                            "--out", str(td / "o.json")], cwd=REPO, capture_output=True, text=True)
        res["report_rc"] = p.returncode
        if p.returncode:
            res["stderr"] = p.stderr[-1500:]
        else:
            o = json.loads((td / "o.json").read_text())
            d = o["qwen"]["diffs"]["GRPO - fit_terse"]
            res["grpo_fit"] = d
            res["grpo_fit_ok"] = 0.25 < d["d"] < 0.35 and d["ci"][0] > 0
            res["floor_false"] = o["qwen"]["floor"] is False
            res["phi_drops_unparsed"] = o["phi"]["diffs"]["GRPO - fit_terse"]["n"] < 500
            res["gold_bound_full"] = all(v[0] == 1.0 for v in o["memory"]["gold_in_memory"]["grpo_s0"].values())
        subprocess.run([sys.executable, "-m", "stalestream.lme_report", "audit", "--runs", str(td / "runs"), "--data", str(data),
                        "--sheet", str(td / "sheet.jsonl"), "--key", str(td / "key.jsonl")], cwd=REPO, check=True, capture_output=True)
        sheet = [json.loads(l) for l in open(td / "sheet.jsonl")]
        key = [json.loads(l) for l in open(td / "key.jsonl")]
        res["audit_60"] = len(sheet) == 60 and all(sum(k["type"] == t for k in key) == 10 for t in {k["type"] for k in key})
        res["audit_blind"] = all(set(r) == {"item", "question", "gold_or_rubric", "answer"} for r in sheet)
        (td / "labels.jsonl").write_text("".join(json.dumps({"item": k["item"], "label": k["judge"]}) + "\n" for k in key))
        g = subprocess.run([sys.executable, "-m", "stalestream.lme_report", "agree", "--key", str(td / "key.jsonl"),
                            "--labels", str(td / "labels.jsonl")], cwd=REPO, capture_output=True, text=True, check=True)
        res["agree_full"] = json.loads(g.stdout)["agreement"] == 1.0
    res["pass"] = res.get("report_rc") == 0 and all(res.get(k) for k in ("grpo_fit_ok", "floor_false", "phi_drops_unparsed",
                                                                          "gold_bound_full", "audit_60", "audit_blind", "agree_full"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
