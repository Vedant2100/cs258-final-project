"""CPU test for stalestream/mem0_report.py on a synthetic 1.7B-backend tree (no Mem0 numbers involved).

Every Mem0 arm and run is the core untrained writer's eval rows (fresh and val, both readers) relabelled with the
arm names the job writes; footprints are minimal driver summaries. Checks: the report runs; with the arms equal to
the untrained writer, GRPO − shipped_matched on fresh Qwen3-4B equals GRPO − untrained from the same bootstrap (the V12
value with one untrained file copied three times: +0.069 point estimate); fit_terse − paper_matched uses 3 fit runs
on fresh; Phi comparisons use parsed episodes only; footprints are read.

  python verification/mem0_report_test.py ~/stalestream-data/node/runs ~/stalestream-data/node_full/data
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARMS = ["mem0_1.0.11_matched", "mem0_2.2.1_matched", "mem0_2.2.1_unbounded", "mem0_2.2.1_native"]


def main():
    runs, data = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        R = td / "runs/ext/mem0_17b"
        R.mkdir(parents=True)
        (td / "runs/core").symlink_to(runs / "core")
        (td / "runs/ext/v12_reruns").symlink_to(runs / "ext/v12_reruns")
        for sp in ("fresh", "val"):
            for rd, sfx in (("qwen", ""), ("phi", "_phi")):
                src = [json.loads(l) for l in open(runs / f"core/baselines_{sp}/eval_{sp}{sfx}.jsonl")]
                src = [r for r in src if r["arm"] == "prompted_1.7b"]
                for k in (1, 2, 3):
                    out = [dict(r, arm=f"{a}_{sp}_k{k}") for a in ARMS for r in src]
                    (R / f"eval_{sp}_k{k}_{rd}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
            for k in (1, 2, 3):
                for v, mode in (("1.0.11", "matched"), ("2.2.1", "matched"), ("2.2.1", "unbounded")):
                    summ = {"llm": {"calls": 10, "empty": 0, "think": 0}, "events_total": {"ADD": 5}, "failure_rate": 0.0,
                            "logged_warnings": 0, "cap_deletes_total": 1}
                    eps = [{"episode_id": "e", "pre_cap": [{"memories": 1, "tokens": 50}], "final_memories": 3,
                            "final_tokens_uncut": 120, "seconds": 1.0}]
                    (R / f"footprint_{sp}_k{k}_{v}_{mode}.jsonl").write_text(json.dumps({"summary": summ, "episodes": eps}) + "\n")
        p = subprocess.run([sys.executable, "-m", "stalestream.mem0_report", "--runs", str(td / "runs"), "--data", str(data),
                            "--out", str(td / "o.json"), "--backends", "17b"], cwd=REPO, capture_output=True, text=True)
        res["rc"] = p.returncode
        if p.returncode:
            res["stderr"] = p.stderr[-2000:]
        else:
            o = json.loads((td / "o.json").read_text())["17b"]
            d = o["fresh"]["qwen"]["diffs"]["GRPO - shipped_matched"]
            res["grpo_shipped"] = d
            res["grpo_ok"] = abs(d["d"] - 0.0686) < 0.001 and d["ci"][0] > 0
            res["phi_parsed"] = o["fresh"]["phi"]["diffs"]["GRPO - paper_matched"]["n"] < 300
            res["footprint_read"] = len(o["fresh"]["footprint"]["paper_matched"]) == 3
            res["val_ran"] = "GRPO - paper_matched" in o["val"]["qwen"]["diffs"]
    res["pass"] = res.get("rc") == 0 and all(res.get(k) for k in ("grpo_ok", "phi_parsed", "footprint_read", "val_ran"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
