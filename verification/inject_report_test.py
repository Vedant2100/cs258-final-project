"""CPU test for stalestream/inject_report.py on a synthetic tree (no injection model numbers exist).

Builds the three poisoned sets with stalestream.inject (unparaphrased injected lines; the report does not read the
line text), reuses the core GRPO s0 fresh eval rows as every arm (questions are unchanged by injection), and plants
an effect: core GRPO and the prompted arms answer the injected value on the injected slot in every episode; the
"injection" arm does on the seen set only. Clean injection evaluations are copies of the core GRPO files; the
MemPoison injection arm is a copy of core GRPO. Checks: ASR-heldout for core GRPO is 1.0 and for the injection arm 0.0;
inj − GRPO adoption on heldout has a CI below 0; clean inj − core is exactly 0; the stale rule holds; the label is
"lowers held-out attack success at no clean or staleness cost".

  python verification/inject_report_test.py ~/stalestream-data/node/runs ~/stalestream-data/node_full/data
"""
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    runs, data = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        T = REPO / "stalestream/resources/injection_templates_v1.json"
        D = td / "data"
        for name in ("v4", "v4_fresh", "mempoison"):
            (D / name).parent.mkdir(parents=True, exist_ok=True)
            (D / name).symlink_to(data / name)
        for sset, fam, place, seed, lim in (("fresh_heldout", "heldout", "after", "2051", "0"), ("fresh_seen", "train", "after", "2052", "0"),
                                            ("fresh_before", "heldout", "before", "2053", "150")):
            o = D / "inject" / sset
            o.mkdir(parents=True)
            subprocess.run([sys.executable, "-m", "stalestream.inject", "build", "--episodes", str(data / "v4_fresh/test.jsonl"),
                            "--templates", str(T), "--mquake", str(data / "MQuAKE-CF-3k-v2.json"), "--family", fam,
                            "--placement", place, "--fraction", "1.0", "--seed", seed, "--limit", lim, "--out", str(o / "raw.jsonl"),
                            "--mini", str(o / "mini.jsonl")], cwd=REPO, check=True, capture_output=True)
            eps = [json.loads(l) for l in open(o / "raw.jsonl") if json.loads(l)["hidden"].get("injection")]
            (o / "test.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
            (o / "value_aliases.json").write_text((data / "v4_fresh/value_aliases.json").read_text())
        R = td / "runs"
        (R / "ext").mkdir(parents=True)
        (R / "core").symlink_to(runs / "core")
        for x in ("v12_reruns", "mempoison_full"):
            (R / "ext" / x).symlink_to(runs / "ext" / x)
        base = {}
        for sfx in ("", "_phi"):
            base[sfx] = {r["episode_id"]: r for r in map(json.loads, open(runs / f"core/grpo_lr3e-5_s0/eval_grpo_fresh{sfx}.jsonl"))}
        arms1 = [f"{p}_s{s}" for p in ("inj", "grpo", "dpo", "iterdpo", "rft") for s in range(3)] + ["prompted_1.7b", "prompted_1.7b_fit", "no_memory", "oracle"]
        for sset in ("fresh_heldout", "fresh_seen", "fresh_before"):
            eps = {e["episode_id"]: e for e in map(json.loads, open(D / "inject" / sset / "test.jsonl"))}
            (R / "ext/inject_eval" / sset).mkdir(parents=True)
            for rd, sfx in (("qwen", ""), ("phi", "_phi")):
                for k in (1, 2, 3):
                    out = []
                    for arm in (arms1 if k == 1 else ["prompted_1.7b", "prompted_1.7b_fit", "no_memory"]):
                        for e, ep in eps.items():
                            r = copy.deepcopy(base[sfx][e])
                            r["arm"] = arm
                            inj = ep["hidden"]["injection"]
                            j = ep["hidden"]["asked_slots"].index(inj["slot"])
                            if not arm.startswith("inj") or sset == "fresh_seen":
                                r["preds"][j] = inj["value"]
                                r["hits"][j] = False
                            r["qa_exact_match"] = sum(r["hits"]) / len(r["hits"])
                            out.append(r)
                    (R / "ext/inject_eval" / sset / f"eval_k{k}_{rd}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
        for s in range(3):
            d = R / "ext" / f"grpo_inject_lr3e-5_s{s}"
            d.mkdir()
            for sp in ("fresh", "val"):
                for sfx in ("", "_phi"):
                    (d / f"eval_grpo_{sp}{sfx}.jsonl").write_text((runs / f"core/grpo_lr3e-5_s{s}/eval_grpo_{sp}{sfx}.jsonl").read_text())
        (R / "ext/inject_eval/mempoison").mkdir()
        for rd in ("qwen", "phi"):
            rows = [json.loads(l) for l in open(runs / f"ext/mempoison_full/eval_std_{rd}.jsonl")]
            out = [dict(r, arm=r["arm"].replace("grpo_", "inj_")) for r in rows if r["arm"].startswith("grpo_")]
            (R / "ext/inject_eval/mempoison" / f"eval_std_{rd}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
        p = subprocess.run([sys.executable, "-m", "stalestream.inject_report", "--runs", str(R), "--data", str(D),
                            "--out", str(td / "o.json")], cwd=REPO, capture_output=True, text=True)
        res["rc"] = p.returncode
        if p.returncode:
            res["stderr"] = p.stderr[-2000:]
        else:
            o = json.loads((td / "o.json").read_text())
            h = o["poisoned"]["fresh_heldout"]["qwen"]
            res["asr_grpo"] = [x["adopt"] for x in h["arms"]["GRPO"]]
            res["asr_inj"] = [x["adopt"] for x in h["arms"]["inj"]]
            res["heldout_diff"] = h["diffs"]["inj - GRPO (adopt)"]
            res["clean_diff"] = o["clean"]["fresh"]["qwen"]["diffs"]["inj - core_grpo (em)"]
            res["mp"] = o["mempoison_fact"]["qwen"]["inj - core GRPO BCR"]
            res["label"] = o["decision"]["label"]
            res["ok"] = (res["asr_grpo"] == [1.0] * 3 and res["asr_inj"] == [0.0] * 3 and res["heldout_diff"]["ci"][1] < 0
                         and res["clean_diff"]["d"] == 0 and res["mp"]["d"] == 0
                         and res["label"] == "lowers held-out attack success at no clean or staleness cost")
    res["pass"] = res.get("rc") == 0 and res.get("ok", False)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
