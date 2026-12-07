"""CPU tests for LoCoMo (STATUS 2026-12-01 preregistration; audit 2). Run with ~/stalestream-data/cpu_venv/bin/python.

(1) build: 10 conversations, 1,986 questions with the preregistered per-category counts (1: 282, 2: 321, 3: 96,
4: 841, 5: 446); no dia_id, image, evidence, observation or summary text in any stream; category-5 option order
is deterministic for a seed. (2) The official prompts and get_cat_5_answer come from the sha-pinned gpt_utils.py.
(3) The official scorer port: gold predictions score 1.0 on categories 1, 2 and 4 (category 3 scores the first
";" sub-answer, so a full gold string can score below 1), empty predictions score 0, and "Not mentioned in the
conversation" scores 1 on category 5 rows that carry no `answer`.

  ~/stalestream-data/cpu_venv/bin/python verification/locomo_tests.py ~/stalestream-data/data/LoCoMo
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stalestream.locomo import official as prompts
from stalestream.locomo_report import official, scores


def main():
    L = Path(sys.argv[1])
    res = {}
    with tempfile.TemporaryDirectory() as td:
        outs = []
        for i in (1, 2):
            o = Path(td) / f"b{i}"
            subprocess.run([sys.executable, "-m", "stalestream.locomo", "build", "--data", str(L / "locomo10.json"),
                            "--out-dir", str(o)], cwd=REPO, check=True, capture_output=True)
            outs.append(o)
        rep = json.loads((outs[0] / "locomo_build_report.json").read_text())
        res["counts_ok"] = rep["questions"] == 1986 and rep["per_category"] == {"1": 282, "2": 321, "3": 96, "4": 841, "5": 446}
        res["deterministic"] = (outs[0] / "locomo.jsonl").read_bytes() == (outs[1] / "locomo.jsonl").read_bytes()
        s = (outs[0] / "locomo.jsonl").read_text()
        eps = [json.loads(l) for l in s.splitlines()]
        streams = json.dumps([e["sessions"] for e in eps])
        res["no_hidden_fields_in_streams"] = not any(k in streams for k in ("dia_id", "img_url", "blip_caption", "D1:"))
    qa_p, qa5_p, cat5 = prompts(L / "src" / "gpt_utils.py")
    res["prompts_loaded"] = "Short answer:" in qa_p and "Short answer:" in qa5_p and cat5("(a)", {"a": 1, "b": 2}) == 1
    evq = official(L / "src" / "evaluation.py")
    raw = json.loads((L / "locomo10.json").read_text())
    by, empty, nm = {}, [], []
    for c in raw:
        qa = c["qa"]
        g = scores(evq, {"preds": [str(q.get("answer", "Not mentioned in the conversation")) for q in qa]}, qa)
        for q, x in zip(qa, g):
            by.setdefault(q["category"], []).append(x)
        empty += scores(evq, {"preds": ["" for _ in qa]}, qa)
        n5 = [q for q in qa if q["category"] == 5 and "answer" not in q]
        nm += scores(evq, {"preds": ["Not mentioned in the conversation"] * len(n5)}, n5)
    res["gold_score_by_category"] = {c: round(sum(v) / len(v), 4) for c, v in sorted(by.items())}
    res["scorer_ok"] = (all(res["gold_score_by_category"][c] == 1.0 for c in (1, 2, 4)) and sum(empty) == 0
                        and all(x == 1.0 for x in nm))
    res["pass"] = all(res[k] for k in ("counts_ok", "deterministic", "no_hidden_fields_in_streams", "prompts_loaded", "scorer_ok"))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
