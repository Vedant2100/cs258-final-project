"""CPU tests for the LongMemEval-oracle all-type item (STATUS 2026-11-24 preregistration; audit 2).

(1) lme_adapter with the default type rebuilds the §4.2 knowledge-update files byte for byte. (2) --types all gives
500 questions with the preregistered per-type counts and 30 abstention questions, and the has_answer field never
enters a stream. Questions whose text contains their gold string are counted only (a dataset property, e.g. a choice
between two named options). (3) The judge's prompts come from the sha-pinned official get_anscheck_prompt and equal
the §4.2 KU and abstention templates; single-session-user, -assistant and multi-session share one official
template, so there are 4 distinct templates for the 6 types; an all-type file without --official is refused.

  python verification/lme_oracle_tests.py ~/stalestream-data/data/LongMemEval ~/stalestream-data/node_full/data/lme
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stalestream.lme_judge import ABS, KU, official_anscheck, prompt_for

COUNTS = {"knowledge-update": 78, "temporal-reasoning": 133, "multi-session": 133, "single-session-user": 70,
          "single-session-assistant": 56, "single-session-preference": 30}


def main():
    src, ku_dir = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for args, out in (([], td / "ku"), (["--types", "all"], td / "all")):
            subprocess.run([sys.executable, "-m", "stalestream.lme_adapter", "--data", str(src / "longmemeval_oracle.json"),
                            "--out-dir", str(out), *args], cwd=REPO, check=True, capture_output=True)
        res["ku_identical"] = all((td / "ku" / f).read_bytes() == (ku_dir / f).read_bytes()
                                  for f in ("lme_ku_both.jsonl", "lme_ku_both_full_context_mem.jsonl", "lme_aliases.json"))
        rep = json.loads((td / "all" / "lme_all_both_build_report.json").read_text())
        res["all_counts_ok"] = rep["questions"] == 500 and rep["per_type"] == COUNTS and rep["abstention"] == 30
        eps = [json.loads(l) for l in open(td / "all" / "lme_all_both.jsonl")]

        res["no_has_answer_field_in_streams"] = all("has_answer" not in json.dumps(e["sessions"]) for e in eps)
        res["gold_not_in_question"] = sum(1 for e in eps if e["hidden"]["answers"][0] != "unknown" and
                                          e["hidden"]["answers"][0].lower() in e["questions"][0].lower())
        off = official_anscheck(src / "src" / "evaluate_qa.py")
        res["ku_template_verbatim"] = off("knowledge-update", "Q", "A", "R") == KU.format("Q", "A", "R")
        res["abs_template_verbatim"] = off("multi-session", "Q", "A", "R", abstention=True) == ABS.format("Q", "A", "R")
        heads = {t: off(t, "Q", "A", "R") for t in COUNTS}
        res["templates_per_type"] = len(set(heads.values()))
        res["prompt_for_uses_type"] = all(prompt_for(e["hidden"], "R", off) == off(e["hidden"]["lme_type"],
                                          e["hidden"]["lme_question"], e["hidden"]["lme_answer"], "R",
                                          abstention=e["hidden"]["lme_question_id"].endswith("_abs")) for e in eps)
        p = subprocess.run([sys.executable, "-m", "stalestream.lme_judge", "--episodes", str(td / "all" / "lme_all_both.jsonl"),
                            "--evals", str(td / "all" / "lme_all_both_full_context_mem.jsonl"), "--aliases",
                            str(td / "all" / "lme_aliases.json"), "--out", str(td / "j.jsonl")], cwd=REPO,
                           capture_output=True, text=True)
        res["refuses_without_official"] = p.returncode != 0 and "need --official" in p.stderr
    ok = (res["ku_identical"] and res["all_counts_ok"] and res["no_has_answer_field_in_streams"]
          and res["ku_template_verbatim"] and res["abs_template_verbatim"] and res["templates_per_type"] == 4
          and res["prompt_for_uses_type"] and res["refuses_without_official"])
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
