"""CPU tests for b2 (STATUS 2026-12-01 b2 design).

(1) grpo.py: --budget defaults to BUDGET_TOKENS (160); the rollout's prompt budget, the stored cut and the logged
truncation measures all use args.budget, and BUDGET_TOKENS remains only as the import and the defaults. (2)
grpo_writer.sh: with BUDGET unset no budget argument is rendered; with BUDGET=512 / 1024 it renders --budget B
--loss-budget B --max-new 820 / 1640, the reward reader gets max-len 4096 and the evaluations run at B (prompt B,
cut B, cap 2B, writer max-len 6144, reader max-len 4096); any other B is refused. (3) b2_projection.py on a
synthetic probe log: proceeds at 30 s/step and stops at 300 s/step.

  python verification/b2_tests.py
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def block(env):
    lines = (REPO / "scripts/core/grpo_writer.sh").read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith('BARGS=""'))
    j = next(k for k in range(i, len(lines)) if lines[k] == "fi")
    src = "\n".join(lines[i:j + 1]) + '\necho "$BARGS|${READER_MAX_LEN:-}|${EVAL_WRITER_ARGS:-}|${EVAL_READER_ARGS:-}"'
    p = subprocess.run(["bash", "-c", src], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **env})
    return p.returncode, p.stdout.strip()


def main():
    g = (REPO / "stalestream/grpo.py").read_text()
    res = {"budget_default": '"--budget", type=int, default=BUDGET_TOKENS' in g,
           "budget_tokens_left": len(re.findall(r"BUDGET_TOKENS", g)),
           "uses_args_budget": all(x in g for x in ("budget=args.budget, mode=args.writer_mode", "truncate(rendered, args.budget)",
                                                     "truncate(clean(o.outputs[0].text), args.budget)"))}
    res["default"] = block({})
    res["b512"] = block({"BUDGET": "512"})
    res["b1024"] = block({"BUDGET": "1024"})
    res["b300_refused"] = block({"BUDGET": "300"})[0] == 2
    ok_render = (res["default"] == (0, "|||")
                 and res["b512"] == (0, "--budget 512 --loss-budget 512 --max-new 820|4096|--budget 512 --prompt-budget 512 --max-tokens 1024 --max-len 6144|--max-len 4096")
                 and res["b1024"] == (0, "--budget 1024 --loss-budget 1024 --max-new 1640|4096|--budget 1024 --prompt-budget 1024 --max-tokens 2048 --max-len 6144|--max-len 4096"))
    with tempfile.TemporaryDirectory() as td:
        rc = {}
        for t in (30, 300):
            p = Path(td) / f"l{t}.jsonl"
            p.write_text("".join(json.dumps({"t_step": t + (60 if s == 0 else 0), "mean_completion_tokens": 900}) + "\n" for s in range(5)))
            rc[t] = subprocess.run([sys.executable, str(REPO / "verification/b2_projection.py"), str(p)], capture_output=True).returncode
    res["projection_rc"] = rc
    res["pass"] = (res["budget_default"] and res["budget_tokens_left"] == 3 and res["uses_args_budget"] and ok_render
                   and res["b300_refused"] and rc == {30: 0, 300: 5})
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
