"""LongMemEval knowledge-update judge: the official LongMemEval answer-check prompts, local judge model.

The prompts are copied verbatim from LongMemEval src/evaluation/evaluate_qa.py (get_anscheck_prompt, task
knowledge-update, and the abstention prompt for question_id ending in _abs). Judge prompts copied verbatim from
LongMemEval src/evaluation/evaluate_qa.py (MIT License, Copyright the LongMemEval authors;
github.com/xiaowu0162/LongMemEval at commit 9e0b455f4ef0e2ab8f2e582289761153549043fc). The judge sees the question, the
dataset answer (or, for abstention, its explanation) and the reader's answer only, never the memory. Greedy
decoding, a yes/no verdict per reader answer. Also writes the secondary metrics: two-way normalized containment.

  python -m stalestream.lme_judge --episodes lme_ku_both.jsonl --evals eval_a.jsonl eval_b.jsonl --out judged.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .reader import normalize

KU = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the response "
      "contains the correct answer. Otherwise, answer no. If the response contains some previous information along "
      "with an updated answer, the response should be considered as correct as long as the updated answer is the "
      "required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? "
      "Answer yes or no only.")
ABS = ("I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if "
       "the model correctly identifies the question as unanswerable. The model could say that the information is "
       "incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\n"
       "Explanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? "
       "Answer yes or no only.")


OFFICIAL_SHA = "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"


def official_anscheck(path: Path):
    """get_anscheck_prompt taken verbatim from the pinned official evaluate_qa.py: the file's sha256 is checked and
    only that function's source is executed (the rest of the file imports the OpenAI client)."""
    import ast
    import hashlib
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != OFFICIAL_SHA:
        raise SystemExit(f"{path}: sha256 differs from the pinned evaluate_qa.py")
    src = raw.decode()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "get_anscheck_prompt")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns["get_anscheck_prompt"]


def prompt_for(h, pred: str, official=None) -> str:
    abstain = h["lme_question_id"].endswith("_abs")
    if official is not None and "lme_type" in h:
        return official(h["lme_type"], h["lme_question"], h["lme_answer"], pred, abstention=abstain)
    return (ABS if abstain else KU).format(h["lme_question"], h["lme_answer"], pred)


def contains(pred: str, gold: str, aliases) -> bool:
    p = normalize(pred)
    if not p:
        return False
    for g in [gold, *aliases.get(gold, [])]:
        g = normalize(g)
        if g and (_within(g, p) or _within(p, g)):
            return True
    return False


def _within(a: str, b: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", b) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--evals", type=Path, nargs="+", required=True)
    ap.add_argument("--aliases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--official", type=Path, default=None,
                    help="pinned LongMemEval src/evaluate_qa.py; required for all-type episodes (lme_type set)")
    args = ap.parse_args()
    official = official_anscheck(args.official) if args.official else None
    eps = {e["episode_id"]: e for e in map(json.loads, args.episodes.open())}
    if official is None and any("lme_type" in e["hidden"] for e in eps.values()):
        raise SystemExit("all-type episodes need --official (the per-type templates)")
    aliases = json.loads(args.aliases.read_text())
    rows = []
    for p in args.evals:
        for r in map(json.loads, p.open()):
            h = eps[r["episode_id"]]["hidden"]
            assert r["gold"] == h["answers"], r["episode_id"]
            rows.append({"source": str(p), "episode_id": r["episode_id"], "arm": r["arm"], "pred": r["preds"][0],
                         "gold": h["answers"][0], "category": h["categories"][0], "em": bool(r["hits"][0]),
                         "list_parsed": r.get("list_parsed", True),
                         "contain": contains(r["preds"][0], h["answers"][0], aliases),
                         "memory_tokens": r.get("memory_tokens")})
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_len, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt_for(eps[x["episode_id"]]["hidden"], x["pred"], official)}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for x in rows]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
    with args.out.open("w") as f:
        for x, o in zip(rows, outs):
            v = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S).strip().lower()
            x["judge_raw"] = v
            x["judge"] = v.startswith("yes")
            f.write(json.dumps(x) + "\n")
    summ = {}
    for x in rows:
        s = summ.setdefault((x["source"], x["arm"]), [0, 0, 0, 0])
        s[0] += 1; s[1] += x["judge"]; s[2] += x["em"]; s[3] += x["contain"]
    for (src, arm), (n, j, e, c) in summ.items():
        print(json.dumps({"source": Path(src).name, "arm": arm, "n": n, "judge": round(j / n, 4),
                          "em": round(e / n, 4), "contain": round(c / n, 4)}))
    unparsed = sum(1 for x in rows if not x["judge_raw"].startswith(("yes", "no")))
    print(json.dumps({"judged": len(rows), "unparsed_verdicts": unparsed, "judge": args.model}))


if __name__ == "__main__":
    main()
