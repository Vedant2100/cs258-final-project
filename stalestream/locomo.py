"""LoCoMo (STATUS 2026-12-01 preregistration; eval only, existing adapters).

build: one episode per conversation of the sha-pinned locomo10.json. Sessions in order, each chunk headed by a
"[session date: <session_N_date_time>]" line, chunked at turn boundaries into about 950-char writer steps exactly
as lme_adapter.chunk_session (both speakers, names kept as the role). Only each turn's speaker and text enter the
stream; image fields, evidence ids, observation, session_summary and event_summary never do. Hidden: per question
the category, gold (answer; category 5 rows carry adversarial_answer instead, used as the "other" option as in the
official code) and, for category 5, the two options in an order drawn from random.Random(seed) per question (the
official code draws from the unseeded global random). Also writes the full-context memory (the whole stream).

read: one question per reader call, greedy, 32 new tokens (official num_tokens_request), the official prompt
`memory + "\\n\\n" + QA_PROMPT.format(q)` (QA_PROMPT_CAT_5 for category 5; category 2 gets the official date
hint), with QA_PROMPT, QA_PROMPT_CAT_5 and get_cat_5_answer taken verbatim from the sha-pinned task_eval/gpt_utils.py
@ 3eb6f2c (only those nodes are executed). Chat template, thinking off, as the other readers.

  python -m stalestream.locomo build --data locomo10.json --gpt-utils gpt_utils.py --out-dir data/locomo
  python -m stalestream.locomo read --episodes data/locomo/locomo.jsonl --gpt-utils gpt_utils.py \\
      --memories mem_a.jsonl --arms no_memory a --out eval.jsonl
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path

from .lme_adapter import chunk_session

DATA_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
GPT_UTILS_SHA = "5fc977375878199735acd28fba5ae6f4d657fa0e000c0d2918a90c07b6035793"
CAT2_HINT = " Use DATE of CONVERSATION to answer with an approximate date."
CAT5_Q = " Select the correct answer: (a) {} (b) {}. "
NOT_MENTIONED = "Not mentioned in the conversation"


def official(path: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != GPT_UTILS_SHA:
        raise SystemExit(f"{path}: sha256 differs from the pinned gpt_utils.py")
    src = raw.decode()
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in ("QA_PROMPT", "QA_PROMPT_CAT_5") for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "get_cat_5_answer")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    for line, frag in ((CAT2_HINT, "Use DATE of CONVERSATION to answer with an approximate date."),
                       (CAT5_Q, 'Select the correct answer: (a) {} (b) {}. "'), (NOT_MENTIONED, "Not mentioned in the conversation")):
        if frag not in src:
            raise SystemExit(f"official string not found in gpt_utils.py: {frag}")
    return ns["QA_PROMPT"], ns["QA_PROMPT_CAT_5"], ns["get_cat_5_answer"]


def build(a):
    raw = a.data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise SystemExit("locomo10.json sha256 differs from the pinned file")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    eps, full, rep = [], [], {"conversations": 0, "questions": 0, "per_category": {}, "writer_steps": []}
    for c in json.loads(raw):
        conv = c["conversation"]
        nums = sorted(int(k.split("_")[1]) for k in conv if k.startswith("session_") and not k.endswith("date_time"))
        sessions = []
        for n in nums:
            turns = [{"role": t["speaker"], "content": t["text"]} for t in conv[f"session_{n}"]]
            sessions += chunk_session(turns, conv[f"session_{n}_date_time"], a.chunk_chars, "both")
        qs, cats, golds, opts = [], [], [], []
        for j, q in enumerate(c["qa"]):
            cat = q["category"]
            if cat == 5:
                rng = random.Random(f"{a.seed}:{c['sample_id']}:{j}")
                other = str(q.get("answer", q.get("adversarial_answer")))
                if rng.random() < 0.5:
                    o = {"a": NOT_MENTIONED, "b": other}
                else:
                    o = {"a": other, "b": NOT_MENTIONED}
                qs.append(q["question"] + CAT5_Q.format(o["a"], o["b"]))
                golds.append(NOT_MENTIONED)
            else:
                qs.append(q["question"] + (CAT2_HINT if cat == 2 else ""))
                o = None
                golds.append(str(q["answer"]))
            cats.append(cat)
            opts.append(o)
            rep["per_category"][str(cat)] = rep["per_category"].get(str(cat), 0) + 1
        eid = f"locomo_{c['sample_id']}"
        eps.append({"episode_id": eid, "sessions": sessions, "questions": qs,
                    "hidden": {"version": "locomo", "answers": golds, "categories": cats, "cat5_options": opts}})
        full.append({"episode_id": eid, "arm": "locomo_full_context", "memory": "\n".join(l for s in sessions for l in s)})
        rep["conversations"] += 1
        rep["questions"] += len(qs)
        rep["writer_steps"].append(len(sessions))
    for name, rows in (("locomo.jsonl", eps), ("locomo_full_context_mem.jsonl", full)):
        with (a.out_dir / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    rep.update({"source_sha256": DATA_SHA, "chunk_chars": a.chunk_chars, "seed": a.seed})
    (a.out_dir / "locomo_build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


def read(a):
    qa_prompt, qa5_prompt, cat5 = official(a.gpt_utils)
    eps = {e["episode_id"]: e for e in map(json.loads, a.episodes.open())}
    mems = {}
    for p in a.memories:
        for r in map(json.loads, p.open()):
            mems.setdefault(r["arm"], {})[r["episode_id"]] = r["memory"]
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_len, seed=0)
    tok = llm.get_tokenizer()
    jobs, prompts = [], []
    for arm in a.arms:
        for eid, ep in eps.items():
            mem = "" if arm == "no_memory" else mems[arm][eid]
            for j, (q, cat) in enumerate(zip(ep["questions"], ep["hidden"]["categories"])):
                body = mem + "\n\n" + (qa5_prompt if cat == 5 else qa_prompt).format(q)
                kw = {"enable_thinking": False} if "qwen" in a.model.lower() else {}
                prompts.append(tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                                       add_generation_prompt=True, **kw))
                jobs.append((arm, eid, j))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)
    res = {}
    for (arm, eid, j), o in zip(jobs, outs):
        text = o.outputs[0].text.strip()
        opt = eps[eid]["hidden"]["cat5_options"][j]
        res.setdefault((arm, eid), {})[j] = cat5(text, opt) if opt else text
    with a.out.open("w") as f:
        for (arm, eid), d in res.items():
            h = eps[eid]["hidden"]
            f.write(json.dumps({"episode_id": eid, "arm": arm, "preds": [d[j] for j in range(len(d))],
                                "gold": h["answers"], "categories": h["categories"],
                                "memory_tokens": len(tok.encode(mems[arm][eid])) if arm != "no_memory" else 0}) + "\n")
    print(json.dumps({"arms": a.arms, "calls": len(prompts), "model": a.model}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--chunk-chars", type=int, default=950)
    b.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--episodes", type=Path, required=True)
    r.add_argument("--gpt-utils", type=Path, required=True)
    r.add_argument("--memories", type=Path, action="append", default=[])
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--model", default="Qwen/Qwen3-4B")
    r.add_argument("--gpu-mem", type=float, default=0.85)
    r.add_argument("--max-len", type=int, default=32768)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else read(a)


if __name__ == "__main__":
    main()
