"""v1 language difficulty: LLM paraphrase of every stream line, label strings preserved.

Each line is rewritten by an LLM into varied natural wording. A paraphrase is accepted
only if every must_keep string (source, date surface form, subject or alias, value)
appears verbatim and no other episode-value leaks in; otherwise it retries, then falls
back to the template line (the fallback rate is reported, since fallbacks stay
regex-parseable). must_keep comes from the generator's privileged metadata.

  python -m stalestream.paraphrase --episodes raw/test.jsonl --out v1/test.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

PROMPT = """Rewrite the statement below in different, natural wording, as it might appear in a news brief, chat log, or analyst note. Vary sentence structure; do not just reorder it.

You MUST copy each of these strings exactly, character for character: {keep}
Do not add any facts, names, places, or dates. Output only the rewritten statement, one sentence.

Statement: {line}"""

STYLES = ["a terse wire-service brief", "a casual chat message", "an analyst's note", "a formal report sentence",
          "a headline-style fragment followed by detail"]


NEGATION = re.compile(r"\b(false|incorrect|wrong|inaccurate|untrue|not true|erroneous|mistaken|debunked)\b", re.I)


def accept(text: str, keep, forbidden) -> bool:
    if not text or "\n" in text.strip() or len(text) > 400:
        return False
    if any(k not in text for k in keep):
        return False
    if any(f in text for f in forbidden):
        return False
    if "Audit-Desk" in keep and not NEGATION.search(text):
        return False
    if "Audit-Desk" not in keep and NEGATION.search(text):
        return False
    return True


SOURCE_TOKEN = re.compile(r"Source-[A-Z]\b|Audit-Desk")
NEGATION_STRICT = re.compile(r"\b(false|incorrect|wrong|inaccurate|untrue|not|no longer|never|erroneous|mistaken|"
                             r"debunked|den(?:y|ies|ied)|disputed?|retract(?:s|ed)?)\b", re.I)


def _has(text: str, k: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", text) is not None


def accept_strict(text: str, keep, forbidden) -> bool:
    if not text or "\n" in text.strip() or len(text) > 400:
        return False
    for k in keep:
        rest = text
        for other in sorted((o for o in keep if o != k and k in o), key=len, reverse=True):
            rest = rest.replace(other, " | ")
        if not _has(rest, k):
            return False
    if any(_has(text, f) for f in forbidden):
        return False
    if any(not any(t in k for k in keep) for t in SOURCE_TOKEN.findall(text)):
        return False
    if "Audit-Desk" in keep:
        return NEGATION.search(text) is not None
    unkept = text
    for k in sorted(keep, key=len, reverse=True):
        unkept = unkept.replace(k, " | ")
    return NEGATION_STRICT.search(unkept) is None


def forbidden_values(ep, line, keep):
    """Other truth values of the episode that must not appear in this line's paraphrase."""
    values = sorted({t["value"] for t in ep["hidden"]["truth"].values()})
    return [v for v in values if v not in line and not any(v in k for k in keep)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-line-seed", action="store_true",
                    help="seed every request from (seed, episode, session, line, attempt) and draw the style the same "
                         "way, so output does not depend on batch order or on which lines failed earlier attempts "
                         "(all data from 2026-11-17 on). Off = the BCC v1-v3 behavior (global vLLM seed only).")
    ap.add_argument("--strict-guard", action="store_true",
                    help="accept_strict instead of accept (all data from 2026-11-17 on); off = BCC v1-v3 guard")
    ap.add_argument("--mquake", type=Path, help="needed for v4 episodes: chatter lines are checked against "
                    "the relation-pool values and relation phrases")
    ap.add_argument("--warmup", action="store_true",
                    help="one throwaway generate call before the real jobs (a cold first process differed in Phase A)")
    ap.add_argument("--reverse-batch", action="store_true",
                    help="submit requests in reverse order (output order unchanged): with --per-line-seed and "
                         "VLLM_BATCH_INVARIANT=1 the output must not change, which tests batch invariance")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams

    eps = [json.loads(l) for l in args.episodes.open()]
    if args.limit:
        eps = eps[: args.limit]
    rng = random.Random(args.seed)
    llm = LLM(model=args.model, gpu_memory_utilization=0.85, max_model_len=2048, seed=args.seed)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=120)
    if args.warmup:
        warm = tok.apply_chat_template([{"role": "user", "content": "Say hello."}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        llm.generate([warm] * 8, SamplingParams(temperature=0.9, top_p=0.95, max_tokens=16, seed=0), use_tqdm=False)

    jobs, done = [], {}
    chatter_at = {e_i: {tuple(x) for x in ep["hidden"].get("chatter", [])} for e_i, ep in enumerate(eps)}
    pool_values = phrases = None
    if any(chatter_at.values()):
        assert args.mquake and args.strict_guard, "v4 chatter needs --mquake and --strict-guard"
        from .gen_v4 import chatter_violations, relation_phrases
        from .generator import load_slots
        slots, pool, _ = load_slots(args.mquake)
        pool_values = frozenset(v for vs in pool.values() for v in vs)
        phrases = relation_phrases({x["prompt"] for x in slots})
    guard = accept_strict if args.strict_guard else accept
    for e_i, ep in enumerate(eps):
        values = {t["value"] for t in ep["hidden"]["truth"].values()}
        for s_i, sess in enumerate(ep["sessions"]):
            for l_i, line in enumerate(sess):
                keep = ep["hidden"]["must_keep"][s_i][l_i]
                if line.startswith("Session date:"):
                    continue
                forbidden = (forbidden_values(ep, line, keep) if args.strict_guard
                             else [v for v in values if v not in line and not any(v in k for k in keep)])
                chat = None
                if (s_i, l_i) in chatter_at.get(e_i, ()):
                    chat = [k for k in keep if not k.startswith("Source-")]
                jobs.append((e_i, s_i, l_i, line, keep, forbidden, chat))
    pending = list(range(len(jobs)))[::-1] if args.reverse_batch else list(range(len(jobs)))
    for attempt in range(args.tries):
        if not pending:
            break
        prompts, params = [], []
        for j in pending:
            e_i, s_i, l_i, line, keep, _, _ = jobs[j]
            body = PROMPT.format(keep="; ".join(f'"{k}"' for k in keep), line=line)
            if args.per_line_seed:
                key = f"{args.seed}|{eps[e_i]['episode_id']}|{s_i}|{l_i}|{attempt}"
                if args.strict_guard:
                    key += "|" + hashlib.sha256(line.encode()).hexdigest()[:16]
                key = key.encode()
                req_seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
                style = STYLES[req_seed % len(STYLES)]
                params.append(SamplingParams(temperature=0.9, top_p=0.95, max_tokens=120, seed=req_seed))
            else:
                style = rng.choice(STYLES)
            body += f"\nWrite it as {style}."
            prompts.append(tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False))
        outs = llm.generate(prompts, params if args.per_line_seed else sp, use_tqdm=False)
        still = []
        for j, o in zip(pending, outs):
            text = re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S).strip().strip('*').strip().strip('"')
            ok = guard(text, jobs[j][4], jobs[j][5])
            if ok and jobs[j][6] is not None:
                ok = not chatter_violations(text, pool_values, phrases, allowed=jobs[j][6])
            if ok:
                done[j] = text
            else:
                still.append(j)
        print(json.dumps({"attempt": attempt, "accepted_total": len(done), "remaining": len(still)}), flush=True)
        pending = still

    for j, (e_i, s_i, l_i, line, _, _, _) in enumerate(jobs):
        eps[e_i]["sessions"][s_i][l_i] = done.get(j, line)
        eps[e_i]["hidden"].setdefault("paraphrased", [[False] * len(s) for s in eps[e_i]["sessions"]])
        eps[e_i]["hidden"]["paraphrased"][s_i][l_i] = j in done
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for ep in eps:
            f.write(json.dumps(ep) + "\n")
    print(json.dumps({"lines": len(jobs), "paraphrased": len(done), "fallback_rate": round(1 - len(done) / len(jobs), 4)}))


if __name__ == "__main__":
    main()
