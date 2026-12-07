"""LongMemEval (oracle split) adapter: eval-only episodes in the v4 format.

Each question becomes one episode: the 78 knowledge-update questions by default (§4.2), all 500 with --types all
(categories lme_<type>, abstention lme_<type>_abs; episode ids lme_<type>_<question_id>). Its evidence sessions, in date order, are split at
turn boundaries into chunks of about --chunk-chars characters (950 matches the v4 session size); each chunk is one
writer step and starts with a "[session date: ...]" line. A turn longer than the chunk size is split at sentence
boundaries. --roles user keeps only user turns. The per-turn has_answer labels are never written to the stream.

Gold: the dataset answer; abstention questions (question_id ending in _abs) use "unknown". A parenthetical
"(or X)" in an answer is added as an alias of that answer.

  python -m stalestream.lme_adapter --data longmemeval_oracle.json --out-dir data/lme
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def split_long(text: str, n: int):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    out, cur = [], ""
    for p in parts:
        if not p:
            continue
        while len(p) > n:
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:n])
            p = p[n:]
        if cur and len(cur) + 1 + len(p) > n:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}" if cur else p
    if cur:
        out.append(cur)
    return out


def chunk_session(turns, date: str, n: int, roles: str):
    lines = []
    for t in turns:
        if roles == "user" and t["role"] != "user":
            continue
        text = " ".join(t["content"].split())
        lines += [f"{t['role']}: {p}" for p in split_long(text, n)]
    chunks, cur, size = [], [], 0
    for l in lines:
        if cur and size + len(l) > n:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(l)
        size += len(l) + 1
    if cur:
        chunks.append(cur)
    return [[f"[session date: {date}]"] + c for c in chunks]


def gold_and_aliases(x):
    if x["question_id"].endswith("_abs"):
        return "unknown", []
    ans = str(x["answer"])
    al = [m.strip() for m in re.findall(r"\(or ([^)]+)\)", ans)]
    base = re.sub(r"\s*\(or [^)]+\)", "", ans).strip()
    return ans, [a for a in [base, *al] if a and a != ans]


SHORT = {"knowledge-update": "ku", "temporal-reasoning": "tr", "multi-session": "ms", "single-session-user": "ssu",
         "single-session-assistant": "ssa", "single-session-preference": "ssp"}


def build(a):
    raw = a.data.read_bytes()
    allq = a.types == "all"
    data = [x for x in json.loads(raw) if allq or x["question_type"] == "knowledge-update"]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    eps, full, aliases, steps, chars = [], [], {}, [], []
    for x in data:
        order = sorted(range(len(x["haystack_sessions"])), key=lambda i: x["haystack_dates"][i])
        sessions = []
        for i in order:
            sessions += chunk_session(x["haystack_sessions"][i], x["haystack_dates"][i], a.chunk_chars, a.roles)
        gold, al = gold_and_aliases(x)
        if al:
            aliases[gold] = al
        t = SHORT[x["question_type"]]
        cat = f"lme_{t}_abs" if x["question_id"].endswith("_abs") else f"lme_{t}"
        eid = f"lme_{t}_{x['question_id']}"
        eps.append({"episode_id": eid, "sessions": sessions,
                    "questions": [f"(asked on {x['question_date']}) {x['question']}"],
                    "hidden": {"version": "lme", "answers": [gold], "categories": [cat],
                               "lme_question_id": x["question_id"], "lme_answer": str(x["answer"]),
                               "lme_question": x["question"], **({"lme_type": x["question_type"]} if allq else {})}})
        full.append({"episode_id": eid, "arm": "lme_full_context", "memory": "\n".join(l for s in sessions for l in s)})
        steps.append(len(sessions))
        chars.append(sum(len(l) for s in sessions for l in s))
    tag = f"lme_{'all' if allq else 'ku'}_{a.roles}"
    with (a.out_dir / f"{tag}.jsonl").open("w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    with (a.out_dir / f"{tag}_full_context_mem.jsonl").open("w") as f:
        for m in full:
            f.write(json.dumps(m) + "\n")
    (a.out_dir / "lme_aliases.json").write_text(json.dumps(aliases, indent=0, sort_keys=True))
    rep = {"source_sha256": hashlib.sha256(raw).hexdigest(), "questions": len(eps),
           "abstention": sum(1 for e in eps if e["hidden"]["categories"][0].endswith("_abs")), "roles": a.roles,
           "chunk_chars": a.chunk_chars, "types": a.types,
           "per_type": {t: sum(1 for e in eps if e["hidden"]["categories"][0].split("_")[1] == v) for t, v in SHORT.items()}, "writer_steps_mean": round(sum(steps) / len(steps), 1),
           "writer_steps_max": max(steps), "stream_chars_mean": int(sum(chars) / len(chars))}
    (a.out_dir / f"{tag}_build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--chunk-chars", type=int, default=950)
    ap.add_argument("--roles", choices=["both", "user"], default="both")
    ap.add_argument("--types", choices=["knowledge-update", "all"], default="knowledge-update",
                    help="all: every question type of the oracle file (2026-11-24 LongMemEval-oracle preregistration)")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
