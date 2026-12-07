"""FactConsolidation (MemoryAgentBench Conflict_Resolution) adapter: eval-only episodes in the v4 format.

Faithful protocol: the numbered fact list is split, in order, into sessions of --facts-per-session facts (12
matches the v4 mean of about 12 statements, about 950 characters, per session). One stream episode per context
is written once per arm; question episodes (8 questions each, the same sessions) reuse that memory, and the reader
answers from the final memory. Later list position wins in FC, so arrival order equals recency there.

Matched single-hop slice (b'): one episode per sh question, holding the facts that contain the question's
subject entity plus random distractor facts from the same list, in FC order, at about the v4 episode size.

Seen/unseen: a question is seen when its subject entity (sh), or its subject or any entity reachable from it
through the FC facts within --hops steps (mh, deliberately over-inclusive), equals a v4 train slot subject after
normalization. Unresolved questions count as seen.

  python -m stalestream.fc_adapter build --parquet Conflict_Resolution.parquet --mquake MQuAKE-CF-3k-v2.json \
      --train v4/train_2s.jsonl --out-dir data/fc
  python -m stalestream.fc_adapter expand --stream-mem mem_stream.jsonl --qa fc6k_sh_qa.jsonl --out mem_qa.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .reader import normalize

CONTEXTS = {"6k": ("factconsolidation_sh_6k", "factconsolidation_mh_6k"),
            "32k": ("factconsolidation_sh_32k", "factconsolidation_mh_32k")}


def parse_facts(context: str):
    return [(int(i), t) for i, t in re.findall(r"^(\d+)\. (.*)$", context, flags=re.M)]


def templates(mquake):
    prompts = sorted({r["prompt"] for c in mquake for r in c["requested_rewrite"]}, key=lambda p: (-len(p), p))
    return [(p, re.compile("^" + re.escape(p).replace(r"\{\}", "(?P<s>.+?)") + r" (?P<v>.+)\.$")) for p in prompts]


def triple(fact: str, pats):
    for p, rx in pats:
        m = rx.match(fact)
        if m:
            return p, m.group("s"), m.group("v")
    return None


def alias_table(mquake):
    out = {}
    def add(ans, al):
        keep = [a for a in al if normalize(a) not in ("", "unknown") and a != ans]
        if normalize(ans) not in ("", "unknown"):
            out.setdefault(ans, set()).update(keep)
    for c in mquake:
        add(c["answer"], c.get("answer_alias", []))
        add(c["new_answer"], c.get("new_answer_alias", []))
        for h in c.get("single_hops", []) + c.get("new_single_hops", []):
            add(h["answer"], h.get("answer_alias", []))
    return out


def find_subject(question: str, subjects):
    best = None
    for s in subjects:
        if len(s) > 2 and re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", question):
            if best is None or len(s) > len(best):
                best = s
    return best


def reachable(start, edges, hops):
    seen, frontier = {start}, {start}
    for _ in range(hops):
        frontier = {v for e in frontier for v in edges.get(e, ())} - seen
        seen |= frontier
    return seen


def chunk(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def build(a):
    import pandas as pd
    df = pd.read_parquet(a.parquet)
    rows = {r["metadata"]["source"]: r for _, r in df.iterrows()}
    mquake = json.loads(a.mquake.read_text())
    pats = templates(mquake)
    al = alias_table(mquake)
    train_subj = set()
    for l in a.train.open():
        train_subj |= {normalize(t["subject"]) for t in json.loads(l)["hidden"]["truth"].values()}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    aliases, report = {}, {}
    for size in a.sizes:
        sh_src, mh_src = CONTEXTS[size]
        ctx = rows[sh_src]["context"]
        assert ctx == rows[mh_src]["context"], "sh and mh contexts differ"
        facts = parse_facts(ctx)
        assert [i for i, _ in facts] == list(range(len(facts))), "fact numbering is not 0..n-1"
        trip = [triple(t, pats) for _, t in facts]
        assert all(trip), "unparsed fact"
        subjects = sorted({t[1] for t in trip})
        edges = {}
        for _, s, v in trip:
            edges.setdefault(s, set()).add(v)
        lines = [f"{i}. {t}" for i, t in facts]
        sessions = chunk(lines, a.facts_per_session)
        stream_id = f"fc{size}_stream"
        with (a.out_dir / f"fc{size}_stream.jsonl").open("w") as f:
            f.write(json.dumps({"episode_id": stream_id, "sessions": sessions, "questions": [],
                                "hidden": {"version": "fc", "answers": [], "categories": []}}) + "\n")
        with (a.out_dir / f"fc{size}_full_context_mem.jsonl").open("w") as f:
            pass
        full = "\n".join(lines)
        rep = {"facts": len(facts), "sessions": len(sessions), "subjects": len(subjects)}
        for kind, src in (("sh", sh_src), ("mh", mh_src)):
            qs = [str(q) for q in rows[src]["questions"]]
            golds = [str(x[0]) for x in rows[src]["answers"]]
            seen, unresolved = [], 0
            for q in qs:
                s = find_subject(q, subjects)
                if s is None:
                    unresolved += 1
                    seen.append(True)
                    continue
                ents = {s} if kind == "sh" else reachable(s, edges, a.hops)
                seen.append(any(normalize(e) in train_subj for e in ents))
            for g in golds:
                if g in al:
                    aliases[g] = sorted(al[g])
            eps = []
            for j, idx in enumerate(chunk(list(range(len(qs))), 8)):
                eps.append({"episode_id": f"fc{size}_{kind}_q{j:02d}", "sessions": sessions,
                            "questions": [qs[i] for i in idx],
                            "hidden": {"version": "fc", "answers": [golds[i] for i in idx],
                                       "categories": [f"fc_{kind}"] * len(idx),
                                       "fc_seen": [seen[i] for i in idx], "fc_qid": idx}})
            with (a.out_dir / f"fc{size}_{kind}_qa.jsonl").open("w") as f:
                for e in eps:
                    f.write(json.dumps(e) + "\n")
            with (a.out_dir / f"fc{size}_full_context_mem.jsonl").open("a") as f:
                for e in eps:
                    f.write(json.dumps({"episode_id": e["episode_id"], "arm": "fc_full_context", "memory": full}) + "\n")
            rep[kind] = {"questions": len(qs), "seen": sum(seen), "unseen": len(qs) - sum(seen),
                         "unresolved_subject": unresolved}
            if kind == "sh" and size == a.matched_size:
                rng = random.Random(a.seed)
                m_eps, sizes = [], []
                for i, q in enumerate(qs):
                    s = find_subject(q, subjects)
                    if s is None:
                        continue
                    rx = re.compile(r"(?<!\w)" + re.escape(s) + r"(?!\w)")
                    rel = [k for k, (_, t) in enumerate(facts) if rx.search(t)]
                    rest = [k for k in range(len(facts)) if k not in set(rel)]
                    n_d = max(0, a.matched_facts - len(rel))
                    pick = sorted(rel + rng.sample(rest, min(n_d, len(rest))))
                    sizes.append(len(rel))
                    m_eps.append({"episode_id": f"fc{size}_shm_q{i:03d}",
                                  "sessions": chunk([lines[k] for k in pick], a.facts_per_session),
                                  "questions": [q],
                                  "hidden": {"version": "fc", "answers": [golds[i]], "categories": ["fc_sh_matched"],
                                             "fc_seen": [seen[i]], "fc_qid": [i], "fc_relevant_facts": len(rel)}})
                with (a.out_dir / f"fc{size}_sh_matched.jsonl").open("w") as f:
                    for e in m_eps:
                        f.write(json.dumps(e) + "\n")
                with (a.out_dir / f"fc{size}_sh_matched_full_context_mem.jsonl").open("w") as f:
                    for e in m_eps:
                        f.write(json.dumps({"episode_id": e["episode_id"], "arm": "fc_full_context",
                                            "memory": "\n".join(l for s in e["sessions"] for l in s)}) + "\n")
                rep["sh_matched"] = {"episodes": len(m_eps), "relevant_facts_mean": round(sum(sizes) / len(sizes), 2),
                                     "relevant_facts_max": max(sizes),
                                     "unseen": sum(1 for e in m_eps if not e["hidden"]["fc_seen"][0])}
        report[size] = rep
    (a.out_dir / "fc_aliases.json").write_text(json.dumps(aliases, indent=0, sort_keys=True))
    (a.out_dir / "fc_build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def expand(a):
    """Copy each stream memory row to every question episode of the same stream (same sessions, same sha)."""
    from .reader import stream_sha
    mem = [json.loads(l) for l in a.stream_mem.open()]
    qa = [json.loads(l) for l in a.qa.open()]
    with a.out.open("w") as f:
        for e in qa:
            sha = stream_sha(e)
            for m in mem:
                if m.get("stream_sha") != sha:
                    raise SystemExit(f"{e['episode_id']}: stream sha differs from the written stream")
                f.write(json.dumps({**m, "episode_id": e["episode_id"]}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--parquet", type=Path, required=True)
    b.add_argument("--mquake", type=Path, required=True)
    b.add_argument("--train", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--sizes", nargs="+", default=["6k", "32k"])
    b.add_argument("--facts-per-session", type=int, default=12)
    b.add_argument("--hops", type=int, default=3)
    b.add_argument("--matched-size", default="6k")
    b.add_argument("--matched-facts", type=int, default=42, help="facts per matched episode (v4 mean: 3.5 x 12)")
    b.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("expand")
    e.add_argument("--stream-mem", type=Path, required=True)
    e.add_argument("--qa", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else expand(a)


if __name__ == "__main__":
    main()
