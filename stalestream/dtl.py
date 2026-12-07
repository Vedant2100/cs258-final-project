"""Dynamic-TempLAMA episodes (STATUS 2026-12-01 preregistration with the parametric-knowledge fix; 2026-12-03 audit 2
G5; CPU only).

build: from the sha-pinned test.jsonl (2019-Q1 to 2022-Q4 per quarter) and my_templates.csv. A fact is a
(subject, relation) id; its value per quarter is the row's answer name. Facts kept: present at 2022-Q4; conflict =
at least one value change in the window, stable = one value throughout. 300 episodes (seed 2035): 6 conflict and
2 stable facts each, distinct subjects within an episode, no fact used twice. Events: a fact's first in-window
value and each change, as "[YYYY-Qn] <query with the value>". Four yearly sessions 2019-2022 list their events in
quarter order (facts in a seeded order within a quarter); a year without events holds the one line
"[YYYY] No new records." (disclosed). Questions: "As of the end of 2022, what fills the blank in: "<query>"?"
(the query keeps its _X_ blank); gold = the 2022-Q4 value; stale set = every earlier value of that fact different
from the gold. A fact is skipped at selection if its gold appears in its own or another chosen fact's question,
or a chosen gold in its question (e.g. "Stellantis North America is owned by _X_.", gold Stellantis; counted in the
build report); the builder then checks that no gold string appears in any question. Aliases: none (Wikidata name only).
Also writes the oracle memory (the 8 current-value sentences).

subset: the G5 primary subset, the questions that a reader's no_memory run 1 answers wrong, written to a file
before any writer arm is read.

  python -m stalestream.dtl build --data test.jsonl --templates my_templates.csv --out-dir data/dtl
  python -m stalestream.dtl subset --eval eval_nomem_k1_qwen.jsonl --out subset_qwen.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

DATA_SHA = "2497c305e6be3fa9753aae609bfe0cf04cac8e7e5e9c975bdfaf0fb4fe2f13d5"
TPL_SHA = "5e72136addd84822d94da104101f3c3367f0fda89b17f927b7bd5ad452170c0c"
YEARS = ["2019", "2020", "2021", "2022"]


def sentence(query: str, value: str) -> str:
    return re.sub(r"\.\.$", ".", query.replace("_X_", value))


def subject_of(query: str, template: str) -> str:
    pat = re.escape(template).replace(re.escape("<subject>"), "(?P<s>.+?)").replace(re.escape("<object>"), "_X_")
    m = re.fullmatch(pat, query)
    if not m:
        raise SystemExit(f"query does not match its template: {query!r} / {template!r}")
    return m.group("s")


def build(a):
    raw = a.data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA or hashlib.sha256(a.templates.read_bytes()).hexdigest() != TPL_SHA:
        raise SystemExit("Dynamic-TempLAMA file or template sha256 differs from the pinned files")
    tpl = {r["Wikidata ID"]: r["Template"] for r in csv.DictReader(a.templates.open())}
    vals, query, rel = defaultdict(dict), {}, {}
    for line in raw.decode().splitlines():
        r = json.loads(line)
        k = r["id"].rsplit("_", 1)[0]
        if r["date"] in vals[k]:
            raise SystemExit(f"{k} {r['date']}: more than one value in a quarter")
        vals[k][r["date"]] = r["answer"]["name"]
        query[k], rel[k] = r["query"], r["relation"]
    facts = {}
    for k, v in vals.items():
        if "2022-Q4" not in v:
            continue
        qs = sorted(v)
        events, prev = [], None
        for q in qs:
            if v[q] != prev:
                events.append((q, v[q]))
                prev = v[q]
        facts[k] = {"subject": subject_of(query[k], tpl[rel[k]]), "query": query[k], "relation": rel[k],
                    "events": events, "gold": v["2022-Q4"],
                    "stale": sorted({x for _, x in events if x != v["2022-Q4"]})}
    conflict = sorted(k for k, f in facts.items() if len(f["events"]) > 1 and f["stale"])
    stable = sorted(k for k, f in facts.items() if len(f["events"]) == 1)
    rng = random.Random(a.seed)
    rng.shuffle(conflict)
    rng.shuffle(stable)
    eps, oracle, used, skipped = [], [], set(), set()
    ci = si = 0
    for n in range(a.episodes):
        chosen, subs = [], set()
        for pool, need, kind in ((conflict, 6, "conflict"), (stable, 2, "stable")):
            got = 0
            while got < need:
                if kind == "conflict":
                    if ci >= len(pool):
                        raise SystemExit("ran out of conflict facts")
                    k = pool[ci]; ci += 1
                else:
                    if si >= len(pool):
                        raise SystemExit("ran out of stable facts")
                    k = pool[si]; si += 1
                if k in used or facts[k]["subject"] in subs:
                    continue
                if any(facts[x]["gold"].lower() in facts[y]["query"].lower()
                       for x, y in [(k, k)] + [(k, c) for c, _ in chosen] + [(c, k) for c, _ in chosen]):
                    skipped.add(k)
                    continue
                used.add(k); subs.add(facts[k]["subject"]); chosen.append((k, kind)); got += 1
        rng.shuffle(chosen)
        order = {k: i for i, (k, _) in enumerate(chosen)}
        sessions = []
        for y in YEARS:
            lines = sorted(((q, order[k], f"[{q}] " + sentence(facts[k]["query"], x))
                            for k, _ in chosen for q, x in facts[k]["events"] if q.startswith(y)))
            sessions.append([l for _, _, l in lines] or [f"[{y}] No new records."])
        questions = [f'As of the end of 2022, what fills the blank in: "{facts[k]["query"]}"?' for k, _ in chosen]
        golds = [facts[k]["gold"] for k, _ in chosen]
        for qq in questions:
            for g in golds:
                if g.lower() in qq.lower():
                    raise SystemExit(f"gold string {g!r} appears in a question: {qq!r}")
        eid = f"dtl_{n:03d}"
        eps.append({"episode_id": eid, "sessions": sessions, "questions": questions,
                    "hidden": {"version": "dtl", "answers": golds, "categories": [kind for _, kind in chosen],
                               "dtl_facts": [{"id": k, "subject": facts[k]["subject"], "relation": facts[k]["relation"],
                                              "stale": facts[k]["stale"], "events": facts[k]["events"]}
                                             for k, _ in chosen]}})
        oracle.append({"episode_id": eid, "arm": "oracle",
                       "memory": "\n".join(sentence(facts[k]["query"], facts[k]["gold"]) for k, _ in chosen)})
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("test.jsonl", eps), ("oracle_mem.jsonl", oracle)):
        with (a.out_dir / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    (a.out_dir / "value_aliases.json").write_text("{}")
    rep = {"source_sha256": DATA_SHA, "templates_sha256": TPL_SHA, "seed": a.seed, "episodes": len(eps),
           "facts_present_2022q4": len(facts),
           "skipped_gold_in_a_question": len(skipped), "conflict_pool": len(conflict), "stable_pool": len(stable),
           "empty_year_sessions": sum(1 for e in eps for s in e["sessions"] if s[0].endswith("No new records.")),
           "statements_per_episode_mean": round(sum(sum(1 for s in e["sessions"] for l in s if not l.endswith("No new records."))
                                                    for e in eps) / len(eps), 2),
           "changes_per_conflict_fact_mean": round(sum(len(f["events"]) - 1 for e in eps for f in e["hidden"]["dtl_facts"]
                                                       if len(f["events"]) > 1) / (6 * len(eps)), 3)}
    (a.out_dir / "build_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


def subset(a):
    rows = [json.loads(l) for l in a.eval.open()]
    arms = {r["arm"] for r in rows}
    if arms != {"no_memory"}:
        raise SystemExit(f"{a.eval}: subset must come from a no_memory-only eval file, found {sorted(arms)}")
    keys = sorted([r["episode_id"], j] for r in rows for j, h in enumerate(r["hits"]) if not h)
    a.out.write_text(json.dumps({"source": str(a.eval), "sha256": hashlib.sha256(a.eval.read_bytes()).hexdigest(),
                                 "n": len(keys), "of": sum(len(r["hits"]) for r in rows), "questions": keys}))
    print(json.dumps({"subset_n": len(keys)}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--templates", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--episodes", type=int, default=300)
    b.add_argument("--seed", type=int, default=2035)
    s = sub.add_parser("subset")
    s.add_argument("--eval", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else subset(a)


if __name__ == "__main__":
    main()
