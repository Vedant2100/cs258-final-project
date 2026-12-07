"""State-matched pipeline memories (STATUS 2026-12-01 preregistration; CPU only).

The §2.2 pipelines resolve one claim list for the whole episode and cut only the final render to 160 tokens. Here
the same extracted items are resolved session by session with a carried state of at most 160 tokens:

- unbounded: the original resolution over every item of the episode (parity with the original memory files).
- full: the state is text with `Unreliable source: S.` lines, `X is also called Y.` lines and one line per fact
  (the unchanged fact sentence plus `(date D, source S)`); after each session it is parsed back, merged with the
  session's items, resolved with the unchanged rules, rendered and head-truncated to 160 tokens.
- plain: the state is the unchanged final render (fact sentences only); a new claim for the same
  (subject, relation) replaces a carried one; within a session the original rules apply.

Rules per arm family, as in the originals: extract_rules* (`extract.resolve_extracted`, rules "full"): aliases,
flagged-source exclusion, latest date; newest_wins_*_ctx (rules "newest"): latest date only; regex newest_wins
(`baselines.resolve` without exclusion): aliases and latest date; regex symbolic: aliases, exclusion, latest date.

  python -m stalestream.matched_pipeline --episodes EP --mquake MQ --dump DUMP --rules full \
      --arm extract_rules_32b_ctx --out-dir DIR
  python -m stalestream.matched_pipeline --episodes EP --mquake MQ --regex symbolic --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from .baselines import BUDGET_TOKENS, Grammar, n_tokens, norm_date, parse_stream, render, truncate
from .extract import grammar, parse_json
from .reader import stream_sha

FACT_RE = re.compile(r"^(.*) \(date (\d{4}-\d{2}-\d{2}), source (.+)\)\.$")
FLAG_RE = re.compile(r"^Unreliable source: (.+)\.$")
ALIAS_RE = re.compile(r"^(.+) is also called (.+)\.$")
RULES = {"full": (True, True), "newest": (False, False), "regex_newest": (True, False), "regex_symbolic": (True, True)}


def items_from_extraction(raws, label_to_rel, rel_prompt):
    """Extraction JSON of one session's lines → (facts, aliases, flagged), validated as in resolve_extracted."""
    facts, aliases, flagged = [], {}, []
    for raw in raws:
        it = parse_json(raw)
        if not isinstance(it, dict):
            continue
        t = it.get("type")
        if t == "alias" and it.get("alias") and it.get("name"):
            aliases[str(it["alias"]).strip()] = str(it["name"]).strip()
        elif t == "correction" and it.get("source"):
            flagged.append(str(it["source"]).strip())
        elif t == "fact" and all(it.get(k) for k in ("subject", "relation", "value", "date", "source")):
            rel = label_to_rel.get(str(it["relation"]).strip())
            if rel is None:
                continue
            try:
                date = norm_date(str(it["date"]))
            except (ValueError, KeyError):
                continue
            facts.append({"subject": str(it["subject"]).strip(), "tmpl": rel_prompt[rel],
                          "value": str(it["value"]).strip(), "date": date, "source": str(it["source"]).strip()})
    return facts, aliases, flagged


def items_from_regex(sess, g):
    claims, aliases, flagged = parse_stream({"sessions": [sess]}, g)
    return ([{"subject": c["subject"], "tmpl": c["prompt"], "value": c["value"], "date": c["date"],
              "source": c["source"]} for c in claims], dict(aliases), sorted(flagged))


def resolve(facts, aliases, flagged, rules):
    use_alias, exclude = RULES[rules]
    best = {}
    for c in facts:
        if exclude and c["source"] in flagged:
            continue
        subj = aliases.get(c["subject"], c["subject"]) if use_alias else c["subject"]
        key = (subj, c["tmpl"])
        if key not in best or (c["date"] is not None and (best[key]["date"] is None or c["date"] > best[key]["date"])):
            best[key] = c
    return best


def plain_render(best):
    return render([(t, s, c["value"]) for (s, t), c in best.items()])


def full_render(best, aliases, flagged, rules):
    use_alias, exclude = RULES[rules]
    lines = [f"Unreliable source: {s}." for s in flagged] if exclude else []
    lines += [f"{a} is also called {n}." for a, n in aliases.items()] if use_alias else []
    for (s, t), c in best.items():
        lines.append(render([(t, s, c["value"])])[:-1] + f" (date {c['date']}, source {c['source']}).")
    return "\n".join(lines)


def parse_full(text, g):
    facts, aliases, flagged = [], {}, []
    for line in text.split("\n"):
        m = FACT_RE.match(line)
        if m:
            p = g.parse(m.group(1))
            if p:
                facts.append({"subject": p[0], "tmpl": p[1], "value": p[2], "date": m.group(2), "source": m.group(3)})
            continue
        m = FLAG_RE.match(line)
        if m:
            flagged.append(m.group(1))
            continue
        m = ALIAS_RE.match(line)
        if m:
            aliases[m.group(1)] = m.group(2)
    return facts, aliases, flagged


def parse_plain(text, g):
    out = []
    for line in text.split("\n"):
        p = g.parse(line[:-1]) if line.endswith(".") else None
        if p:
            out.append({"subject": p[0], "tmpl": p[1], "value": p[2], "date": None, "source": None})
    return out


def episode_memories(sessions_items, rules, g, budget=BUDGET_TOKENS):
    """sessions_items: per session (facts, aliases, flagged). Returns unbounded, full and plain memories + stats."""
    all_f, all_a, all_x = [], {}, []
    for f, a, x in sessions_items:
        all_f += f
        all_a.update(a)
        all_x += [s for s in x if s not in all_x]
    unbounded = truncate(plain_render(resolve(all_f, all_a, set(all_x), rules)), budget)
    full_state, plain_state, stats = "", "", {"full_pre_cut": [], "plain_pre_cut": []}
    for f, a, x in sessions_items:
        cf, ca, cx = parse_full(full_state, g)
        ca.update(a)
        cx += [s for s in x if s not in cx]
        text = full_render(resolve(cf + f, ca, set(cx), rules), ca, cx, rules)
        stats["full_pre_cut"].append(n_tokens(text))
        full_state = truncate(text, budget)
        carried = {(c["subject"], c["tmpl"]): c for c in parse_plain(plain_state, g)}
        carried.update(resolve(f, a, set(x), rules))
        text = plain_render(carried)
        stats["plain_pre_cut"].append(n_tokens(text))
        plain_state = truncate(text, budget)
    return unbounded, full_state, plain_state, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--mquake", type=Path, required=True)
    ap.add_argument("--dump", type=Path, help="extract.py --dump file (LLM pipelines)")
    ap.add_argument("--rules", choices=["full", "newest"], help="resolution rules of the LLM pipeline arm")
    ap.add_argument("--arm", help="original arm name, e.g. extract_rules_32b_ctx")
    ap.add_argument("--regex", choices=["newest_wins", "symbolic"], help="regex rule arm instead of a dump")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    eps = [json.loads(l) for l in a.episodes.open()]
    _, label_to_rel, rel_prompt = grammar(a.mquake)
    g = Grammar(list(rel_prompt.values()))
    per_ep = []
    if a.regex:
        arm, rules = a.regex, f"regex_{'newest' if a.regex == 'newest_wins' else 'symbolic'}"
        for ep in eps:
            per_ep.append([items_from_regex(s, g) for s in ep["sessions"]])
    else:
        arm, rules = a.arm, a.rules
        raws = defaultdict(lambda: defaultdict(list))
        for r in map(json.loads, a.dump.open()):
            raws[r["episode_id"]][r["line"][0]].append((r["line"][1], r["raw"]))
        for ep in eps:
            per_ep.append([items_from_extraction([t for _, t in sorted(raws[ep["episode_id"]][s])], label_to_rel,
                                                 rel_prompt) for s in range(len(ep["sessions"]))])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    outs = {v: (a.out_dir / f"{arm}_{v}.jsonl").open("w") for v in ("unbounded", "matched", "matched_plain")}
    st = a.out_dir / f"{arm}_state_stats.jsonl"
    with st.open("w") as fs:
        for ep, items in zip(eps, per_ep):
            ub, full, plain, stats = episode_memories(items, rules, g)
            for v, mem in (("unbounded", ub), ("matched", full), ("matched_plain", plain)):
                outs[v].write(json.dumps({"episode_id": ep["episode_id"], "arm": f"{arm}_{v}", "memory": mem,
                                          "stream_sha": stream_sha(ep)}) + "\n")
            fs.write(json.dumps({"episode_id": ep["episode_id"], **stats}) + "\n")
    for f in outs.values():
        f.close()
    print(json.dumps({"arm": arm, "rules": rules, "episodes": len(eps), "out_dir": str(a.out_dir)}))


if __name__ == "__main__":
    main()
