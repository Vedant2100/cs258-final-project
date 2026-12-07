"""CPU tests for stalestream.matched_pipeline (STATUS 2026-12-01: must pass before any GPU run).

1. Regex arms: the unbounded memory equals `baselines.arm_memory` (newest_wins, symbolic) on every episode.
2. LLM-pipeline path: the regex claims are re-encoded as extraction JSON; `items_from_extraction` + the unbounded
   resolution equals `extract.resolve_extracted` on the same items (rules full and newest) on every episode.
3. Round trip: full-record render → parse returns the same facts, aliases and flags on every episode, and on every
   hidden-truth fact of every episode with each of the episode's sources (the extractor's fact space).
4. With no budget limit, the full-record state resolves to the same (key, value) set as the unbounded resolution.

  python verification/matched_pipeline_test.py EPISODES MQUAKE
"""
from __future__ import annotations

import json
import sys

from stalestream import matched_pipeline as mp
from stalestream.baselines import Grammar, arm_memory
from stalestream.extract import grammar, resolve_extracted


def main():
    eps = [json.loads(l) for l in open(sys.argv[1])]
    _, label_to_rel, rel_prompt = grammar(sys.argv[2])
    g = Grammar(list(rel_prompt.values()))
    tmpl_to_label = {}
    rel_label = {v: k for k, v in label_to_rel.items()}
    for rel, t in rel_prompt.items():
        tmpl_to_label.setdefault(t, rel_label[rel])
    res = {"episodes": len(eps), "regex_unbounded_equal": 0, "llm_unbounded_equal": {"full": 0, "newest": 0},
           "round_trip_equal": 0, "full_nolimit_equal": {"full": 0, "newest": 0, "regex_symbolic": 0},
           "templates_unique": len(set(rel_prompt.values())) == len(rel_prompt), "facts": 0,
           "oracle_facts": 0, "oracle_round_trip_equal": 0}
    for ep in eps:
        sess_items = [mp.items_from_regex(s, g) for s in ep["sessions"]]
        ok = True
        for name, rules in (("newest_wins", "regex_newest"), ("symbolic", "regex_symbolic")):
            ub, _, _, _ = mp.episode_memories(sess_items, rules, g)
            ok &= ub == arm_memory(name, ep, g)
        res["regex_unbounded_equal"] += ok
        raws_by_s = []
        for f, a, x in sess_items:
            raws = [json.dumps({"type": "fact", "subject": c["subject"], "relation": tmpl_to_label[c["tmpl"]],
                                "value": c["value"], "date": c["date"], "source": c["source"]}) for c in f]
            raws += [json.dumps({"type": "alias", "alias": k, "name": v}) for k, v in a.items()]
            raws += [json.dumps({"type": "correction", "source": s}) for s in x]
            raws_by_s.append(raws)
        flat = [mp.parse_json(r) for rs in raws_by_s for r in rs]
        items = [mp.items_from_extraction(rs, label_to_rel, rel_prompt) for rs in raws_by_s]
        res["facts"] += sum(len(f) for f, _, _ in items)
        for rules in ("full", "newest"):
            ub, _, _, _ = mp.episode_memories(items, rules, g)
            res["llm_unbounded_equal"][rules] += ub == resolve_extracted(flat, label_to_rel, rel_prompt, rules)
        all_f = [c for f, _, _ in items for c in f]
        all_a = {k: v for _, a, _ in items for k, v in a.items()}
        all_x = list(dict.fromkeys(s for _, _, x in items for s in x))
        best = mp.resolve(all_f, all_a, set(all_x), "full")
        text = mp.full_render(best, all_a, all_x, "full")
        pf, pa, px = mp.parse_full(text, g)
        want = [{"subject": s, "tmpl": t, "value": c["value"], "date": c["date"], "source": c["source"]}
                for (s, t), c in best.items()]
        res["round_trip_equal"] += pf == want and pa == all_a and px == all_x
        srcs = sorted({l.split(":")[0] for sess in ep["sessions"] for l in sess if ":" in l})[:3] or ["S"]
        truth = {}
        for k, t in enumerate(t for t in ep["hidden"]["truth"].values() if t.get("prompt") and t.get("value")):
            truth[(t["subject"], t["prompt"])] = {"subject": t["subject"], "tmpl": t["prompt"], "value": t["value"],
                                                  "date": f"2020-01-{1 + k % 28:02d}", "source": srcs[k % len(srcs)]}
        tf, _, _ = mp.parse_full(mp.full_render(truth, {}, [], "newest"), g)
        res["oracle_facts"] += len(truth)
        res["oracle_round_trip_equal"] += sum(a == b for a, b in zip(tf, truth.values())) if len(tf) == len(truth) else 0
        for rules in ("full", "newest", "regex_symbolic"):
            _, full, _, _ = mp.episode_memories(items, rules, g, budget=10 ** 9)
            ff, fa, fx = mp.parse_full(full, g)
            got = {k: c["value"] for k, c in mp.resolve(ff, fa, set(fx), rules).items()}
            exp = {k: c["value"] for k, c in mp.resolve(all_f, all_a, set(all_x), rules).items()}
            res["full_nolimit_equal"][rules] += got == exp
    n = len(eps)
    res["pass"] = (res["templates_unique"] and res["oracle_round_trip_equal"] == res["oracle_facts"] and res["regex_unbounded_equal"] == n and res["round_trip_equal"] == n
                   and all(v == n for v in res["llm_unbounded_equal"].values())
                   and all(v == n for v in res["full_nolimit_equal"].values()))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
