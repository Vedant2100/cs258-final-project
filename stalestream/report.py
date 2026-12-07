"""Recompute aggregate metrics from raw eval files (CPU only, read-only).

Per arm (one eval_*.jsonl per seed): per-seed and seed-mean EM, per-tag EM, memory length and
fraction at the token budget, a reader-independent fact check, and paired bootstraps of the
seed-mean per-episode EM against a reference arm.

Fact check (does not use the reader): for each asked slot, a memory line that mentions the
subject (canonical name or any stream alias) is looked for. correct = such a line contains the
gold current value (or a value alias); stale = it instead holds another value the stream gave for
that subject (superseded or from the unreliable source); other = subject present, neither; missing =
no line mentions the subject. This separates "memory holds the right fact" from "reader got it".

  python -m stalestream.report --episodes $D/test.jsonl --aliases $D/value_aliases.json \
      --arm hdr=$R1/eval_s0_test.jsonl,$R1/eval_s1_test.jsonl --arm ctx=... --ref hdr
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics as st
from pathlib import Path

TAGS = ["plain", "alias", "out_of_order", "unreliable", "relative_date", "xref_date"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def contains(line: str, phrase: str) -> bool:
    p = norm(phrase)
    return bool(p) and re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", line) is not None


def fact_check(ep, memory, val_aliases):
    h = ep["hidden"]
    names = {}
    for a, canon in h["aliases"].items():
        names.setdefault(canon, [canon]).append(a)
    lines = [norm(l) for l in memory.splitlines() if l.strip()]
    out = []
    for slot, gold in zip(h["asked_slots"], h["answers"]):
        subj = h["truth"][slot]["subject"]
        golds = [gold] + val_aliases.get(gold, [])
        subj_names = names.get(subj, [subj])
        subj_lines = [l for l in lines if any(contains(l, n) for n in subj_names)]
        others = {k[3] for sess in h["must_keep"] for k in sess
                  if len(k) == 4 and k[2] in subj_names and k[3] not in golds}
        if not subj_lines:
            out.append("missing")
        elif any(contains(l, g) for l in subj_lines for g in golds):
            out.append("correct")
        elif any(contains(l, v) for l in subj_lines for v in others):
            out.append("stale")
        else:
            out.append("other")
    return out


def tags_of(ep, slot):
    return ep["hidden"]["difficulty"].get(slot) or ["plain"]


def bootstrap(diffs, n=10000, seed=0):
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(diffs) / k, means[int(0.025 * n)], means[int(0.975 * n)]


def bootstrap2(arm, ref, n=10000, seed=0):
    """Two-level paired bootstrap: resample episodes AND seeds (with replacement) on both sides.
    `arm`, `ref`: per-seed lists of per-episode EM, episodes aligned. The episode-only bootstrap
    treats the seeds as fixed, so its CI omits training-seed variance; this one does not. With 3
    seeds the seed level is coarse, so report both."""
    rng = random.Random(seed)
    k = len(arm[0])
    out = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        sa = [arm[rng.randrange(len(arm))] for _ in arm]
        sr = [ref[rng.randrange(len(ref))] for _ in ref]
        out.append(sum(sum(s[i] for s in sa) / len(sa) - sum(s[i] for s in sr) / len(sr) for i in idx) / k)
    out.sort()
    point = sum(sum(s[i] for s in arm) / len(arm) - sum(s[i] for s in ref) / len(ref) for i in range(k)) / k
    return point, out[int(0.025 * n)], out[int(0.975 * n)]


def load_arm(paths, eps):
    seeds = []
    for p in paths:
        p, _, arm = p.partition("@")
        all_rows = list(map(json.loads, open(p)))
        found = sorted({r["arm"] for r in all_rows})
        if not arm and len(found) > 1:
            raise SystemExit(f"{p}: holds arms {found}; name one with {p}@<arm>")
        rows = {}
        for r in all_rows:
            if arm and r["arm"] != arm:
                continue
            if r["episode_id"] in rows:
                raise SystemExit(f"{p}: duplicate row for {r['episode_id']} ({r['arm']})")
            if r["episode_id"] in eps and r.get("gold") is not None and r["gold"] != eps[r["episode_id"]]["hidden"]["answers"]:
                raise SystemExit(f"{p}: {r['episode_id']} gold answers differ from --episodes (wrong split?)")
            rows[r["episode_id"]] = r
        missing = set(eps) - set(rows)
        assert not missing, f"{p}: {len(missing)} episodes missing"
        seeds.append(rows)
    return seeds


def ratio_ci(pairs_by_episode, n=2000, seed=0):
    num = sum(a for a, _ in pairs_by_episode)
    den = sum(b for _, b in pairs_by_episode)
    if not den:
        return None
    rng = random.Random(seed)
    k = len(pairs_by_episode)
    draws = []
    for _ in range(n):
        smp = [pairs_by_episode[rng.randrange(k)] for _ in range(k)]
        d = sum(b for _, b in smp)
        if d:
            draws.append(sum(a for a, _ in smp) / d)
    draws.sort()
    return [round(num / den, 4), round(draws[int(0.025 * len(draws))], 4), round(draws[int(0.975 * len(draws)) - 1], 4)]


def v4_block(seeds, eps, val_aliases, budget, knows, pool_values):
    from .diagnostics import episode_diagnostics
    ids = list(eps)
    cats = {}
    for s in seeds:
        for i in ids:
            for c, hit in zip(eps[i]["hidden"]["categories"], s[i]["hits"]):
                cats.setdefault(c, []).append(hit)
    ab_lit = ab_emp = ab_n = 0
    for s in seeds:
        for i in ids:
            for c, hit, e in zip(eps[i]["hidden"]["categories"], s[i]["hits"],
                                 s[i].get("empty_answer") or [False] * len(s[i]["hits"])):
                if c == "abstain":
                    ab_n += 1
                    ab_lit += hit and not e
                    ab_emp += hit and e
    out = {"abstain_correct_split": {"literal_unknown": round(ab_lit / max(1, ab_n), 4),
                                     "empty_slot": round(ab_emp / max(1, ab_n), 4)},
           "em_by_category": {c: round(st.mean(v), 4) for c, v in sorted(cats.items())},
           "n_by_category_per_seed": {c: len(v) // len(seeds) for c, v in sorted(cats.items())}}
    if knows:
        split = {}
        for s in seeds:
            for i in ids:
                for c, hit, k in zip(eps[i]["hidden"]["categories"], s[i]["hits"], knows[i]):
                    split.setdefault(c, {True: [], False: []})[bool(k)].append(hit)
        out["em_by_category_and_knowledge"] = {
            c: {"knows": round(st.mean(v[True]), 4) if v[True] else None, "n_knows": len(v[True]) // len(seeds),
                "not_known": round(st.mean(v[False]), 4) if v[False] else None, "n_not": len(v[False]) // len(seeds)}
            for c, v in sorted(split.items())}
    per_metric = {}
    for i in ids:
        agg = {}
        for s in seeds:
            for k, (a, b) in episode_diagnostics(eps[i], s[i], val_aliases, pool_values, budget).items():
                x = agg.get(k, (0, 0))
                agg[k] = (x[0] + a, x[1] + b)
        for k, v in agg.items():
            per_metric.setdefault(k, []).append(v)
    out["diagnostics"] = {k: ratio_ci(v) for k, v in sorted(per_metric.items())}
    out["diagnostics_note"] = "string-match lower bounds; ratio of sums over episodes x seeds, episode-bootstrap 95% CI"
    return out


def parse_failure_rate(seeds, ids):
    rows = [s[i] for s in seeds for i in ids]
    if not rows or "list_parsed" not in rows[0]:
        return None
    return round(sum(not r["list_parsed"] for r in rows) / len(rows), 4)


def summarize(name, seeds, eps, val_aliases, budget, knows=None, pool_values=None):
    ids = list(eps)
    em = [st.mean(s[i]["qa_exact_match"] for i in ids) for s in seeds]
    pfr = parse_failure_rate(seeds, ids)
    if any(e["hidden"].get("version") == "v4" for e in eps.values()):
        return {"arm": name, "seeds": len(seeds), "em_per_seed": [round(x, 4) for x in em],
                "em_mean": round(st.mean(em), 4), "em_sd": round(st.stdev(em), 4) if len(em) > 1 else None,
                "list_parse_failure_rate": pfr, **v4_block(seeds, eps, val_aliases, budget, knows, pool_values)}
    by_knows = None
    if knows:
        split = {True: [], False: []}
        for s in seeds:
            for i in ids:
                for hit, k in zip(s[i]["hits"], knows[i]):
                    split[bool(k)].append(hit)
        by_knows = {"knows_stale": round(st.mean(split[True]), 4), "n_knows": len(split[True]) // len(seeds),
                    "not_known": round(st.mean(split[False]), 4), "n_not": len(split[False]) // len(seeds)}
    tag_hits = {t: [] for t in TAGS}
    facts = {"correct": 0, "stale": 0, "other": 0, "missing": 0}
    tag_fact = {t: [] for t in TAGS}
    toks = []
    for s in seeds:
        for i in ids:
            r, ep = s[i], eps[i]
            fc = fact_check(ep, r["memory"], val_aliases)
            toks.append(r["memory_tokens"])
            for slot, hit, f in zip(ep["hidden"]["asked_slots"], r["hits"], fc):
                facts[f] += 1
                for t in tags_of(ep, slot):
                    tag_hits[t].append(hit)
                    tag_fact[t].append(f == "correct")
    nf = sum(facts.values())
    return {"arm": name, "seeds": len(seeds), "em_per_seed": [round(x, 4) for x in em],
            "em_mean": round(st.mean(em), 4), "em_sd": round(st.stdev(em), 4) if len(em) > 1 else None,
            "list_parse_failure_rate": pfr,
            "em_by_tag": {t: round(st.mean(v), 4) for t, v in tag_hits.items() if v},
            "fact": {k: round(v / nf, 4) for k, v in facts.items()},
            "fact_correct_by_tag": {t: round(st.mean(v), 4) for t, v in tag_fact.items() if v},
            "memory_tokens_mean": round(st.mean(toks), 1),
            "frac_at_budget": round(sum(t >= budget for t in toks) / len(toks), 4),
            **({"em_by_knowledge": by_knows} if by_knows else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--aliases", type=Path, required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=path1[@arm],path2[@arm],... (one file per seed; @arm filters multi-arm files)")
    ap.add_argument("--ref", help="arm name for paired bootstraps")
    ap.add_argument("--budget", type=int, default=160)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--knows", type=Path, help="probe_knowledge.py output: adds EM split by parametric knowledge")
    ap.add_argument("--mquake", type=Path, help="v4: relation-pool values for the hallucination diagnostic")
    args = ap.parse_args()
    eps = {e["episode_id"]: e for e in map(json.loads, args.episodes.open())}
    val_aliases = json.loads(args.aliases.read_text())
    knows = None
    if args.knows:
        knows = {}
        for r in map(json.loads, args.knows.open()):
            knows.setdefault(r["episode_id"], []).append(r["knows_real"])
    arms = {}
    for spec in args.arm:
        name, paths = spec.split("=", 1)
        arms[name] = load_arm(paths.split(","), eps)
    pool_values = None
    if args.mquake:
        from .generator import load_slots
        _, pool, _ = load_slots(args.mquake)
        pool_values = frozenset(norm(v) for vs in pool.values() for v in vs)
    report = [summarize(n, s, eps, val_aliases, args.budget, knows, pool_values) for n, s in arms.items()]
    if args.ref:
        ids = list(eps)
        ref = [st.mean(s[i]["qa_exact_match"] for s in arms[args.ref]) for i in ids]
        for rep in report:
            if rep["arm"] == args.ref:
                continue
            seeds = arms[rep["arm"]]
            mean_ep = [st.mean(s[i]["qa_exact_match"] for s in seeds) for i in ids]
            d, lo, hi = bootstrap([a - b for a, b in zip(mean_ep, ref)])
            per_seed = lambda arm_seeds: [[s[i]["qa_exact_match"] for i in ids] for s in arm_seeds]
            d2, lo2, hi2 = bootstrap2(per_seed(seeds), per_seed(arms[args.ref]))
            rep[f"vs_{args.ref}"] = {"seed_mean": [round(d, 4), round(lo, 4), round(hi, 4)],
                                    "seed_and_episode": [round(d2, 4), round(lo2, 4), round(hi2, 4)],
                                    "per_seed": [[round(x, 4) for x in bootstrap([s[i]["qa_exact_match"] - r for i, r in zip(ids, ref)])]
                                                 for s in seeds]}
    for rep in report:
        print(json.dumps(rep))
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in report))


if __name__ == "__main__":
    main()
