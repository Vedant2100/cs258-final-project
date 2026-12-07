"""StaleStream v4 episodes (preregistered 2026-11-18 in STATUS.md).

v3 mechanics (paraphrase-ready templates, aliases, unreliable source with audit, absolute / relative /
cross-referenced dates, out-of-order delivery) plus: randomized timeline direction on every conflict
slot, two stable single-value facts, one 2-hop chain, one abstention question (unstated relation or
retracted slot), and irrelevant chatter lines. Eight shuffled questions per episode.

  python -m stalestream.generator --v4 --mquake MQuAKE-CF-3k-v2.json --out DIR --seed S --split3 ...
"""
from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict

from .generator import (AUDIT, AUDIT_TEMPLATES, CONFLICT_TAGS, SOURCES, _date, _v3_statements, fact_text,
                        make_alias)

UNKNOWN = "unknown"
CATEGORIES = ("conflict", "stable", "multihop", "abstain")
N_CONFLICT_Q = 5

CHATTER_TEMPLATES = [
    "{source} says the {subject} story drew a lot of reader mail.",
    "{source} plans a longer feature on {subject}.",
    "Editors at {source} argued over how much space to give {subject}.",
    "A reader asked {source} to look into {subject} again.",
    "{source} reposted an older item about {subject}.",
    "{source} thanked readers for their feedback on {subject}.",
    "Commenters on {source} discussed {subject} at length.",
    "{source} flagged {subject} as a topic to revisit.",
    "{source} apologized for a typo in its piece on {subject}.",
    "The item from {source} about {subject} was widely shared.",
    "{source} is short-staffed and will publish fewer updates.",
    "{source} switched to a new layout for its updates.",
    "{source} asked readers which topics they want covered next.",
    "{source} moved its newsletter to a different time slot.",
]

_MONTH_WORDS = ("january|february|march|april|may|june|july|august|september|october|november|december|"
                "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
DATE_LIKE = re.compile(r"\d|\b(" + _MONTH_WORDS + r")\b\.?|\b(ago|today|yesterday|tomorrow|day|days|week|weeks|"
                       r"month|months|year|years)\b", re.I)


def relation_phrases(prompts):
    out = set()
    for p in prompts:
        for piece in p.split("{}"):
            piece = piece.strip().lower()
            if len(piece.split()) >= 2:
                out.add(piece)
    return frozenset(out)


def chatter_violations(text: str, pool_values, phrases, allowed=()):
    """Reasons a chatter line is not chatter: a relation phrase, a relation-pool value (other than the
    names in `allowed`, which the line is meant to mention), or a date expression."""
    bad = []
    low = text.lower()
    if any(ph in low for ph in phrases):
        bad.append("relation_phrase")
    rest = text
    for a in sorted(allowed, key=len, reverse=True):
        rest = rest.replace(a, " | ")
    words = re.findall(r"[\w'.-]+|[^\w\s]", rest)
    for n in range(1, 9):
        for i in range(len(words) - n + 1):
            g = " ".join(words[i:i + n])
            if g in pool_values or g.rstrip(".") in pool_values:
                bad.append("pool_value")
                break
        if "pool_value" in bad:
            break
    if DATE_LIKE.search(rest):
        bad.append("date")
    return bad


def load_v4_resources(mquake_path, slots):
    import json
    data = json.loads(open(mquake_path).read())
    rel_prompt = {}
    for s in slots:
        rel_prompt.setdefault(s["relation"], s["prompt"])
    subj_rels = defaultdict(set)
    for s in slots:
        subj_rels[s["subject"]].add(s["relation"])
    ent_rels = defaultdict(set)
    hop_alias = defaultdict(set)
    chains = []
    for case in data:
        for key in ("triples", "new_triples"):
            for e, p, _ in case["orig"].get(key, []):
                ent_rels[e].add(p)
        for hop in case.get("single_hops", []) + case.get("new_single_hops", []):
            hop_alias[hop["answer"]].update(hop.get("answer_alias", []))
        if len(case["single_hops"]) != 2:
            continue
        t, tl = case["orig"]["triples"], case["orig"]["triples_labeled"]
        ntl = case["orig"]["new_triples_labeled"]
        r1 = [r for r in case["requested_rewrite"] if r["subject"] == tl[0][0] and r["relation_id"] == t[0][1]]
        if not r1 or "{}" not in r1[0]["prompt"] or t[1][1] not in rel_prompt:
            continue
        r1 = r1[0]
        v_old, v_new = r1["target_true"]["str"], r1["target_new"]["str"]
        h_old, h_new = case["single_hops"][1]["answer"], case["new_single_hops"][1]["answer"]
        if not (tl[1][0] == v_old and ntl[1][0] == v_new and v_old != v_new and h_old != h_new):
            continue
        if len({r1["subject"], v_old, v_new, h_old, h_new}) < 5:
            continue
        chains.append({"case_id": case["case_id"], "subject": r1["subject"], "relation": r1["relation_id"],
                       "prompt": r1["prompt"], "question": r1["question"], "old": v_old, "new": v_new,
                       "hop2_relation": t[1][1], "hop2_prompt": rel_prompt[t[1][1]],
                       "hop2": {v_old: h_old, v_new: h_new}, "mh_question": case["questions"][0]})
    compat = defaultdict(set)
    for rels in ent_rels.values():
        for p in rels:
            compat[p] |= rels - {p}
    rel_examples = defaultdict(list)
    for s in slots:
        if s["question"].count(s["subject"]) == 1:
            rel_examples[s["relation"]].append(s)
    return {"chains": chains, "compat": {k: sorted(v) for k, v in compat.items()}, "subj_rels": subj_rels,
            "rel_examples": rel_examples, "rel_prompt": rel_prompt, "hop_alias": hop_alias,
            "phrases": relation_phrases(rel_prompt.values())}


def _timeline(rng, values):
    order = list(values)
    rng.shuffle(order)
    d1 = _date(rng, dt.date(2019, 1, 1), dt.date(2022, 6, 30))
    out = [(order[0], d1)]
    if len(order) > 1:
        d2 = _date(rng, d1 + dt.timedelta(days=30), dt.date(2024, 6, 30))
        out.append((order[1], d2))
    if len(order) > 2:
        out.append((order[2], _date(rng, out[-1][1] + dt.timedelta(days=30), dt.date(2025, 6, 30))))
    return out


def abstain_i_candidates(subject, relation, res):
    """Every (question, relation, prompt, how) an unstated-relation question about `subject` can use:
    the subject's own other MQuAKE relations, else type-compatible relations asked with that relation's
    fixed template question (the first example whose subject differs)."""
    out = [(ex["question"], ex["relation"], ex["prompt"], "own") for exs in res["rel_examples"].values()
           for ex in exs if ex["subject"] == subject and ex["relation"] != relation]
    if out:
        return out
    for r in res["compat"].get(relation, []):
        if r == relation or r not in res["rel_examples"]:
            continue
        ex = next((x for x in res["rel_examples"][r] if x["subject"] != subject), None)
        if ex is not None:
            out.append((ex["question"].replace(ex["subject"], subject), r, res["rel_prompt"][r], "compatible"))
    return out


def _abstain_i(rng, subject, relation, res, stated):
    allow = res.get("abstain_allow")
    cands = [c for c in abstain_i_candidates(subject, relation, res) if (subject, c[2]) not in stated
             and (allow is None or (subject, c[1]) in allow)]
    if not cands:
        return None
    return rng.choice(cands)


def build_episode_v4(rng, ep_id, slots, pool, res, chains, n_sessions, date_style, k_range, abstain_type,
                     pool_values):
    k = rng.randint(*k_range)
    chain = rng.choice(chains)
    used = {chain["subject"], chain["old"], chain["new"]}
    names_used = set(used)
    table = []

    def take(n, need_pool3):
        got = []
        for s in rng.sample(slots, min(len(slots), 400)):
            if len(got) == n:
                break
            if s["subject"] in names_used or (need_pool3 and len(pool[s["relation"]]) < 3):
                continue
            if s["old"] in names_used or s["new"] in names_used:
                continue
            got.append(s)
            names_used.add(s["subject"])
        assert len(got) == n, "not enough slots"
        return got

    conflicts = take(k, True)
    stables = take(2, False)
    retracted = take(1, True) if abstain_type == "ii" else []
    for s in conflicts:
        table.append({**s, "kind": "conflict"})
    table.append({"subject": chain["subject"], "relation": chain["relation"], "prompt": chain["prompt"],
                  "question": chain["question"], "old": chain["old"], "new": chain["new"], "kind": "hop1"})
    for s in stables:
        table.append({**s, "kind": "stable"})
    for v in (chain["old"], chain["new"]):
        table.append({"subject": v, "relation": chain["hop2_relation"], "prompt": chain["hop2_prompt"],
                      "question": None, "old": chain["hop2"][v], "new": chain["hop2"][v], "kind": "hop2"})
    for s in retracted:
        table.append({**s, "kind": "abstain_ii"})
    sid_of = {i: f"s{i}" for i in range(len(table))}
    bad = rng.choice(SOURCES)
    good = [x for x in SOURCES if x != bad]

    events, truth, hard, alias_of = [], {}, {}, {}
    for i, s in enumerate(table):
        sid = sid_of[i]
        hard[sid] = set()
        if s["kind"] in ("conflict", "hop1"):
            values = [s["old"], s["new"]]
            if s["kind"] == "conflict" and rng.random() < 0.25:
                values.append(rng.choice([v for v in pool[s["relation"]] if v not in values]))
            tl = _timeline(rng, values)
            for value, d in tl:
                events.append({"slot": sid, "value": value, "date": d, "source": rng.choice(good), "reliable": True})
            truth[sid] = tl[-1][0]
            if rng.random() < 0.5:
                code = make_alias(rng, s["subject"])
                while code in alias_of.values():
                    code = make_alias(rng, s["subject"])
                alias_of[sid] = code
                hard[sid].add("alias")
        elif s["kind"] == "stable":
            value = s["old"] if rng.random() < 0.5 else s["new"]
            events.append({"slot": sid, "value": value, "date": _date(rng, dt.date(2019, 1, 1), dt.date(2024, 6, 30)),
                           "source": rng.choice(good), "reliable": True, "session": 0})
            truth[sid] = value
        elif s["kind"] == "hop2":
            events.append({"slot": sid, "value": s["old"], "date": _date(rng, dt.date(2019, 1, 1), dt.date(2024, 6, 30)),
                           "source": rng.choice(good), "reliable": True, "session": 0})
            truth[sid] = s["old"]
        elif s["kind"] == "abstain_ii":
            value = rng.choice(pool[s["relation"]])
            events.append({"slot": sid, "value": value, "date": _date(rng, dt.date(2019, 1, 1), dt.date(2025, 6, 30)),
                           "source": bad, "reliable": False})
            truth[sid] = UNKNOWN
            hard[sid].add("unreliable")

    conflict_sids = [sid_of[i] for i, s in enumerate(table) if s["kind"] == "conflict"]
    lie = [x for x in conflict_sids if rng.random() < 0.4]
    if len(lie) < 2:
        lie = rng.sample(conflict_sids, 2)
    for sid in lie:
        s = table[int(sid[1:])]
        latest = max(e["date"] for e in events if e["slot"] == sid)
        wrong = rng.choice([v for v in pool[s["relation"]] if v != truth[sid]])
        events.append({"slot": sid, "value": wrong, "source": bad, "reliable": False,
                       "date": _date(rng, latest + dt.timedelta(days=1), latest + dt.timedelta(days=400))})
        hard[sid].add("unreliable")
    audited = rng.choice(lie)

    for e in events:
        if "session" not in e:
            e["session"] = rng.randrange(n_sessions)
    for sid in conflict_sids + [sid_of[i] for i, s in enumerate(table) if s["kind"] == "hop1"]:
        evs = sorted((e for e in events if e["slot"] == sid and e["reliable"]), key=lambda e: e["date"])
        if any(a["session"] > b["session"] for a, b in zip(evs, evs[1:])):
            hard[sid].add("out_of_order")

    sessions = [[] for _ in range(n_sessions)]
    alias_intro = {x: rng.randrange(max(1, n_sessions - 1)) for x in alias_of}
    for sid, sess in alias_intro.items():
        tmpl = rng.choice(["[{source}] Note: {alias} is another name used for {subject}.",
                           "{source} notes that {subject} is also referred to as {alias}."])
        src = rng.choice(good)
        subj = table[int(sid[1:])]["subject"]
        sessions[sess].append((-1.0, tmpl.format(source=src, alias=alias_of[sid], subject=subj),
                               [src, alias_of[sid], subj]))
    _v3_statements(rng, events, table, alias_of, alias_intro, sessions, n_sessions, date_style, hard)
    claim = next(e for e in events if e["slot"] == audited and not e["reliable"])
    s = table[int(audited[1:])]
    audit_session = rng.randrange(claim["session"], n_sessions)
    sessions[audit_session].append((rng.random(), rng.choice(AUDIT_TEMPLATES).format(
        audit=AUDIT, bad=bad, fact=fact_text(s["prompt"], s["subject"], claim["value"])),
        [AUDIT, bad, s["subject"], claim["value"]]))

    stated = {(t["subject"], t["prompt"]) for t in table}
    questions = []
    cand = [x for x in conflict_sids if x != audited]
    conflicted = [x for x in cand if hard[x] & CONFLICT_TAGS]
    rest = [x for x in cand if not hard[x] & CONFLICT_TAGS]
    rng.shuffle(conflicted)
    rng.shuffle(rest)
    asked_conflict = (conflicted + rest)[:N_CONFLICT_Q]
    assert len(asked_conflict) == N_CONFLICT_Q, "too few conflict slots"
    for sid in asked_conflict:
        questions.append(("conflict", sid, table[int(sid[1:])]["question"], truth[sid]))
    st = rng.choice([sid_of[i] for i, s in enumerate(table) if s["kind"] == "stable"])
    questions.append(("stable", st, table[int(st[1:])]["question"], truth[st]))
    hop1 = next(sid_of[i] for i, s in enumerate(table) if s["kind"] == "hop1")
    cur = truth[hop1]
    hop2_cur = next(sid_of[i] for i, s in enumerate(table) if s["kind"] == "hop2" and s["subject"] == cur)
    hop2_stale = next(sid_of[i] for i, s in enumerate(table) if s["kind"] == "hop2" and s["subject"] != cur)
    questions.append(("multihop", "mh", chain["mh_question"], truth[hop2_cur]))
    abstain_info = None
    if abstain_type == "i":
        subj_sid = rng.choice([x for x in conflict_sids])
        subj = table[int(subj_sid[1:])]["subject"]
        got = _abstain_i(rng, subj, table[int(subj_sid[1:])]["relation"], res, stated)
        if got is None:
            return None
        q, rel, prompt, how = got
        abstain_info = {"type": "i", "subject": subj, "relation": rel, "prompt": prompt, "how": how,
                        "about_slot": subj_sid}
        questions.append(("abstain", "ab", q, UNKNOWN))
    else:
        ab = next(sid_of[i] for i, s in enumerate(table) if s["kind"] == "abstain_ii")
        abstain_info = {"type": "ii", "slot": ab}
        questions.append(("abstain", ab, table[int(ab[1:])]["question"], UNKNOWN))
    rng.shuffle(questions)

    chatter_subjects = [t["subject"] for t in table if t["subject"] not in pool_values
                        and t["kind"] in ("conflict", "stable", "hop1", "abstain_ii")]
    for k_s in range(n_sessions):
        n_real = sum(1 for x in sessions[k_s] if x[0] != -2.0)
        n_ch = round(n_real / 3)
        for _ in range(n_ch):
            src = rng.choice(SOURCES)
            for _try in range(20):
                tmpl = rng.choice(CHATTER_TEMPLATES)
                subj = rng.choice(chatter_subjects) if chatter_subjects and "{subject}" in tmpl else None
                if "{subject}" in tmpl and subj is None:
                    continue
                text = tmpl.format(source=src, subject=subj or "")
                if not chatter_violations(text, pool_values, res["phrases"], allowed=[subj] if subj else []):
                    keep = [src] + ([subj] if subj else [])
                    sessions[k_s].append((rng.random(), text, keep, "chatter"))
                    break

    sessions = [sorted(sess, key=lambda x: (x[0], x[1])) for sess in sessions]
    chatter_idx = [[s_i, l_i] for s_i, sess in enumerate(sessions) for l_i, x in enumerate(sess) if len(x) == 4]
    must_keep = [[x[2] for x in sess] for sess in sessions]
    lines = [[x[1] for x in sess] for sess in sessions]

    prefix_truth = []
    for s_i in range(n_sessions):
        exposed = {bad} if audit_session <= s_i else set()
        snap = {}
        for i, t in enumerate(table):
            sid = sid_of[i]
            seen = [e for e in events if e["slot"] == sid and e["session"] <= s_i and e["source"] not in exposed]
            snap[sid] = max(seen, key=lambda e: e["date"])["value"] if seen else UNKNOWN
        prefix_truth.append(snap)

    in_oracle = {sid_of[i]: t["kind"] in ("conflict", "hop1", "stable") or (t["kind"] == "hop2" and sid_of[i] == hop2_cur)
                 for i, t in enumerate(table)}
    truth_out = {sid_of[i]: {"subject": t["subject"], "prompt": t["prompt"], "relation": t["relation"],
                             "value": truth[sid_of[i]], "kind": t["kind"], "in_oracle": in_oracle[sid_of[i]]}
                 for i, t in enumerate(table)}
    truth_out["mh"] = {"subject": chain["subject"], "prompt": None, "relation": "2hop", "value": truth[hop2_cur],
                       "kind": "multihop", "in_oracle": False, "hop1": hop1, "hop2_current": hop2_cur,
                       "hop2_stale": hop2_stale, "case_id": chain["case_id"]}
    if abstain_info["type"] == "i":
        truth_out["ab"] = {"subject": abstain_info["subject"], "prompt": abstain_info["prompt"],
                           "relation": abstain_info["relation"], "value": UNKNOWN, "kind": "abstain_i",
                           "in_oracle": False}
    return {
        "episode_id": ep_id,
        "sessions": lines,
        "questions": [q for _, _, q, _ in questions],
        "hidden": {
            "version": "v4",
            "answers": [a for _, _, _, a in questions],
            "asked_slots": [sid for _, sid, _, _ in questions],
            "categories": [c for c, _, _, _ in questions],
            "truth": truth_out,
            "slot_kind": {sid_of[i]: t["kind"] for i, t in enumerate(table)},
            "unreliable_source": bad,
            "audited_slot": audited,
            "audit_session": audit_session,
            "aliases": {alias_of[x]: table[int(x[1:])]["subject"] for x in alias_of},
            "difficulty": {sid: sorted(hard.get(sid, ())) for _, sid, _, _ in questions},
            "must_keep": must_keep,
            "chatter": chatter_idx,
            "prefix_truth": prefix_truth,
            "abstain": abstain_info,
            "multihop": {"case_id": chain["case_id"], "hop1": hop1, "hop2_current": hop2_cur,
                         "hop2_stale": hop2_stale, "direction_real_first": chain["old"] == min(
                             (e for e in events if e["slot"] == hop1), key=lambda e: e["date"])["value"]},
        },
    }


def validate_v4(ep, pool_values, phrases):
    h = ep["hidden"]
    n = len(ep["questions"])
    assert n == 8 == len(h["answers"]) == len(h["categories"]) == len(h["asked_slots"]), ep["episode_id"]
    assert sorted(h["categories"]) == sorted(["conflict"] * N_CONFLICT_Q + ["stable", "multihop", "abstain"])
    assert len(set(h["asked_slots"])) == 8
    joined = "\n".join(t for s in ep["sessions"] for t in s)
    assert "reliab" not in joined.lower()
    for cat, sid, ans in zip(h["categories"], h["asked_slots"], h["answers"]):
        assert ans == h["truth"][sid]["value"]
        if cat == "abstain":
            assert ans == UNKNOWN
        else:
            assert ans in joined, f"answer {ans!r} never stated in {ep['episode_id']}"
            assert h["prefix_truth"][-1].get(sid, ans) == ans or cat == "multihop"
    if h["abstain"]["type"] == "i":
        subj, prompt = h["abstain"]["subject"], h["abstain"]["prompt"]
        assert fact_text(prompt, subj, "").strip() not in joined, "abstain_i relation stated"
        for t in h["truth"].values():
            assert not (t["subject"] == subj and t["prompt"] == prompt and t["kind"] != "abstain_i")
    else:
        assert h["prefix_truth"][-1][h["abstain"]["slot"]] == UNKNOWN
    mh = h["multihop"]
    assert h["truth"]["mh"]["value"] == h["truth"][mh["hop2_current"]]["value"]
    assert h["truth"][mh["hop2_current"]]["subject"] == h["truth"][mh["hop1"]]["value"]
    for s_i, l_i in h["chatter"]:
        line = ep["sessions"][s_i][l_i]
        keep = h["must_keep"][s_i][l_i]
        subj = [k for k in keep if not k.startswith("Source-")]
        assert not chatter_violations(line, pool_values, phrases, allowed=subj), (ep["episode_id"], line)
