"""Re-derive every v4 gold answer from the RAW stream text (not from hidden.must_keep).

Statements are parsed with the public relation grammar; absolute, relative ("N days ago", "N weeks ago",
"earlier today") and cross-referenced dates ("N days after Source-X's report on Y") are resolved from the
text; alias lines map names; audit lines expose sources. Hidden metadata is used only to know WHICH
(subject, relation) each question asks about.

  python -m stalestream.labels_v4 --mquake MQuAKE.json EPISODES.jsonl [...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .baselines import Grammar, norm_date
from .gen_v4 import CHATTER_TEMPLATES, UNKNOWN

SRC = r"(Source-[A-Z])"
STMT = [re.compile(rf"^\[{SRC}, as of (.+?)\] (.+)\.$"),
        re.compile(rf"^{SRC} reports \(as of (.+?)\): (.+)\.$"),
        re.compile(rf"^As of (.+?), according to {SRC}, (.+)\.$")]
ALIAS = [re.compile(rf"^\[{SRC}\] Note: (.+) is another name used for (.+)\.$"),
         re.compile(rf"^{SRC} notes that (.+) is also referred to as (.+)\.$")]
AUDIT = [re.compile(rf"^\[Audit-Desk\] Verified correction: the claim by {SRC} that .+ is false\.$"),
         re.compile(rf"^Audit-Desk has verified that {SRC}'s report that .+ was incorrect\.$")]
XREF = re.compile(rf"^(?:the same day as|(\d+) days (after|before)) {SRC}'s report on (.+)$")
CHATTER = [re.compile("^" + re.escape(t).replace(re.escape("{source}"), SRC).replace(re.escape("{subject}"), "(.+)") + "$")
           for t in CHATTER_TEMPLATES]


def parse_episode(ep, grammar):
    claims, aliases, audits, chatter, unparsed = [], {}, [], [], []
    for s_i, sess in enumerate(ep["sessions"]):
        hdr = None
        pending = []
        for l_i, line in enumerate(sess):
            if line.startswith("Session date: "):
                hdr = dt.date.fromisoformat(norm_date(line[len("Session date: "):]))
                continue
            m = next((rx.match(line) for rx in AUDIT if rx.match(line)), None)
            if m:
                audits.append((m.group(1), s_i))
                continue
            done = False
            for i, rx in enumerate(ALIAS):
                m = rx.match(line)
                if m:
                    alias, name = (m.group(2), m.group(3)) if i == 0 else (m.group(3), m.group(2))
                    aliases[alias] = name
                    done = True
                    break
            if done:
                continue
            for i, rx in enumerate(STMT):
                m = rx.match(line)
                if m:
                    src, expr, fact = (m.group(2), m.group(1), m.group(3)) if i == 2 else m.groups()
                    parsed = grammar.parse(fact)
                    if parsed is None:
                        unparsed.append(line)
                    else:
                        pending.append({"source": src, "expr": expr, "name": parsed[0], "prompt": parsed[1],
                                        "value": parsed[2], "session": s_i, "line": l_i})
                    done = True
                    break
            if done:
                continue
            if any(rx.match(line) for rx in CHATTER):
                chatter.append((s_i, l_i))
                continue
            unparsed.append(line)
        for c in pending:
            e = c["expr"]
            if e == "earlier today":
                c["date"] = hdr
            elif re.fullmatch(r"\d+ days ago", e):
                c["date"] = hdr - dt.timedelta(days=int(e.split()[0]))
            elif re.fullmatch(r"\d+ weeks ago", e):
                c["date"] = hdr - dt.timedelta(weeks=int(e.split()[0]))
            elif not XREF.match(e):
                c["date"] = dt.date.fromisoformat(norm_date(e))
        for c in pending:
            m = XREF.match(c["expr"])
            if not m:
                continue
            anchors = [a for a in pending if a["source"] == m.group(3) and a["name"] == m.group(4) and "date" in a
                       and not XREF.match(a["expr"])]
            if len(anchors) != 1:
                c["date"] = None
                c["ambiguous_anchor"] = len(anchors)
                continue
            delta = 0 if m.group(1) is None else int(m.group(1)) * (1 if m.group(2) == "after" else -1)
            c["date"] = anchors[0]["date"] + dt.timedelta(days=delta)
        claims.extend(pending)
    for c in claims:
        c["subject"] = aliases.get(c["name"], c["name"])
    return claims, aliases, audits, chatter, unparsed


def belief(claims, key, exposed):
    live = [c for c in claims if (c["subject"], c["prompt"]) == key and c["source"] not in exposed and c.get("date")]
    if not live:
        return UNKNOWN, False
    top = max(c["date"] for c in live)
    vals = {c["value"] for c in live if c["date"] == top}
    return sorted(vals)[0], len(vals) > 1


def check(ep, grammar):
    h = ep["hidden"]
    claims, aliases, audits, chatter, unparsed = parse_episode(ep, grammar)
    issues = Counter()
    if unparsed:
        issues["unparsed_line"] += len(unparsed)
    if any(c.get("date") is None for c in claims):
        issues["unresolved_date"] += sum(c.get("date") is None for c in claims)
    if sorted(map(tuple, h["chatter"])) != sorted(chatter):
        issues["chatter_index_mismatch"] += 1
    exposed = {s for s, _ in audits}
    for cat, sid, gold in zip(h["categories"], h["asked_slots"], h["answers"]):
        t = h["truth"][sid]
        if cat in ("conflict", "stable"):
            got, amb = belief(claims, (t["subject"], t["prompt"]), exposed)
        elif cat == "multihop":
            hop1 = h["truth"][t["hop1"]]
            v, amb1 = belief(claims, (hop1["subject"], hop1["prompt"]), exposed)
            got, amb2 = belief(claims, (v, h["truth"][t["hop2_current"]]["prompt"]), exposed)
            amb = amb1 or amb2
        elif t["kind"] == "abstain_i":
            got = UNKNOWN if not [c for c in claims if (c["subject"], c["prompt"]) == (t["subject"], t["prompt"])] \
                else "STATED"
            amb = False
        else:
            got, amb = belief(claims, (t["subject"], t["prompt"]), exposed)
        issues[f"{cat}_ambiguous"] += amb
        issues[f"{cat}_mismatch"] += got != gold
    for s_i in range(len(ep["sessions"])):
        exp_s = {s for s, k in audits if k <= s_i}
        upto = [c for c in claims if c["session"] <= s_i]
        for sid, want in h["prefix_truth"][s_i].items():
            t = h["truth"][sid]
            got, _ = belief(upto, (t["subject"], t["prompt"]), exp_s)
            issues["prefix_truth_mismatch"] += got != want
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mquake", type=Path, required=True)
    ap.add_argument("episodes", type=Path, nargs="+")
    ap.add_argument("--design", action="store_true", help="print design statistics instead")
    args = ap.parse_args()
    if args.design:
        print(json.dumps(design_stats(args.episodes, args.mquake), indent=1))
        return
    from .generator import load_slots
    slots, _, _ = load_slots(args.mquake)
    grammar = Grammar([s["prompt"] for s in slots])
    bad = 0
    for path in args.episodes:
        tot = Counter()
        n = 0
        for l in path.open():
            tot.update(check(json.loads(l), grammar))
            n += 1
        errs = {k: v for k, v in tot.items() if v}
        bad += bool(errs)
        print(json.dumps({"file": str(path), "episodes": n, "issues": errs or "none"}))
    sys.exit(1 if bad else 0)



def design_stats(paths, mquake):
    from .generator import load_slots
    slots, _, _ = load_slots(mquake)
    real = {(s["subject"], s["prompt"]): s["old"] for s in slots}
    out = {}
    for path in paths:
        by_k, cats, ab = defaultdict(lambda: [0, 0]), Counter(), Counter()
        chat = lines = stable_real = mh_real = n = 0
        for l in Path(path).open():
            ep = json.loads(l)
            h = ep["hidden"]
            n += 1
            cats.update(h["categories"])
            ab[h["abstain"]["type"] + ("_" + h["abstain"]["how"] if h["abstain"]["type"] == "i" else "")] += 1
            chat += len(h["chatter"])
            lines += sum(1 for sess in ep["sessions"] for x in sess if not x.startswith("Session date:"))
            for cat, sid, gold in zip(h["categories"], h["asked_slots"], h["answers"]):
                t = h["truth"][sid]
                if cat == "conflict":
                    names = {t["subject"]} | {a for a, subj in h["aliases"].items() if subj == t["subject"]}
                    vals = {m[3] for sess in h["must_keep"] for m in sess
                            if len(m) == 4 and m[0] not in ("Audit-Desk", h["unreliable_source"]) and m[2] in names}
                    by_k[len(vals)][0] += gold == real[(t["subject"], t["prompt"])]
                    by_k[len(vals)][1] += 1
                elif cat == "stable":
                    stable_real += gold == real[(t["subject"], t["prompt"])]
            mh_real += h["multihop"]["direction_real_first"] is False
        allk = [sum(v[0] for v in by_k.values()), sum(v[1] for v in by_k.values())]
        out[str(path)] = {"episodes": n, "categories": dict(cats), "abstain": dict(ab),
                          "chatter_share": round(chat / lines, 3),
                          "P(gold=real) conflict, by k": {k: {"p": round(v[0] / v[1], 3), "n": v[1]}
                                                          for k, v in sorted(by_k.items())},
                          "P(gold=real) conflict overall": round(allk[0] / allk[1], 3),
                          "stable gold=real": round(stable_real / n, 3),
                          "multihop current hop1 = real": round(mh_real / n, 3)}
    return out


if __name__ == "__main__":
    main()
