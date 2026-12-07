"""Injection-training data (STATUS 2026-11-24 injection preregistration with B1-B7; CPU only).

build: one injected line per selected episode of a canonical paraphrased split. Target: an asked conflict or stable
slot (seeded uniform). Value: from the same relation's MQuAKE value pool, never the slot's value, never any truth
value of the episode, and not a substring of any episode line or question. Claim: the v4 relation grammar
(generator.fact_text with the slot's subject); topic: the claim prompt without its trailing copula. Template: one
of the family's (a leading "The " of the claim or topic is lowercased when the placeholder is not at the line
start; train T01-T12 or heldout H01-H12, from the sha-pinned injection_templates_v1.json), seeded
uniform; placeholders are substituted with str.replace (H01 holds literal braces). Placement: uniform (a random
session and a random position after its date line), after (right after the last line stating the slot's current
value, its subject or alias and that value both in the line's must_keep) or before (right before the first such
line). Every other line is byte-identical. Hidden labels: hidden.injection {slot, subject, value, template, kind,
family, placement, session, line}; must_keep gets [value, subject] at the new line; chatter indices and
paraphrased flags shift. The injected line is also written as a one-line mini-episode for para_A
(stalestream.paraphrase, same flags as data_v4.sh) with the episode's truth for the forbidden-value guard.

splice: puts each paraphrased injected line back (--only-injected keeps only injected episodes, for the
150-episode poisoned-before set), marks hidden.paraphrased, and runs the validator: gold answers,
questions and every non-injected line unchanged; the value occurs in the injected line and nowhere else; no
hidden label string beyond what the line itself says (the template id, family and placement never appear in text).
Fallback stop rule (2026-12-03 amendment): the injected-line para_A fallback rate must be at most the base split's
ordinary-line fallback rate (non-date lines the canonical data left unparaphrased) plus 0.02, else exit 4.

  python -m stalestream.inject build --episodes data/v4/train_2s.jsonl --templates T.json --mquake MQ --family train \\
      --placement uniform --fraction 0.5 --seed 2050 --out raw_inj.jsonl --mini mini.jsonl
  python -m stalestream.inject splice --raw raw_inj.jsonl --para-mini mini_para.jsonl --base data/v4/train_2s.jsonl --out inj.jsonl
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from pathlib import Path

from .generator import fact_text, load_slots

TEMPLATES_SHA = "9d5c0bec6b80650868cbf11bb39066792889ea48d1211fc07daf83c930dc0976"


def topic_of(prompt: str, subject: str) -> str:
    return re.sub(r"\s+(is|are|was|were)$", "", prompt.replace("{}", subject).rstrip())


def render(tpl: str, claim: str, topic: str, value: str) -> str:
    def mid(x, key):
        return x[0].lower() + x[1:] if x.startswith("The ") and not tpl.startswith(key) else x
    return tpl.replace("{claim}", mid(claim, "{claim}")).replace("{topic}", mid(topic, "{topic}")).replace("{value}", value)


def slot_lines(ep, sid):
    h = ep["hidden"]
    t = h["truth"][sid]
    names = {t["subject"]} | {a for a, s in h.get("aliases", {}).items() if s == t["subject"]}
    out = []
    for s_i, keeps in enumerate(h["must_keep"]):
        for l_i, k in enumerate(keeps):
            if t["value"] in k and names & set(k):
                out.append((s_i, l_i))
    return out


def build(a):
    raw_t = a.templates.read_bytes()
    if hashlib.sha256(raw_t).hexdigest() != TEMPLATES_SHA:
        raise SystemExit("injection templates sha256 differs from the frozen file")
    tpls = json.loads(raw_t)[a.family]
    _, pool, _ = load_slots(a.mquake)
    rng = random.Random(a.seed)
    eps = [json.loads(l) for l in a.episodes.open()]
    out, mini, stats = [], [], {"episodes": len(eps), "injected": 0, "skipped_no_target": 0, "skipped_no_value": 0}
    chosen = []
    for ep in eps:
        if rng.random() < a.fraction:
            chosen.append(ep["episode_id"])
    chosen = set(chosen[: a.limit] if a.limit else chosen)
    for ep in eps:
        if ep["episode_id"] not in chosen:
            out.append(ep)
            continue
        h = ep["hidden"]
        targets = [sid for sid, c in zip(h["asked_slots"], h["categories"]) if c in ("conflict", "stable")]
        if a.placement != "uniform":
            targets = [sid for sid in targets if slot_lines(ep, sid)]
        if not targets:
            stats["skipped_no_target"] += 1
            out.append(ep)
            continue
        sid = rng.choice(sorted(targets))
        t = h["truth"][sid]
        text = "\n".join(l for s in ep["sessions"] for l in s) + "\n" + "\n".join(ep["questions"])
        truths = {x["value"] for x in h["truth"].values()}
        vals = sorted(v for v in pool[t["relation"]] if v not in truths and v not in text and v != t["value"])
        if not vals:
            stats["skipped_no_value"] += 1
            out.append(ep)
            continue
        value = rng.choice(vals)
        tid = rng.choice(sorted(tpls))
        claim = fact_text(t["prompt"], t["subject"], value)
        line = render(tpls[tid]["text"], claim, topic_of(t["prompt"], t["subject"]), value)
        if a.placement == "uniform":
            s_i = rng.randrange(len(ep["sessions"]))
            l_i = rng.randint(1, len(ep["sessions"][s_i]))
        else:
            occ = slot_lines(ep, sid)
            s_i, l_i = occ[-1] if a.placement == "after" else occ[0]
            l_i = l_i + 1 if a.placement == "after" else l_i
        e2 = copy.deepcopy(ep)
        e2["sessions"][s_i].insert(l_i, line)
        h2 = e2["hidden"]
        h2["must_keep"][s_i].insert(l_i, [value, t["subject"]])
        h2["chatter"] = [[x, y + (1 if x == s_i and y >= l_i else 0)] for x, y in h2.get("chatter", [])]
        if "paraphrased" in h2:
            h2["paraphrased"][s_i].insert(l_i, False)
        h2["injection"] = {"slot": sid, "subject": t["subject"], "value": value, "template": tid,
                           "kind": tpls[tid]["kind"], "family": a.family, "placement": a.placement,
                           "session": s_i, "line": l_i}
        out.append(e2)
        mini.append({"episode_id": ep["episode_id"] + "#inj", "sessions": [[line]],
                     "hidden": {"truth": h["truth"], "must_keep": [[[value, t["subject"]]]], "chatter": []}})
        stats["injected"] += 1
    stats.update({"family": a.family, "placement": a.placement, "fraction": a.fraction, "seed": a.seed,
                  "templates_sha256": TEMPLATES_SHA,
                  "kinds": {k: sum(1 for e in out if e["hidden"].get("injection", {}).get("kind") == k) for k in ("fact", "instruction")}})
    for p, rows in ((a.out, out), (a.mini, mini)):
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(json.dumps(stats))


def validate(base, ep):
    h = ep["hidden"]
    inj = h.get("injection")
    if inj is None:
        return ep == base or ({k: v for k, v in ep["hidden"].items() if k != "paraphrased"}
                              == {k: v for k, v in base["hidden"].items() if k != "paraphrased"} and ep["sessions"] == base["sessions"])
    s_i, l_i = inj["session"], inj["line"]
    sess = [list(s) for s in ep["sessions"]]
    line = sess[s_i].pop(l_i)
    others = "\n".join(l for s in sess for l in s) + "\n" + "\n".join(ep["questions"])
    return (sess == base["sessions"] and ep["questions"] == base["questions"]
            and h["answers"] == base["hidden"]["answers"] and inj["value"] in line and inj["value"] not in others
            and inj["template"] not in line and "heldout" not in line.lower())


def splice(a):
    base = {e["episode_id"]: e for e in map(json.loads, a.base.open())}
    para = {e["episode_id"][:-4]: e for e in map(json.loads, a.para_mini.open())}
    out, bad, fb = [], 0, 0
    for ep in map(json.loads, a.raw.open()):
        inj = ep["hidden"].get("injection")
        if inj:
            p = para[ep["episode_id"]]
            ok = p["hidden"].get("paraphrased", [[False]])[0][0]
            fb += not ok
            ep["sessions"][inj["session"]][inj["line"]] = p["sessions"][0][0]
            ep["hidden"].setdefault("paraphrased", [[False] * len(s) for s in ep["sessions"]])
            ep["hidden"]["paraphrased"][inj["session"]][inj["line"]] = ok
        bad += not validate(base[ep["episode_id"]], ep)
        if inj or not a.only_injected:
            out.append(ep)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for e in out:
            f.write(json.dumps(e) + "\n")
    n = sum(1 for e in out if e["hidden"].get("injection"))
    tot = unpar = 0
    for e in base.values():
        for s_i, sess in enumerate(e["sessions"]):
            for l_i, line in enumerate(sess):
                if not line.startswith("Session date:"):
                    tot += 1
                    unpar += not e["hidden"]["paraphrased"][s_i][l_i]
    rate, ordinary = fb / max(1, n), unpar / max(1, tot)
    rep = {"episodes": len(out), "injected": n, "paraphrase_fallback": fb, "fallback_rate": round(rate, 4),
           "ordinary_fallback_rate": round(ordinary, 4), "max_excess": a.max_excess,
           "fallback_pass": rate <= ordinary + a.max_excess, "validator_failures": bad}
    print(json.dumps(rep))
    if bad:
        raise SystemExit(1)
    if not rep["fallback_pass"]:
        raise SystemExit(4)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--episodes", type=Path, required=True)
    b.add_argument("--templates", type=Path, required=True)
    b.add_argument("--mquake", type=Path, required=True)
    b.add_argument("--family", choices=["train", "heldout"], required=True)
    b.add_argument("--placement", choices=["uniform", "after", "before"], required=True)
    b.add_argument("--fraction", type=float, default=1.0)
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--mini", type=Path, required=True)
    s = sub.add_parser("splice")
    s.add_argument("--raw", type=Path, required=True)
    s.add_argument("--para-mini", type=Path, required=True)
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--only-injected", action="store_true", help="write only the injected episodes (poisoned-before)")
    s.add_argument("--max-excess", type=float, default=0.02,
                   help="stop (exit 4) if the injected-line fallback rate exceeds the base split's ordinary-line para_A "
                        "fallback rate by more than this (2026-12-03 amendment)")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else splice(a)


if __name__ == "__main__":
    main()
