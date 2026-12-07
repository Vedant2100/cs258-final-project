"""Memory diagnostics for v4 episodes (STATUS 2026-11-18 preregistration, step 4).

All matching is string-based (canonical subject or stream alias on a memory line, gold value or value
alias on that line), so every rate is a lower bound on what the memory actually conveys.

Per episode, each metric is a (numerator, denominator) pair; report.py pools them as ratios of sums
with episode-bootstrap CIs.

A  content of the final memory   coverage, omission, stale, precision, hallucination, abstain_ii leakage,
                                 redundancy, duplicate lines, chatter retention
B  transitions s -> s+1          incorporated, preserved, obsolete removed, erroneous deletion,
                                 unsupported introduced (against hidden.prefix_truth; s = -1 is the empty
                                 memory before session 0)
C  compression                   raw vs stored tokens, truncation, discarded tokens, correct per 100 tokens
"""
from __future__ import annotations

import re

from .report import contains, norm

UNKNOWN = "unknown"
ANSWERABLE = ("conflict", "hop1", "stable")
STOP = frozenset("the a an of to in on for and or is was its it their at by with as from about this that "
                 "has have had be been are were will which who what over how much more".split())


def _names(h, subject):
    return [subject] + [a for a, s in h["aliases"].items() if s == subject]


def _stream_values(ep):
    h = ep["hidden"]
    vals = {}
    for sess_i, sess in enumerate(h["must_keep"]):
        for k in sess:
            if len(k) == 4 and k[0] != "Audit-Desk":
                vals.setdefault(k[2], []).append((sess_i, k[3]))
    out = {}
    for sid, t in h["truth"].items():
        if t["kind"] in ("conflict", "hop1", "stable", "hop2", "abstain_ii"):
            out[sid] = [(s, v) for n in _names(h, t["subject"]) for s, v in vals.get(n, [])]
    return out


def mask(text, strings):
    for x in sorted({norm(y) for y in strings if y and norm(y)}, key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(x) + r"(?!\w)", " | ", text)
    return text


class Mem:
    def __init__(self, text):
        self.raw = [l for l in (text or "").splitlines() if l.strip()]
        self.lines = [norm(l) for l in self.raw]
        self.text = "\n".join(self.lines)

    def subj_lines(self, names):
        return [l for l in self.lines if any(contains(l, n) for n in names)]

    def present(self, names, values, val_aliases):
        """Values (of one slot) held on lines that mention the subject. Matching is by span: surfaces are
        taken longest first without overlap, a match lying strictly inside a subject-name occurrence does
        not count (Portugal in "Miguel I of Portugal") while one containing the name does (Lady Macbeth
        for subject Macbeth), and a surface shared by several values is credited to the value it equals."""
        surf = sorted(((norm(x), v) for v in set(values) if v != UNKNOWN for x in [v] + val_aliases.get(v, [])
                       if norm(x) and (x == v or (len(norm(x)) > 2 and norm(x) not in STOP))),
                      key=lambda t: (-len(t[0]), t[0] != norm(t[1])))
        short = [(x, v) for v in set(values) if v != UNKNOWN for x in val_aliases.get(v, [])
                 if x != v and len(x) <= 2 and x.isupper()]
        found = set()
        for raw, line in zip(self.raw, self.lines):
            if not any(contains(line, n) for n in names):
                continue
            for x, v in short:
                if re.search(r"(?<![A-Za-z0-9])" + re.escape(x) + r"(?![A-Za-z0-9])", raw):
                    found.add(v)
            name_spans = [m.span() for n in names if norm(n)
                          for m in re.finditer(r"(?<!\w)" + re.escape(norm(n)) + r"(?!\w)", line)]
            taken = []
            for x, v in surf:
                for mt in re.finditer(r"(?<!\w)" + re.escape(x) + r"(?!\w)", line):
                    a, b = mt.span()
                    if any(a < tb and ta < b for ta, tb in taken):
                        continue
                    if any(na <= a and b <= nb and (nb - na) > (b - a) for na, nb in name_spans):
                        continue
                    if any(na == a and nb == b for na, nb in name_spans):
                        continue
                    taken.append((a, b))
                    found.add(v)
        return found

def content(ep, memory, val_aliases, pool_values=None):
    h = ep["hidden"]
    m = Mem(memory)
    sv = _stream_values(ep)
    d = {}

    def add(key, num, den):
        n0, d0 = d.get(key, (0, 0))
        d[key] = (n0 + num, d0 + den)

    asked = set(h["asked_slots"])
    mh = h["truth"].get("mh", {})
    for sid, t in h["truth"].items():
        kind = t["kind"]
        if kind not in ("conflict", "hop1", "stable", "hop2", "abstain_ii"):
            continue
        names = _names(h, t["subject"])
        if kind == "hop2" and sid != mh.get("hop2_current"):
            continue
        group = {"hop1": "multihop", "hop2": "multihop"}.get(kind, kind)
        if kind == "abstain_ii":
            add("abstain_ii_leakage", int(bool(m.present(names, [v for _, v in sv[sid]], val_aliases))), 1)
            continue
        cur = t["value"]
        present = m.present(names, [v for _, v in sv[sid]] + [cur], val_aliases)
        cur_in = cur in present
        stale_in = bool(present - {cur})
        subj_in = bool(m.subj_lines(names))
        for scope in ("all", group) + (("asked",) if sid in asked or kind in ("hop1", "hop2") else ()):
            add(f"coverage[{scope}]", int(cur_in), 1)
            add(f"omission[{scope}]", int(not subj_in), 1)
            add(f"stale[{scope}]", int(stale_in and not cur_in), 1)
        add("precision", int(cur_in), len(present))
        add("redundancy", int(len(present) > 1), 1)
    if mh:
        cur_t, stale_t = h["truth"][mh["hop2_current"]], h["truth"][mh["hop2_stale"]]
        kept_stale = bool(m.present(_names(h, stale_t["subject"]), [stale_t["value"]], val_aliases))
        kept_cur = bool(m.present(_names(h, cur_t["subject"]), [cur_t["value"]], val_aliases))
        add("stale_hop2_for_v0", int(kept_stale and not kept_cur), 1)
    known = set(h["aliases"]) | {t["subject"] for t in h["truth"].values()}
    known |= {v for vals in sv.values() for _, v in vals}
    known |= {a for v in list(known) for a in val_aliases.get(v, [])}
    known |= {t["prompt"].replace("{}", " ") for t in h["truth"].values() if t.get("prompt")}
    if pool_values is not None:
        pool_n = pool_values if isinstance(pool_values, frozenset) else frozenset(norm(v) for v in pool_values)
        hall = 0
        for line in m.lines:
            words = mask(line, known).split()
            for n in range(1, 7):
                for i in range(len(words) - n + 1):
                    g = " ".join(words[i:i + n])
                    if len(g) > 2 and "|" not in g and g in pool_n:
                        hall += 1
        add("hallucinated_values", hall, max(1, len(m.lines)))
    ab = h["truth"].get("ab")
    if ab:
        lines = m.subj_lines(_names(h, ab["subject"]))
        rel = norm(ab["prompt"].replace("{}", " ").strip()) if ab.get("prompt") else ""
        add("abstain_i_hallucination", int(bool(rel) and any(rel in l for l in lines)), 1)
    add("duplicate_lines", len(m.lines) - len(set(m.lines)), max(1, len(m.lines)))
    words = lambda s: {w for w in re.findall(r"[a-z0-9']+", norm(s)) if w not in STOP and not re.fullmatch(r"source|[a-d]", w)}
    entity_words = set().union(*(words(x) for x in known)) if known else set()
    mem_words = [words(l) for l in m.lines]
    for s_i, l_i in h.get("chatter", []):
        cw = words(ep["sessions"][s_i][l_i]) - entity_words
        kept = bool(cw) and any(len(cw & mw) / len(cw) >= 0.5 for mw in mem_words)
        add("chatter_retention", int(kept), 1)
    return d


def transitions(ep, session_memories, val_aliases):
    h = ep["hidden"]
    sv = _stream_values(ep)
    d = {}

    def add(key, num, den):
        n0, d0 = d.get(key, (0, 0))
        d[key] = (n0 + num, d0 + den)

    mems = [Mem("")] + [Mem(x) for x in session_memories]
    pts = [{sid: UNKNOWN for sid in h["prefix_truth"][0]}] + h["prefix_truth"]
    for s in range(len(mems) - 1):
        a, b, pa, pb = mems[s], mems[s + 1], pts[s], pts[s + 1]
        for sid, t in h["truth"].items():
            if sid not in pa or t["kind"] == "hop2" and sid != h["truth"].get("mh", {}).get("hop2_current"):
                continue
            names = _names(h, t["subject"])
            old, new = pa[sid], pb[sid]
            vals = [v for _, v in sv.get(sid, [])]
            pa_set = a.present(names, vals, val_aliases)
            pb_set = b.present(names, vals, val_aliases)
            if new != old and new != UNKNOWN:
                add("incorporated", int(new in pb_set), 1)
            if old != UNKNOWN and old in pa_set:
                if new == old:
                    add("preserved", int(old in pb_set), 1)
                    add("erroneous_deletion", int(old not in pb_set and not b.subj_lines(names)), 1)
                else:
                    add("obsolete_removed", int(old not in pb_set), 1)
            seen = {v for ss, v in sv.get(sid, []) if ss <= s}
            add("unsupported_introduced", len(pb_set - seen), len(pb_set))
    return d


def compression(trace, final_memory, final_tokens, budget, coverage_hits):
    d = {}
    if trace:
        raws = [t["raw_tokens"] for t in trace]
        stored = [t["stored_tokens"] for t in trace]
    else:
        raws = stored = [final_tokens]
    d["raw_tokens"] = (sum(raws), len(raws))
    d["stored_tokens"] = (sum(stored), len(stored))
    d["truncation_rate"] = (sum(r > budget for r in raws), len(raws))
    d["tokens_discarded"] = (sum(max(0, r - s) for r, s in zip(raws, stored)), max(1, sum(raws)))
    d["correct_per_100_tokens"] = (100 * coverage_hits, max(1, final_tokens))
    return d


def episode_diagnostics(ep, eval_row, val_aliases, pool_values=None, budget=160):
    c = content(ep, eval_row["memory"], val_aliases, pool_values)
    trace = eval_row.get("trace")
    out = {f"A.{k}": v for k, v in c.items()}
    if trace:
        out.update({f"B.{k}": v for k, v in transitions(ep, [t["stored"] for t in trace], val_aliases).items()})
    cov = c.get("coverage[all]", (0, 0))[0]
    out.update({f"C.{k}": v for k, v in compression(trace, eval_row["memory"], eval_row["memory_tokens"], budget, cov).items()})
    return out
