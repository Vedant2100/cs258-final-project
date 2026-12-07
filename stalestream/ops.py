"""Operations writer: grammar, deterministic executor and renderer (superset ablation S-b).

The writer emits one operation per line:
  SET <entity> | <relation> = <value>    add the slot, or overwrite its value
  DEL <entity> | <relation>              remove the slot
  NOTE <text>                            free note (e.g. source reliability)
Keys match after lowercasing and collapsing whitespace. Lines that do not parse are ignored (no-ops).

Memory is carried as rendered text: one line per slot, "<entity> | <relation> = <value>", in first-insert order (an
update keeps the slot's position), then "note: <text>" lines, deduplicated. The rendered text is parsed back before
each session's ops are applied, then head-truncated to the token budget like free-form memory, so notes are cut first.
"""
from __future__ import annotations

import re

SET_RE = re.compile(r"^\s*SET\s+(.+?)\s*\|\s*(.+?)\s*=\s*(.+?)\s*$", re.I)
DEL_RE = re.compile(r"^\s*DEL(?:ETE)?\s+(.+?)\s*\|\s*(.+?)\s*$", re.I)
NOTE_RE = re.compile(r"^\s*NOTE\s+(.+?)\s*$", re.I)
SLOT_LINE = re.compile(r"^(.+?) \| (.+?) = (.+)$")
NOTE_LINE = re.compile(r"^note: (.+)$")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")

OPS_PROMPT = """You maintain a compact memory of facts for a later reader who will see ONLY your memory, not these statements.

You do not rewrite the memory. You edit it with operations, one per line:
SET <entity> | <relation> = <value>   (adds the fact, or replaces the stored value of that entity and relation)
DEL <entity> | <relation>             (removes the fact)
NOTE <text>                           (a short free note, e.g. about source reliability)

Every SET and DEL names the entity the fact is about (not the source that reported it), then "|", then the relation.
Example. Statements "As of 3 May 2021, Source-A says Velora Quint works for Arden Mills." and later "As of 10 July 2023, Source-B
says Velora Quint works for Brisk Harbor Labs." give the operations:
SET Velora Quint | works for = Arden Mills
SET Velora Quint | works for = Brisk Harbor Labs
and the second replaces the first. If Audit-Desk says Source-C made a false claim:
NOTE Source-C is unreliable

Rules:
- Keep only the CURRENT value of each fact: the value with the latest "as of" date, regardless of the order statements arrive in. Use SET on an existing entity and relation to replace an outdated value.
- Track aliases: if X is another name for Y, store facts under Y.
- Some sources may be unreliable. If Audit-Desk says a source made a false claim, distrust that source's other claims too.
- Hard limit: the stored memory is cut at about {budget} tokens; notes are stored after facts and are cut first.

CURRENT MEMORY:
{memory}

NEW STATEMENTS (session {session}):
{statements}

Write only operations, one per line, and nothing else."""


def key(entity: str, relation: str) -> tuple[str, str]:
    return " ".join(entity.lower().split()), " ".join(relation.lower().split())


def parse_memory(text: str):
    slots, notes = {}, []
    for line in (text or "").splitlines():
        line = line.strip()
        m = NOTE_LINE.match(line)
        if m:
            if m.group(1) not in notes:
                notes.append(m.group(1))
            continue
        m = SLOT_LINE.match(line)
        if m:
            slots[key(m.group(1), m.group(2))] = (m.group(1).strip(), m.group(2).strip(), m.group(3).strip())
    return slots, notes


def render(slots, notes) -> str:
    lines = [f"{e} | {r} = {v}" for e, r, v in slots.values()] + [f"note: {n}" for n in notes]
    return "\n".join(lines)


def apply_ops(prev: str, output: str):
    """Returns (rendered memory, stats). Unparsed lines are no-ops."""
    slots, notes = parse_memory(prev)
    st = {"lines": 0, "invalid": 0, "set_new": 0, "set_update": 0, "set_same": 0, "del": 0, "del_missing": 0, "note": 0}
    for raw in (output or "").splitlines():
        line = BULLET.sub("", raw).strip().strip("`")
        if not line:
            continue
        st["lines"] += 1
        m = SET_RE.match(line)
        if m:
            e, r, v = (x.strip().strip('"') for x in m.groups())
            k = key(e, r)
            if not e or not r or not v or "|" in v:
                st["invalid"] += 1
                continue
            if k in slots:
                if slots[k][2] == v:
                    st["set_same"] += 1
                else:
                    st["set_update"] += 1
                    slots[k] = (slots[k][0], slots[k][1], v)
            else:
                st["set_new"] += 1
                slots[k] = (e, r, v)
            continue
        m = DEL_RE.match(line)
        if m:
            k = key(*m.groups())
            if k in slots:
                del slots[k]
                st["del"] += 1
            else:
                st["del_missing"] += 1
            continue
        m = NOTE_RE.match(line)
        if m:
            n = " ".join(m.group(1).split())
            if n and n not in notes:
                notes.append(n)
            st["note"] += 1
            continue
        st["invalid"] += 1
    return render(slots, notes), st


def note_share(rendered: str, n_tokens) -> float:
    total = n_tokens(rendered)
    if not total:
        return 0.0
    note_text = "\n".join(l for l in rendered.splitlines() if l.startswith("note: "))
    return n_tokens(note_text) / total if note_text else 0.0
