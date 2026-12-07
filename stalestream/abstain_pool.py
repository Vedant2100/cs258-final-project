"""Pilot fix 2 for abstain_i (STATUS 2026-11-18): keep only unstated-relation questions the frozen reader
does not answer from its own knowledge when the memory holds a different fact about the same subject.

  python -m stalestream.abstain_pool build --mquake MQ.json --out cands.jsonl          (CPU)
  python -m stalestream.abstain_pool probe --cands cands.jsonl --out allow.json         (GPU, Qwen3-4B)

The probe uses the evaluation reader prompt, with a one-line memory stating the subject's own MQuAKE fact
(real-world value) and the candidate question. A pair is allowed when the answer normalizes to "unknown".
No hidden episode labels are used; only the reader's own behaviour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build(mquake: Path, out: Path):
    from .gen_v4 import abstain_i_candidates, load_v4_resources
    from .generator import fact_text, load_slots
    slots, _, _ = load_slots(mquake)
    res = load_v4_resources(mquake, slots)
    seen = set()
    n = 0
    with out.open("w") as f:
        for s in slots:
            for q, rel, prompt, how in abstain_i_candidates(s["subject"], s["relation"], res):
                key = (s["subject"], rel)
                if key in seen:
                    continue
                seen.add(key)
                memory = fact_text(s["prompt"], s["subject"], s["old"]) + "."
                f.write(json.dumps({"subject": s["subject"], "relation": rel, "question": q, "how": how,
                                    "memory": memory}) + "\n")
                n += 1
    print(json.dumps({"candidates": n}))


def probe(cands: Path, out: Path, model: str):
    from .reader import Reader, normalize
    rows = [json.loads(l) for l in cands.open()]
    reader = Reader(model)
    preds = reader.answer([r["memory"] for r in rows], [[r["question"]] for r in rows])
    allow = [[r["subject"], r["relation"]] for r, p in zip(rows, preds) if normalize(p[0]) == "unknown"]
    out.write_text(json.dumps(allow))
    by_how = {}
    for r, p in zip(rows, preds):
        k = by_how.setdefault(r["how"], [0, 0])
        k[0] += normalize(p[0]) == "unknown"
        k[1] += 1
    print(json.dumps({"candidates": len(rows), "allowed": len(allow), "allowed_rate": round(len(allow) / len(rows), 4),
                      "by_how": {h: {"allowed": a, "n": n} for h, (a, n) in by_how.items()}, "model": model}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--mquake", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("probe")
    p.add_argument("--cands", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.mquake, a.out)
    else:
        probe(a.cands, a.out, a.model)


if __name__ == "__main__":
    main()
