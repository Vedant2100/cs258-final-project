"""Data reproducibility checks (CPU).

  compare A.jsonl B.jsonl   -> byte identity, plus per-line agreement of the stream text
  validate F.jsonl          -> label validator + gold-date recomputation + paraphrase fallback rate
  manifest DIR [DIR...]     -> sha256 of every file (DATA_MANIFEST.json format)
  guard RAW.jsonl PARA.jsonl -> re-check every paraphrased line against its raw line with the strict guard
                               (the validator and gold dates read hidden metadata only, not the paraphrased text)

  python -m stalestream.data_check compare $S/data/regen/para_A/v3/test.jsonl $S/data/episodes_v3/test.jsonl
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compare(a: Path, b: Path) -> dict:
    ea = [json.loads(l) for l in a.open()]
    eb = [json.loads(l) for l in b.open()]
    same_ids = [x["episode_id"] for x in ea] == [x["episode_id"] for x in eb]
    lines = same = 0
    for x, y in zip(ea, eb):
        for sx, sy in zip(x["sessions"], y["sessions"]):
            for lx, ly in zip(sx, sy):
                lines += 1
                same += lx == ly
    return {"a": str(a), "b": str(b), "byte_identical": sha256(a) == sha256(b), "same_episode_ids": same_ids,
            "same_hidden_labels": all(x["hidden"]["answers"] == y["hidden"]["answers"] for x, y in zip(ea, eb)),
            "lines": lines, "line_agreement": round(same / max(1, lines), 4)}


def _v4_vocab(mquake):
    from .gen_v4 import relation_phrases
    from .generator import load_slots
    slots, pool, _ = load_slots(mquake)
    return frozenset(v for vs in pool.values() for v in vs), relation_phrases({x["prompt"] for x in slots})


def validate(path: Path, mquake: Path = None) -> dict:
    from .dates import check
    from .gen_v4 import validate_v4
    from .generator import validate as label_check
    vocab = None
    n = para = tot = 0
    for l in path.open():
        ep = json.loads(l)
        if ep["hidden"].get("version") == "v4":
            if vocab is None:
                assert mquake, "v4 episodes: pass the MQuAKE file as the extra argument"
                vocab = _v4_vocab(mquake)
            validate_v4(ep, *vocab)
        else:
            label_check(ep)
            if any(x.startswith("Session date:") for s in ep["sessions"] for x in s):
                check(ep)
        n += 1
        flags = ep["hidden"].get("paraphrased")
        if flags:
            for s in flags:
                para += sum(s)
                tot += len(s)
    hdr = sum(1 for l in path.open() for s in json.loads(l)["sessions"] for x in s if x.startswith("Session date:"))
    return {"file": str(path), "episodes": n, "validator": "pass",
            "gold_dates": "n/a (v4: labels_v4 on raw text)" if vocab is not None else "pass",
            "fallback_rate": round(1 - para / (tot - hdr), 4) if tot else None}


def guard(raw: Path, para: Path, mquake: Path = None) -> dict:
    """Independent post-hoc check of paraphrased text: every line marked paraphrased must pass
    paraphrase.accept_strict against the raw line's must_keep and forbidden values; every line not
    marked paraphrased must equal the raw line. Episode ids, session and line counts must match."""
    from .gen_v4 import chatter_violations
    from .paraphrase import accept_strict, forbidden_values
    vocab = None
    er = [json.loads(l) for l in raw.open()]
    ep_ = [json.loads(l) for l in para.open()]
    assert [x["episode_id"] for x in er] == [x["episode_id"] for x in ep_], "episode ids differ"
    n = bad = unchanged_bad = 0
    examples = []
    for r, p in zip(er, ep_):
        assert r["hidden"]["answers"] == p["hidden"]["answers"], r["episode_id"]
        assert [len(s) for s in r["sessions"]] == [len(s) for s in p["sessions"]], r["episode_id"]
        flags = p["hidden"].get("paraphrased") or [[False] * len(s) for s in p["sessions"]]
        for s_i, (sr, sp) in enumerate(zip(r["sessions"], p["sessions"])):
            for l_i, (lr, lp) in enumerate(zip(sr, sp)):
                if not flags[s_i][l_i]:
                    unchanged_bad += lr != lp
                    continue
                n += 1
                keep = r["hidden"]["must_keep"][s_i][l_i]
                ok = accept_strict(lp, keep, forbidden_values(r, lr, keep))
                if ok and [s_i, l_i] in r["hidden"].get("chatter", []):
                    if vocab is None:
                        assert mquake, "v4 chatter: pass the MQuAKE file as the extra argument"
                        vocab = _v4_vocab(mquake)
                    ok = not chatter_violations(lp, *vocab, allowed=[k for k in keep if not k.startswith("Source-")])
                if not ok:
                    bad += 1
                    if len(examples) < 5:
                        examples.append({"id": r["episode_id"], "raw": lr, "para": lp})
    return {"raw": str(raw), "para": str(para), "paraphrased_lines": n, "strict_guard_fail": bad,
            "unparaphrased_but_changed": unchanged_bad, "examples": examples}


def manifest(dirs) -> dict:
    out = {}
    for d in map(Path, dirs):
        for p in sorted(x for x in d.rglob("*") if x.is_file() and ".cache" not in x.parts):
            out[str(p.relative_to(d.parent))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    return out


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "compare":
        r = compare(Path(args[0]), Path(args[1]))
    elif cmd == "validate":
        r = validate(Path(args[0]), Path(args[1]) if len(args) > 1 else None)
    elif cmd == "guard":
        r = guard(Path(args[0]), Path(args[1]), Path(args[2]) if len(args) > 2 else None)
        if r["strict_guard_fail"] or r["unparaphrased_but_changed"]:
            print(json.dumps(r))
            raise SystemExit(1)
    elif cmd == "manifest":
        r = manifest(args)
    else:
        raise SystemExit(__doc__)
    print(json.dumps(r, indent=None if cmd != "manifest" else 1))


if __name__ == "__main__":
    main()
