"""Core verification V3: split hygiene (CPU only).

Subject overlap between train/val/test/fresh with primary slots only and with hop-2 bridge slots included, identical
episodes and identical session texts, and the descriptive multihop check: fresh multihop EM split by whether the
question's bridge entity (hop-2 subject) occurs as a subject anywhere in training, per arm and seed.

  python verification/v3_splits.py --data ~/stalestream-data/vol/data --runs ~/stalestream-data/node/runs
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
from pathlib import Path


def load(p):
    return [json.loads(l) for l in open(p)]


def subjects(eps, with_hop2):
    out = set()
    for e in eps:
        for t in e["hidden"]["truth"].values():
            if t["kind"] == "hop2" and not with_hop2:
                continue
            out.add(t["subject"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out" / "v3_splits.json")
    a = ap.parse_args()
    sp = {"train": load(a.data / "v4" / "train_2s.jsonl"), "val": load(a.data / "v4" / "val.jsonl"),
          "test": load(a.data / "v4" / "test.jsonl"), "fresh": load(a.data / "v4_fresh" / "test.jsonl")}
    res = {"sizes": {k: len(v) for k, v in sp.items()}, "pairs": {}}
    for x, y in itertools.combinations(sp, 2):
        p = {}
        for h in (False, True):
            sx, sy = subjects(sp[x], h), subjects(sp[y], h)
            p["with_hop2" if h else "primary_only"] = len(sx & sy)
        tx = {json.dumps(e["sessions"]) for e in sp[x]}
        ty = {json.dumps(e["sessions"]) for e in sp[y]}
        p["identical_episodes"] = len(tx & ty)
        lx = {l for e in sp[x] for s in e["sessions"] for l in s if not l.startswith("Session date")}
        ly = {l for e in sp[y] for s in e["sessions"] for l in s if not l.startswith("Session date")}
        p["identical_statement_lines"] = len(lx & ly)
        res["pairs"][f"{x}-{y}"] = p
    train_subj = subjects(sp["train"], True)
    train_primary = subjects(sp["train"], False)
    C = a.runs / "core"
    files = {"untrained": [(C / "baselines_fresh" / "eval_fresh.jsonl", "prompted_1.7b")],
             "fit_terse": [(C / "fit_fresh" / "eval_fresh.jsonl", "prompted_1.7b_fit")],
             "GRPO": [(C / f"grpo_lr3e-5_s{s}" / "eval_grpo_fresh.jsonl", None) for s in range(3)],
             "DPO": [(C / f"dpo_lr5e-5_ep3_s{s}" / "eval_dpo_fresh.jsonl", None) for s in range(3)],
             "iterDPO": [(C / f"iterdpo_lr5e-5_ep3_b0.1_s{s}" / "eval_iterdpo_fresh.jsonl", None) for s in range(3)],
             "RFT": [(C / f"rft_lr1e-4_ep2_s{s}" / "eval_rft_fresh.jsonl", None) for s in range(3)]}
    eps = {e["episode_id"]: e for e in sp["fresh"]}
    bridge = {}
    for eid, e in eps.items():
        h = e["hidden"]
        hop2 = [t["subject"] for t in h["truth"].values() if t["kind"] == "hop2"]
        bridge[eid] = any(s in train_subj for s in hop2)
    mh = {"n_multihop_bridge_seen_in_train": sum(bridge.values()), "n_multihop_bridge_unseen": sum(not v for v in bridge.values()),
          "arms": {}}
    for arm, fl in files.items():
        per = []
        for p, name in fl:
            rows = [r for r in map(json.loads, open(p)) if name is None or r["arm"] == name]
            seen = [h for r in rows for h, c in zip(r["hits"], r["categories"]) if c == "multihop" and bridge[r["episode_id"]]]
            uns = [h for r in rows for h, c in zip(r["hits"], r["categories"]) if c == "multihop" and not bridge[r["episode_id"]]]
            per.append((sum(seen) / len(seen), sum(uns) / len(uns)))
        mh["arms"][arm] = {"seen_per_seed": [round(x, 3) for x, _ in per], "unseen_per_seed": [round(y, 3) for _, y in per],
                           "seen_mean": round(st.mean(x for x, _ in per), 3), "unseen_mean": round(st.mean(y for _, y in per), 3)}
    res["multihop_bridge_seen_vs_unseen_fresh"] = mh
    res["fresh_primary_subjects_in_train_any_slot"] = len(subjects(sp["fresh"], False) & train_subj)
    res["fresh_primary_subjects_in_train_primary"] = len(subjects(sp["fresh"], False) & train_primary)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
