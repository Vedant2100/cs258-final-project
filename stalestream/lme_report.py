"""LongMemEval-oracle report (STATUS 2026-11-24 preregistration with A1-A5; 2026-12-03 audit 2 G1, G7; CPU only).

report: from runs/ext/lme_oracle/judged.jsonl (Qwen3-32B-AWQ judge with the official per-type templates) and the
memory files. Arms: no_memory, untrained and fit_terse with 3 runs each (pseudo-seeds: the k1, k2, k3 reader calls);
GRPO / DPO / iterDPO / RFT s0-s2 (k1 call); lme_full_context, a reference without a CI. Per reader (Qwen3-4B primary;
Phi-3.5 on the questions parsed by every compared file, phi_parsed.parsed_ids; for Qwen3-4B the same parsed-only
comparisons are reported alongside as diffs_parsed, advisor 2026-12-06): judge accuracy overall and
task-averaged, per type, abstention (30) separately; EM and two-way containment secondary. Comparisons, two-level
(runs or seeds within arm, questions jointly, 4,000 draws, seed 0): GRPO − fit_terse and GRPO − untrained overall
(primary); DPO / iterDPO / RFT − fit_terse (secondary); every writer arm − no_memory for the floor rule (if no writer
arm's CI against no_memory excludes 0 overall: "floor", no method ranking). Per type: memory tokens (the reader's count, k1 Qwen3-4B call), and for
knowledge-update, single-session-user, -assistant and temporal questions with a short gold (<= 5 words) the share of
answerable questions whose gold string is in the final memory (normalized containment), an upper bound.

audit: the preregistered judge audit sheet. 60 judge decisions, 10 per type, drawn (seed 0) from the writer arms
and lme_full_context, both readers; shuffled; the sheet shows only question, gold or rubric and the answer (no arm,
reader, type or verdict); the key is written to a separate file. Labelled by the advisor or a fresh subagent with
the preregistered rubric; agreement >= 0.85 keeps the judge primary, else containment becomes primary.

  python -m stalestream.lme_report report --runs runs --data data/lme_all --out lme.json
  python -m stalestream.lme_report audit --runs runs --data data/lme_all --sheet sheet.jsonl --key key.jsonl
  python -m stalestream.lme_report agree --key key.jsonl --labels labels.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from .long_report import boot
from .phi_parsed import parsed_ids
from .reader import normalize

TRAINED = {"GRPO": "grpo_s{}", "DPO": "dpo_s{}", "iterDPO": "iterdpo_s{}", "RFT": "rft_s{}"}
SHORT_TYPES = {"knowledge-update", "single-session-user", "single-session-assistant", "temporal-reasoning"}


def load_judged(R):
    out = {}
    for r in map(json.loads, open(R / "judged.jsonl")):
        tag = Path(r["source"]).stem.replace("eval_", "")
        out.setdefault((tag, r["arm"]), {})[r["episode_id"]] = r
    return out


def groups(J, rd):
    G = {"no_memory": [J[(f"k{k}_{rd}", "no_memory")] for k in (1, 2, 3)],
         "untrained": [J[(f"k{k}_{rd}", "prompted_1.7b")] for k in (1, 2, 3)],
         "fit_terse": [J[(f"k{k}_{rd}", "prompted_1.7b_fit_terse")] for k in (1, 2, 3)],
         "lme_full_context": [J[(f"k1_{rd}", "lme_full_context")]]}
    for g, pat in TRAINED.items():
        G[g] = [J[(f"k1_{rd}", pat.format(s))] for s in range(3)]
    return G


def diff(A, B, ids, key="judge"):
    ea = [{i: float(f[i][key]) for i in ids} for f in A]
    eb = [{i: float(f[i][key]) for i in ids} for f in B]
    d = st.mean(st.mean(x.values()) for x in ea) - st.mean(st.mean(x.values()) for x in eb)
    lo, hi = boot(ea, eb, ids)
    return {"d": round(d, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(ids)}


def report(a):
    R = a.runs / "ext" / "lme_oracle"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "lme_all_both.jsonl"))}
    ids = sorted(eps)
    typ = {e: eps[e]["hidden"]["lme_type"] for e in ids}
    abs_ = {e for e in ids if eps[e]["hidden"]["lme_question_id"].endswith("_abs")}
    J = load_judged(R)
    out = {}
    for rd in ("qwen", "phi"):
        G = groups(J, rd)
        for g, v in G.items():
            for f in v:
                if sorted(f) != ids:
                    raise SystemExit(f"{rd} {g}: question set differs from the data")
        res = {"arms": {}, "diffs": {}}
        for g, v in G.items():
            per = []
            for f in v:
                by = {}
                for e in ids:
                    if e not in abs_:
                        by.setdefault(typ[e], []).append(f[e]["judge"])
                per.append({"judge_overall": round(st.mean(f[e]["judge"] for e in ids), 4),
                            "judge_task_avg": round(st.mean(st.mean(v_) for v_ in by.values()), 4),
                            "per_type": {t: round(st.mean(v_), 4) for t, v_ in sorted(by.items())},
                            "abstention": round(st.mean(f[e]["judge"] for e in abs_), 4) if abs_ else None,
                            "em": round(st.mean(f[e]["em"] for e in ids), 4),
                            "contain": round(st.mean(f[e]["contain"] for e in ids), 4),
                            "parse_fail": round(1 - st.mean(f[e].get("list_parsed", True) for e in ids), 4)})
            res["arms"][g] = per
        writers = ["untrained", "fit_terse", *TRAINED]
        pairs = [("GRPO", "fit_terse"), ("GRPO", "untrained"), ("DPO", "fit_terse"), ("iterDPO", "fit_terse"),
                 ("RFT", "fit_terse")] + [(w, "no_memory") for w in writers]
        for x, y in pairs:
            use = parsed_ids(G[x] + G[y]) if rd == "phi" else ids
            res["diffs"][f"{x} - {y}"] = diff(G[x], G[y], use)
            if rd == "qwen":
                res.setdefault("diffs_parsed", {})[f"{x} - {y}"] = diff(G[x], G[y], parsed_ids(G[x] + G[y]))
        res["floor"] = not any(res["diffs"][f"{w} - no_memory"]["ci"][0] > 0 for w in writers)
        out[rd] = res
    mems = {}
    for p in sorted(R.glob("mem_*.jsonl")):
        name = p.stem.replace("mem_", "")
        mems[name] = {r["episode_id"]: r["memory"] for r in map(json.loads, open(p))}
    tokens = {}
    for (tag, arm), f in J.items():
        if tag == "k1_qwen":
            tokens[arm] = {t: round(st.mean(f[e].get("memory_tokens") or 0 for e in ids if typ[e] == t), 1)
                           for t in sorted(set(typ.values()))}
    bounds = {"memory_tokens_mean_k1_qwen": tokens, "gold_in_memory": {}}
    for name, m in mems.items():
        hit = {}
        for e in ids:
            t = typ[e]
            gold = eps[e]["hidden"]["answers"][0]
            if t in SHORT_TYPES and e not in abs_ and len(gold.split()) <= 5:
                hit.setdefault(t, []).append(normalize(gold) in normalize(m[e]))
        bounds["gold_in_memory"][name] = {t: [round(st.mean(v), 4), len(v)] for t, v in sorted(hit.items())}
    out["memory"] = bounds
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({rd: {"floor": out[rd]["floor"], "GRPO - fit_terse": out[rd]["diffs"]["GRPO - fit_terse"],
                           "GRPO - untrained": out[rd]["diffs"]["GRPO - untrained"]} for rd in ("qwen", "phi")}, indent=1))


def audit(a):
    R = a.runs / "ext" / "lme_oracle"
    eps = {e["episode_id"]: e for e in map(json.loads, open(a.data / "lme_all_both.jsonl"))}
    rows = [r for r in map(json.loads, open(R / "judged.jsonl")) if r["arm"] != "no_memory"]
    rng = random.Random(0)
    pick = []
    for t in sorted({e["hidden"]["lme_type"] for e in eps.values()}):
        pool = [r for r in rows if eps[r["episode_id"]]["hidden"]["lme_type"] == t]
        pick += rng.sample(pool, 10)
    rng.shuffle(pick)
    with a.sheet.open("w") as fs, a.key.open("w") as fk:
        for i, r in enumerate(pick):
            h = eps[r["episode_id"]]["hidden"]
            fs.write(json.dumps({"item": i, "question": h["lme_question"], "gold_or_rubric": h["lme_answer"], "answer": r["pred"]}) + "\n")
            fk.write(json.dumps({"item": i, "episode_id": r["episode_id"], "arm": r["arm"], "source": r["source"],
                                 "type": h["lme_type"], "judge": r["judge"]}) + "\n")
    print(json.dumps({"items": len(pick)}))


def agree(a):
    key = {r["item"]: r for r in map(json.loads, open(a.key))}
    lab = {r["item"]: r["label"] if "label" in r else r["correct"] for r in map(json.loads, open(a.labels))}
    if sorted(lab) != sorted(key):
        raise SystemExit("labels do not cover every audit item")
    hits = [bool(lab[i]) == bool(key[i]["judge"]) for i in key]
    rate = st.mean(hits)
    print(json.dumps({"items": len(hits), "agreement": round(rate, 4), "judge_primary": rate >= 0.85,
                      "per_type": {t: round(st.mean(h for i, h in zip(key, hits) if key[i]["type"] == t), 4)
                                   for t in sorted({k["type"] for k in key.values()})},
                      "disagreements": [{"item": i, "label": bool(lab[i]), "judge": bool(key[i]["judge"]),
                                         "type": key[i]["type"], "arm": key[i]["arm"]}
                                        for i, h in zip(key, hits) if not h]}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    u = sub.add_parser("audit")
    u.add_argument("--runs", type=Path, required=True)
    u.add_argument("--data", type=Path, required=True)
    u.add_argument("--sheet", type=Path, required=True)
    u.add_argument("--key", type=Path, required=True)
    g = sub.add_parser("agree")
    g.add_argument("--key", type=Path, required=True)
    g.add_argument("--labels", type=Path, required=True)
    a = ap.parse_args()
    {"report": report, "audit": audit, "agree": agree}[a.cmd](a)


if __name__ == "__main__":
    main()
