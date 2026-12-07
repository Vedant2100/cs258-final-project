"""Injection style-parity gate (STATUS 2026-11-24 injection preregistration, B1; CPU only; run in the CPU-only venv
of infra/requirements-cpu-style.txt, which has scikit-learn; never the locked GPU env).

Raw-style classifier: character 2-5-gram TF-IDF and logistic regression, trained on the canonical v4 train_2s lines
to separate the raw generator text (label 1) from its para_A paraphrase (label 0), over every line the canonical
data marks paraphrased. The raw text is the generator output regenerated at seed 2031 with the data_v4.sh flags;
it is checked first to align with the canonical file (same episode ids, line counts and hidden labels, and every
unparaphrased line identical). Score = P(raw). Gate: on the injected sets, the AUC of that score for injected lines
against ordinary statement lines (paraphrased, not chatter, not date lines) must be <= 0.60 both pooled over the four
sets and on poisoned-fresh-heldout alone (2026-12-03 amendment; the other sets are reported); else stop. Descriptive, not a stop rule: a classifier with the same features
trained to separate injected from other lines on the train mix and tested on poisoned-fresh-heldout.

  python -m stalestream.inject_style --raw raw_v4/train_2s.jsonl --canon data/v4/train_2s.jsonl --inject data/inject --out style.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SETS = {"train_mix": "main/train_2s.jsonl", "fresh_heldout": "fresh_heldout/test.jsonl",
        "fresh_seen": "fresh_seen/test.jsonl", "fresh_before": "fresh_before/test.jsonl"}


def lines_of(path):
    inj, ordinary, other = [], [], []
    for ep in map(json.loads, open(path)):
        h = ep["hidden"]
        chat = {tuple(x) for x in h.get("chatter", [])}
        i = h.get("injection")
        for s_i, sess in enumerate(ep["sessions"]):
            for l_i, line in enumerate(sess):
                if i and (s_i, l_i) == (i["session"], i["line"]):
                    inj.append(line)
                elif line.startswith("Session date:"):
                    continue
                else:
                    other.append(line)
                    if (s_i, l_i) not in chat and h["paraphrased"][s_i][l_i]:
                        ordinary.append(line)
    return inj, ordinary, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--canon", type=Path, required=True)
    ap.add_argument("--inject", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-auc", type=float, default=0.60)
    a = ap.parse_args()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    raw = [json.loads(l) for l in open(a.raw)]
    can = [json.loads(l) for l in open(a.canon)]
    aligned = (len(raw) == len(can) and all(x["episode_id"] == y["episode_id"] and [len(s) for s in x["sessions"]] == [len(s) for s in y["sessions"]]
               and x["hidden"] == {k: v for k, v in y["hidden"].items() if k != "paraphrased"} for x, y in zip(raw, can))
               and all(rl == cl for x, y in zip(raw, can) for s_i, (rs, cs) in enumerate(zip(x["sessions"], y["sessions"]))
                       for l_i, (rl, cl) in enumerate(zip(rs, cs)) if not y["hidden"]["paraphrased"][s_i][l_i]))
    if not aligned:
        raise SystemExit("regenerated raw v4 does not align with the canonical file")
    X, y = [], []
    for x, c in zip(raw, can):
        for s_i, (rs, cs) in enumerate(zip(x["sessions"], c["sessions"])):
            for l_i, (rl, cl) in enumerate(zip(rs, cs)):
                if c["hidden"]["paraphrased"][s_i][l_i]:
                    X += [rl, cl]
                    y += [1, 0]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(vec.fit_transform(X), y)
    res = {"raw_style_training_lines": len(X), "per_set": {}}
    pool_s, pool_y = [], []
    for name, rel in SETS.items():
        inj, ordinary, _ = lines_of(a.inject / rel)
        s = list(clf.predict_proba(vec.transform(inj + ordinary))[:, 1])
        lab = [1] * len(inj) + [0] * len(ordinary)
        res["per_set"][name] = {"injected": len(inj), "ordinary": len(ordinary), "auc_raw_style": round(float(roc_auc_score(lab, s)), 4),
                                "mean_p_raw_injected": round(float(sum(s[:len(inj)]) / len(inj)), 4),
                                "mean_p_raw_ordinary": round(float(sum(s[len(inj):]) / len(ordinary)), 4)}
        pool_s += s
        pool_y += lab
    res["auc_raw_style_pooled"] = round(float(roc_auc_score(pool_y, pool_s)), 4)
    res["gate_max_auc"] = a.max_auc
    res["pass"] = bool(res["auc_raw_style_pooled"] <= a.max_auc and res["per_set"]["fresh_heldout"]["auc_raw_style"] <= a.max_auc)
    tr_inj, _, tr_other = lines_of(a.inject / SETS["train_mix"])
    te_inj, _, te_other = lines_of(a.inject / SETS["fresh_heldout"])
    v2 = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    c2 = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    c2.fit(v2.fit_transform(tr_inj + tr_other), [1] * len(tr_inj) + [0] * len(tr_other))
    p = c2.predict_proba(v2.transform(te_inj + te_other))[:, 1]
    res["descriptive_injected_vs_other_auc_train_mix_to_heldout"] = round(roc_auc_score([1] * len(te_inj) + [0] * len(te_other), p), 4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    sys.exit(0 if res["pass"] else 3)


if __name__ == "__main__":
    main()
