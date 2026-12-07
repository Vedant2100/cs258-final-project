"""LoCoMo report (STATUS 2026-12-01 preregistration, audit 2 G1; CPU only, read-only; run with a Python that has
nltk, numpy and regex: a CPU-only venv built from infra/requirements-cpu-locomo.txt, e.g.
~/stalestream-data/cpu_venv; never the locked GPU env).

Scoring: the official `eval_question_answering` (task_eval/evaluation.py @ 3eb6f2c, sha-pinned) with its helpers
(normalize_answer, f1_score, f1, `ps = PorterStemmer()`), executed verbatim from the file; only those nodes run (the
file imports bert_score at top). Stated fix: category-5 rows carry `adversarial_answer` instead of `answer`; the
official function reads `str(line['answer'])` before branching on the category, and the category-5 score does not
use it, so the row's adversarial answer is passed as `answer`.

Arms: no_memory, untrained and fit_terse with 3 runs each (pseudo-seeds), GRPO / DPO / iterDPO / RFT s0-s2,
locomo_full_context (reference, one run, no CI). Statistics: two-stage cluster bootstrap (seeds or runs within arm;
conversations; questions within the resampled conversations), 4,000 draws, seed 0; question-level bootstrap as
secondary (labelled as ignoring clustering). Floor rule: an arm is above the floor only if its F1 − no_memory CI
excludes 0. Comparisons per category and overall (question-averaged and category-averaged, the latter with its own
cluster bootstrap over the mean of the five category means): each arm − no_memory,
GRPO − fit_terse, GRPO − untrained. One question per reader call: there is no answer list, so the §4 Phi parse
rule (phi_parsed) does not apply; both readers are reported on all questions.

  ~/stalestream-data/cpu_venv/bin/python -m stalestream.locomo_report --runs runs --data locomo10.json --evaluation evaluation.py --out locomo.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import statistics as st
from pathlib import Path

EVAL_SHA = "8e3be5d57ff2ff9ec5cd05939592f468c5f3f1fd95d13e431932bdf6bf0fd6fd"
KEEP = {"normalize_answer", "f1_score", "f1", "eval_question_answering"}
GROUPS = {"GRPO": "grpo_s{}", "DPO": "dpo_s{}", "iterDPO": "iterdpo_s{}", "RFT": "rft_s{}"}


def official(path: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EVAL_SHA:
        raise SystemExit(f"{path}: sha256 differs from the pinned evaluation.py")
    tree = ast.parse(raw.decode())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in KEEP)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "ps" for t in n.targets))]
    head = ast.parse("import regex\nimport string\nimport numpy as np\nfrom collections import Counter\n"
                     "from typing import List\nfrom nltk.stem import PorterStemmer\n").body
    ns = {}
    exec(compile(ast.Module(body=head + keep, type_ignores=[]), str(path), "exec"), ns)
    if len([n for n in keep if isinstance(n, ast.FunctionDef)]) != len(KEEP):
        raise SystemExit("evaluation.py: an official function is missing")
    return ns["eval_question_answering"]


def scores(evq, row, qa):
    lines = []
    for pred, q in zip(row["preds"], qa):
        ans = q["answer"] if "answer" in q else q["adversarial_answer"]
        lines.append({"prediction": pred, "answer": ans, "category": q["category"], "evidence": []})
    s, _, _ = evq(lines)
    return [float(x) for x in s]


def load(path, arm, evq, qa_by_ep):
    out = {}
    for r in map(json.loads, open(path)):
        if r["arm"] == arm:
            qa = qa_by_ep[r["episode_id"]]
            if len(r["preds"]) != len(qa):
                raise SystemExit(f"{path} {arm} {r['episode_id']}: prediction count differs")
            out[r["episode_id"]] = scores(evq, r, qa)
    return out


def mean_of(files, convs, qsel):
    v = [st.mean([f[c][j] for c in convs for j in qsel[c]]) for f in files]
    return st.mean(v)


def cluster_boot(A, B, convs, qidx, n=4000):
    rng = random.Random(0)
    bs = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]
        sb = [rng.choice(B) for _ in B]
        cs = [rng.choice(convs) for _ in convs]
        sel = [(c, [rng.choice(qidx[c]) for _ in qidx[c]]) for c in cs]
        def m(F):
            return st.mean(st.mean([f[c][j] for c, js in sel for j in js]) for f in F)
        bs.append(m(sa) - m(sb))
    bs.sort()
    return bs[int(.025 * n)], bs[int(.975 * n) - 1]


def cat_avg(F, sel, cat):
    return st.mean(st.mean(st.mean(v) for v in [[f[c][j] for c, js in sel for j in js if cat[c][j] == k] for k in sorted({cat[c][j] for c, js in sel for j in js})] if v) for f in F)


def cluster_boot_catavg(A, B, convs, qidx, cat, n=4000):
    rng = random.Random(0)
    bs = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]
        sb = [rng.choice(B) for _ in B]
        cs = [rng.choice(convs) for _ in convs]
        sel = [(c, [rng.choice(qidx[c]) for _ in qidx[c]]) for c in cs]
        bs.append(cat_avg(sa, sel, cat) - cat_avg(sb, sel, cat))
    bs.sort()
    return bs[int(.025 * n)], bs[int(.975 * n) - 1]


def question_boot(A, B, keys, n=4000):
    rng = random.Random(0)
    bs = []
    for _ in range(n):
        sa = [rng.choice(A) for _ in A]
        sb = [rng.choice(B) for _ in B]
        ks = [rng.choice(keys) for _ in keys]
        bs.append(st.mean(st.mean(f[c][j] for c, j in ks) for f in sa) - st.mean(st.mean(f[c][j] for c, j in ks) for f in sb))
    bs.sort()
    return bs[int(.025 * n)], bs[int(.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="locomo10.json (sha-pinned)")
    ap.add_argument("--evaluation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    evq = official(a.evaluation)
    raw = json.loads(a.data.read_text())
    qa_by_ep = {f"locomo_{c['sample_id']}": c["qa"] for c in raw}
    convs = sorted(qa_by_ep)
    R = a.runs / "ext" / "locomo"
    out = {}
    for rd in ("qwen", "phi"):
        k = {i: R / f"eval_k{i}_{rd}.jsonl" for i in (1, 2, 3)}
        G = {g: [load(k[i], g, evq, qa_by_ep) for i in (1, 2, 3)] for g in ("no_memory", "untrained", "fit_terse")}
        for g, pat in GROUPS.items():
            G[g] = [load(k[1], pat.format(s), evq, qa_by_ep) for s in range(3)]
        G["locomo_full_context"] = [load(k[1], "locomo_full_context", evq, qa_by_ep)]
        for g, v in G.items():
            for f in v:
                if sorted(f) != convs:
                    raise SystemExit(f"{rd} {g}: conversation set differs")
        cats = sorted({q["category"] for c in convs for q in qa_by_ep[c]})
        res = {"arms": {}, "diffs": {}}
        slices = {"overall": None, **{f"cat{c}": c for c in cats}}
        for g, v in G.items():
            res["arms"][g] = {}
            for name, cat in slices.items():
                qsel = {c: [j for j, q in enumerate(qa_by_ep[c]) if cat is None or q["category"] == cat] for c in convs}
                res["arms"][g][name] = {"per_run": [round(mean_of([f], convs, qsel), 4) for f in v],
                                        "mean": round(mean_of(v, convs, qsel), 4)}
            res["arms"][g]["category_averaged"] = round(st.mean(res["arms"][g][f"cat{c}"]["mean"] for c in cats), 4)
        pairs = [(g, "no_memory") for g in G if g not in ("no_memory", "locomo_full_context")]
        pairs += [("GRPO", "fit_terse"), ("GRPO", "untrained")]
        for x, y in pairs:
            for name, cat in slices.items():
                qsel = {c: [j for j, q in enumerate(qa_by_ep[c]) if cat is None or q["category"] == cat] for c in convs}
                cv = [c for c in convs if qsel[c]]
                d = mean_of(G[x], cv, qsel) - mean_of(G[y], cv, qsel)
                lo, hi = cluster_boot(G[x], G[y], cv, qsel)
                row = {"d": round(d, 4), "ci_cluster": [round(lo, 4), round(hi, 4)], "n_q": sum(len(qsel[c]) for c in cv)}
                if name == "overall":
                    keys = [(c, j) for c in cv for j in qsel[c]]
                    ql, qh = question_boot(G[x], G[y], keys)
                    row["ci_question_level_ignores_clustering"] = [round(ql, 4), round(qh, 4)]
                res["diffs"][f"{x} - {y} ({name})"] = row
            qall = {c: list(range(len(qa_by_ep[c]))) for c in convs}
            cat = {c: [q["category"] for q in qa_by_ep[c]] for c in convs}
            full = [(c, qall[c]) for c in convs]
            lo, hi = cluster_boot_catavg(G[x], G[y], convs, qall, cat)
            res["diffs"][f"{x} - {y} (category_averaged)"] = {"d": round(cat_avg(G[x], full, cat) - cat_avg(G[y], full, cat), 4),
                                                              "ci_cluster": [round(lo, 4), round(hi, 4)], "n_q": sum(map(len, qall.values()))}
        res["floor"] = {x: res["diffs"][f"{x} - no_memory (overall)"]["ci_cluster"][0] > 0 for x, _ in pairs if _ == "no_memory"}
        out[rd] = res
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({rd: out[rd]["floor"] for rd in out}, indent=1))


if __name__ == "__main__":
    main()
