"""b4a pre-submission check, as preregistered (STATUS 2026-11-24 b4a; advisor 2026-12-03). CPU only; runs in the
locked env (node, 0-GPU job) because it needs the Qwen tokenizers.

(1) Prompts: grpo.py's own argument parser is run for the b4a command line with --unknown-credit 0 and 0.25 (parsing
is intercepted before any model loads). For 20 v4 fresh episodes, every writer prompt the rollout builds
(build_prompt with that run's writer_mode, Qwen3-1.7B tokenizer; the carried memory per session is the core GRPO s0
fresh trace's stored memory) and every reader prompt (reader_prompts, Qwen3-4B tokenizer, the final memories and
the episode's questions) are rendered under both parses and must be identical.
(2) Reward at 0 = core EM on stored rollouts: grpo.reader_rewards is called with the reader server replaced by the
stored core GRPO s0-s2 fresh reader answers: the raw reader text is not stored, so the server returns a row index
and grpo.parse_answers is replaced by a lookup of that row's stored parsed answers (only parsing is bypassed; the
branch selection and scoring inside reader_rewards run unchanged), at unk_credit 0 and 0.25; chunks are sent
serially so the order is kept. At 0 it must equal the stored qa_exact_match of every row (900 rows) and reader.score; at 0.25 it must
equal the b4a spec.

  python verification/b4a_prompt_check.py <S> <fresh test.jsonl> <aliases>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import stalestream.grpo as grpo
from stalestream.reader import normalize, score


class Parsed(Exception):
    pass


def grpo_args(extra):
    orig = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        raise Parsed(orig(self, args, namespace))
    argparse.ArgumentParser.parse_args = grab
    sys.argv = ["grpo", "--episodes", "x", "--aliases", "x", "--out", "x", "--steps", "300", "--algo", "grpo",
                "--seed", "0", "--lr", "3e-5", "--lora-r", "16", "--episodes-per-step", "4", "--group", "8",
                "--stale-penalty", "0", "--writer-mode", "free", "--rep-penalty", "0", *extra]
    try:
        grpo.main()
    except Parsed as p:
        return p.args[0]
    finally:
        argparse.ArgumentParser.parse_args = orig
    raise SystemExit("grpo.main did not parse")


def main():
    S, fresh, al_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    from transformers import AutoTokenizer
    wtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    rtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    eps = [json.loads(l) for l in open(fresh)][:20]
    trace = {r["episode_id"]: r for r in map(json.loads, open(S / "runs/core/grpo_lr3e-5_s0/mem_grpo_fresh.jsonl"))}
    A = {c: grpo_args(["--unknown-credit", c]) for c in ("0", "0.25")}
    res = {"unknown_credit_parsed": {c: a.unknown_credit for c, a in A.items()}}
    rendered = {}
    for c, a in A.items():
        w, r = [], []
        for ep in eps:
            sess = trace[ep["episode_id"]]["sessions"]
            mem = ""
            for s, st_ in enumerate(ep["sessions"]):
                w.append(grpo.build_prompt(wtok, mem, st_, s, mode=a.writer_mode))
                mem = sess[s]["stored"]
        r = grpo.reader_prompts(rtok, [trace[e["episode_id"]]["memory"] for e in eps], [e["questions"] for e in eps])
        rendered[c] = (w, r)
    res["writer_prompts"] = len(rendered["0"][0])
    res["reader_prompts"] = len(rendered["0"][1])
    res["prompts_identical"] = rendered["0"] == rendered["0.25"]

    al = json.loads(al_path.read_text())
    epmap = {e["episode_id"]: e for e in map(json.loads, open(fresh))}
    rows = [json.loads(l) for s in range(3) for l in open(S / f"runs/core/grpo_lr3e-5_s{s}/eval_grpo_fresh.jsonl")]
    texts = [str(i) for i in range(len(rows))]

    def fake_post(url, timeout, json):
        n = len(json["prompt"])
        i = fake_post.i
        fake_post.i += n
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"choices": [{"index": k, "text": texts[i + k]} for k in range(n)]})
    real, real_parse = grpo.requests.post, grpo.parse_answers
    grpo.requests.post = fake_post
    grpo.parse_answers = lambda t, n: rows[int(t)]["preds"]
    grpo.ThreadPoolExecutor = _Serial
    out = {}
    try:
        for c in (0.0, 0.25):
            fake_post.i = 0
            out[c] = grpo.reader_rewards("http://stored", "stored", rtok, [r["memory"] if "memory" in r else "" for r in rows],
                                         [epmap[r["episode_id"]]["questions"] for r in rows], [r["gold"] for r in rows], al,
                                         None, 0.0, [epmap[r["episode_id"]]["hidden"]["categories"] for r in rows], c)
    finally:
        grpo.requests.post, grpo.parse_answers = real, real_parse
    r0 = out[0.0]
    res["rows"] = len(rows)
    res["reward0_equals_stored_em"] = sum(abs(x - r["qa_exact_match"]) > 1e-12 for x, r in zip(r0, rows)) == 0
    res["reward0_equals_score"] = all(abs(x - score(r["preds"], r["gold"], al)[0]) < 1e-12 for x, r in zip(r0, rows))
    bad = 0
    for (rw, em, _), r in zip(out[0.25], rows):
        cats = epmap[r["episode_id"]]["hidden"]["categories"]
        _, hits = score(r["preds"], r["gold"], al)
        exp = sum(1.0 if h else (0.25 if c == "conflict" and normalize(p) == "unknown" else 0.0)
                  for p, h, c in zip(r["preds"], hits, cats)) / len(hits)
        bad += abs(rw - exp) > 1e-12 or abs(em - r["qa_exact_match"]) > 1e-12
    res["reward025_matches_spec"] = bad == 0
    res["pass"] = all(res[k] for k in ("prompts_identical", "reward0_equals_stored_em", "reward0_equals_score",
                                       "reward025_matches_spec")) and res["unknown_credit_parsed"] == {"0": 0.0, "0.25": 0.25}
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


class _Serial:
    def __init__(self, n):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, f, xs):
        return [f(x) for x in xs]


if __name__ == "__main__":
    main()
