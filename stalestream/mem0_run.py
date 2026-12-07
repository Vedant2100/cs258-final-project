"""Mem0 baseline driver (STATUS 2026-12-01 Mem0 preregistration; 2026-12-03 audit 2 G1 and G4). Runs inside a Mem0
CPU-only venv (infra/requirements-mem0-<version>-lock.txt), never the locked GPU env; the LLM is our vLLM server over
its OpenAI-compatible endpoint (Mem0 provider "vllm", Mem0's default sampling 0.1 / 0.1), the embedder
BAAI/bge-small-en-v1.5 at the pinned revision on CPU, Qdrant local on-disk and Mem0's SQLite history, one fresh store
per run and one user_id per episode. MEM0_TELEMETRY=False is set before mem0 is imported.

Input: one add() per session, the session's lines exactly as the writer gets them (date header included) as one
user message, the session date in metadata["created_at"]. Nothing from hidden is passed.

Modes:
- matched (both releases): after each session's add(), the store is rendered newest first with timestamps and the
  oldest memories are deleted until the render fits 160 tokens (writer tokenizer). Age (G4): per memory id, the
  session index of its last ADD or UPDATE event returned by add(), ties broken by event order within the session;
  the timestamp shown is that session's date. The final render is the memory (arm m0<ver>_matched).
- unbounded (2.2.1): the store is never pruned. Two arms from the one run: M-unbounded = the final get_all() render,
  newest first by the same age rule, cut to 160 tokens; M-native = search(question) for each of the episode's
  questions, the union ordered by first appearance and rank, cut to 160 tokens and shared by the questions
  (question-privileged).

Footprint per episode: memories and tokens before the cap, LLM calls, events ADD / UPDATE / DELETE / NONE, empty
LLM responses, logged warnings and errors per add(), cap deletes, wall time; and "<think>" in any LLM response.
Network: socket.getaddrinfo and socket.create_connection are wrapped; any posthog host is recorded. Exit 6 if more
than 1% of add() calls logged an error (warnings are counted and reported), if any response held "<think>", or if any posthog lookup or
connection was attempted.

  MEM0_TELEMETRY=False python -m stalestream.mem0_run --episodes val.jsonl --mode matched --version 1.0.11 \\
      --vllm-url http://127.0.0.1:8411/v1 --model Qwen/Qwen3-1.7B --store runs/x/store --out mem.jsonl --limit 20
"""
from __future__ import annotations

import os

os.environ["MEM0_TELEMETRY"] = "False"

import argparse
import json
import logging
import re
import socket
import sys
import time
from pathlib import Path

EMBEDDER = "BAAI/bge-small-en-v1.5"
EMBEDDER_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
NET = {"posthog": [], "hosts": set()}


def _watch_network():
    real_gai, real_cc = socket.getaddrinfo, socket.create_connection

    def gai(host, *a, **k):
        NET["hosts"].add(str(host))
        if "posthog" in str(host).lower():
            NET["posthog"].append(str(host))
        return real_gai(host, *a, **k)

    def cc(addr, *a, **k):
        NET["hosts"].add(str(addr[0]))
        if "posthog" in str(addr[0]).lower():
            NET["posthog"].append(str(addr[0]))
        return real_cc(addr, *a, **k)
    socket.getaddrinfo, socket.create_connection = gai, cc


class Counter(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.n = 0
        self.warnings = 0
        self.msgs = []

    def emit(self, record):
        if record.levelno >= logging.ERROR:
            self.n += 1
        else:
            self.warnings += 1
        if len(self.msgs) < 50:
            self.msgs.append(f"{record.levelname} {record.name}: {record.getMessage()[:300]}")


def session_date(lines):
    from stalestream.baselines import norm_date
    for line in lines:
        if line.startswith("Session date:"):
            return norm_date(line.split(":", 1)[1]) + "T00:00:00+00:00"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--mode", choices=["matched", "unbounded"], required=True)
    ap.add_argument("--version", choices=["2.2.1", "1.0.11"], required=True)
    ap.add_argument("--vllm-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--footprint", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, default=160)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    _watch_network()
    import mem0
    from mem0 import Memory
    from mem0.memory import telemetry
    if telemetry.MEM0_TELEMETRY:
        raise SystemExit("MEM0_TELEMETRY is on")
    from importlib.metadata import version as pkg_version
    if pkg_version("mem0ai") != a.version:
        raise SystemExit(f"mem0ai {pkg_version('mem0ai')} is not {a.version}")
    from stalestream.baselines import n_tokens, truncate
    counter = Counter()
    logging.getLogger("mem0").addHandler(counter)
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    logging.getLogger("mem0").addHandler(sh)
    logging.getLogger("mem0").setLevel(logging.INFO)
    eps = [json.loads(l) for l in a.episodes.open()]
    if a.limit:
        eps = eps[: a.limit]
    a.store.mkdir(parents=True, exist_ok=True)
    cfg = {"llm": {"provider": "vllm", "config": {"model": a.model, "vllm_base_url": a.vllm_url}},
           "embedder": {"provider": "huggingface", "config": {"model": EMBEDDER, "embedding_dims": 384,
                                                              "model_kwargs": {"revision": EMBEDDER_REV, "device": "cpu"}}},
           "vector_store": {"provider": "qdrant", "config": {"collection_name": "m", "path": str(a.store / "qdrant"),
                                                            "embedding_model_dims": 384, "on_disk": True}},
           "history_db_path": str(a.store / "history.db")}
    m = Memory.from_config(cfg)
    real_gen = m.llm.generate_response
    llm_log = {"calls": 0, "empty": 0, "think": 0}

    def gen(*x, **k):
        llm_log["calls"] += 1
        r = real_gen(*x, **k)
        if not r or not str(r).strip():
            llm_log["empty"] += 1
        if "<think>" in str(r):
            llm_log["think"] += 1
        return r
    m.llm.generate_response = gen
    v1 = a.version == "1.0.11"

    def all_mem(uid):
        r = m.get_all(user_id=uid, limit=100000) if v1 else m.get_all(filters={"user_id": uid}, top_k=100000)
        return r["results"] if isinstance(r, dict) else r

    def search(uid, q):
        r = m.search(q, user_id=uid, limit=20) if v1 else m.search(q, filters={"user_id": uid}, top_k=20)
        return r["results"] if isinstance(r, dict) else r

    rows, foot = [], []
    adds = adds_err = 0
    arm = f"mem0_{a.version}_{a.mode}{a.tag}"
    for ep in eps:
        t0 = time.time()
        uid = ep["episode_id"]
        age, dates, order = {}, [], 0
        ev = {"ADD": 0, "UPDATE": 0, "DELETE": 0, "NONE": 0}
        cap_deletes, pre_cap = 0, []

        def render(mems):
            ms = sorted(mems, key=lambda x: age.get(x["id"], (-1, -1)), reverse=True)
            return ms, "\n".join(f"[{dates[age[x['id']][0]][:10] if x['id'] in age else '?'}] {x['memory']}" for x in ms)
        for s, lines in enumerate(ep["sessions"]):
            d = session_date(lines)
            dates.append(d or "")
            before = counter.n
            res = m.add([{"role": "user", "content": "\n".join(lines)}], user_id=uid,
                        metadata={"created_at": d} if d else None)
            adds += 1
            adds_err += counter.n > before
            for e in (res.get("results", []) if isinstance(res, dict) else res):
                kind = e.get("event", "NONE")
                ev[kind] = ev.get(kind, 0) + 1
                if kind in ("ADD", "UPDATE"):
                    age[e["id"]] = (s, order)
                    order += 1
                elif kind == "DELETE":
                    age.pop(e["id"], None)
            if a.mode == "matched":
                ms, txt = render(all_mem(uid))
                pre_cap.append({"memories": len(ms), "tokens": n_tokens(txt)})
                while ms and n_tokens(txt) > a.budget:
                    m.delete(ms[-1]["id"])
                    age.pop(ms[-1]["id"], None)
                    cap_deletes += 1
                    ms, txt = render(all_mem(uid))
                if n_tokens(txt) > a.budget:
                    raise SystemExit(f"{uid} session {s}: matched render above the budget after pruning")
        ms, txt = render(all_mem(uid))
        fp = {"episode_id": uid, "events": ev, "cap_deletes": cap_deletes, "pre_cap": pre_cap,
              "final_memories": len(ms), "final_tokens_uncut": n_tokens(txt), "seconds": round(time.time() - t0, 1)}
        if a.mode == "matched":
            rows.append({"episode_id": uid, "arm": arm, "memory": txt})
        else:
            rows.append({"episode_id": uid, "arm": f"mem0_{a.version}_unbounded{a.tag}", "memory": truncate(txt, a.budget)})
            seen, out = set(), []
            for q in ep["questions"]:
                for x in search(uid, q):
                    if x["id"] not in seen:
                        seen.add(x["id"])
                        out.append(x)
            nat = "\n".join(f"[{dates[age[x['id']][0]][:10] if x['id'] in age else '?'}] {x['memory']}" for x in out)
            rows.append({"episode_id": uid, "arm": f"mem0_{a.version}_native{a.tag}", "memory": truncate(nat, a.budget)})
        foot.append(fp)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"version": a.version, "mode": a.mode, "model": a.model, "episodes": len(eps), "adds": adds,
               "adds_with_logged_error": adds_err, "logged_warnings": counter.warnings, "failure_rate": round(adds_err / max(1, adds), 4),
               "llm": llm_log, "posthog_attempts": NET["posthog"], "hosts": sorted(NET["hosts"]),
               "logged_samples": counter.msgs[:20],
               "events_total": {k: sum(x["events"].get(k, 0) for x in foot) for k in ("ADD", "UPDATE", "DELETE", "NONE")},
               "cap_deletes_total": sum(x["cap_deletes"] for x in foot)}
    with a.footprint.open("w") as f:
        f.write(json.dumps({"summary": summary, "episodes": foot}) + "\n")
    print(json.dumps(summary))
    bad = summary["failure_rate"] > 0.01 or llm_log["think"] > 0 or NET["posthog"]
    sys.exit(6 if bad else 0)


if __name__ == "__main__":
    main()
