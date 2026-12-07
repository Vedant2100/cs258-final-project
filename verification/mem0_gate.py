"""Mem0 gate check (STATUS 2026-12-01 Mem0 preregistration; 2026-12-03 audit 2 G4). Reads the gate run directory.

Checks, per run (1.0.11 matched, 2.2.1 matched, 2.2.1 unbounded on 20 val episodes, Qwen3-1.7B backend):
- every episode stored memories (final memory non-empty) or its run logged an empty extraction (LLM empty responses
  or zero ADD events for that episode are listed);
- dates survive: every rendered memory line starts with a [YYYY-MM-DD] that is one of that episode's session dates
  (the unbounded and native renders are head-cut at 160 tokens, so their last line may be partial and is skipped);
- matched renders are <= 160 tokens after every session (the driver aborts otherwise; here the final render and
  every pre-cap record are checked to exist);
- no "<think>" in any LLM response; logged-error rate <= 1% of add() calls; no posthog lookup or connection in the
  driver, and no posthog line in the job's ss log;
- 2.2.1 runs as designed (2026-12-03 amendment): no "BM25 keyword search disabled", "Failed to load spaCy" or
  "fastembed not installed" in its logs;
- G4 hand check: one UPDATE event of the 1.0.11 run is printed with its episode and session so that the age rule can
  be checked by hand against the stored render.
Prints one JSON line; exit 0 only if every check passes.

  python verification/mem0_gate.py runs/ext/mem0_gate data/v4/val.jsonl
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stalestream.mem0_run import session_date

R, EP = Path(sys.argv[1]), Path(sys.argv[2])
eps = {e["episode_id"]: e for e in map(json.loads, open(EP))}
res, ok = {}, True
for v, mode in (("1.0.11", "matched"), ("2.2.1", "matched"), ("2.2.1", "unbounded")):
    key = f"{v}_{mode}"
    fp = json.loads((R / f"footprint_gate_{v}_{mode}.jsonl").read_text())
    s, per = fp["summary"], {x["episode_id"]: x for x in fp["episodes"]}
    mem = [json.loads(l) for l in open(R / f"mem_gate_{v}_{mode}.jsonl")]
    empty = [r["episode_id"] for r in mem if not r["memory"].strip()]
    unexplained = [e for e in empty if per[e]["events"].get("ADD", 0) > 0]
    bad_dates = 0
    for r in mem:
        dates = {session_date(s_)[:10] for s_ in eps[r["episode_id"]]["sessions"]}
        lines = r["memory"].splitlines()
        for i, line in enumerate(lines):
            m = re.match(r"\[(\d{4}-\d{2}-\d{2})\] ", line)
            if not m and mode == "unbounded" and i == len(lines) - 1:
                continue
            bad_dates += not (m and m.group(1) in dates)
    res[key] = {"episodes": len(per), "empty_final": len(empty), "empty_with_adds": unexplained, "lines_without_session_date": bad_dates,
                "failure_rate": s["failure_rate"], "think": s["llm"]["think"], "llm_calls": s["llm"]["calls"],
                "llm_empty": s["llm"]["empty"], "posthog": s["posthog_attempts"], "events": s["events_total"],
                "cap_deletes": s["cap_deletes_total"], "max_pre_cap_tokens": max((p["tokens"] for x in fp["episodes"] for p in x["pre_cap"]), default=0)}
    ok &= (not unexplained and bad_dates == 0 and s["failure_rate"] <= 0.01 and s["llm"]["think"] == 0 and not s["posthog_attempts"])
    if mode == "matched":
        ok &= all(len(x["pre_cap"]) == len(eps[x["episode_id"]]["sessions"]) for x in fp["episodes"])
degraded = []
for f in sorted(R.glob("m0_gate_2.2.1_*.log")):
    t = f.read_text()
    for pat in ("keyword search disabled", "Failed to load spaCy", "fastembed not installed"):
        if pat.lower() in t.lower():
            degraded.append(f"{f.name}: {pat}")
res["2.2.1_retrieval_degraded"] = degraded
ok &= not degraded
ss = (R / "ss.log").read_text() if (R / "ss.log").exists() else ""
res["ss_posthog_lines"] = sum("posthog" in l.lower() for l in ss.splitlines())
ok &= res["ss_posthog_lines"] == 0
upd = None
for line in open(R / "m0_gate_1.0.11_matched.log"):
    if "'event': 'UPDATE'" in line or '"event": "UPDATE"' in line:
        upd = line.strip()[:600]
        break
res["g4_update_example_from_log"] = upd
res["g4_update_events_1.0.11"] = res["1.0.11_matched"]["events"].get("UPDATE", 0)
res["pass"] = bool(ok)
print(json.dumps(res))
sys.exit(0 if ok else 1)
