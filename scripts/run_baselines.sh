#!/usr/bin/env bash
: <<'DOC'
One command for the StaleStream baselines on one GPU (24 GB is enough): the rule arms (oracle, no_memory, write_all,
newest_wins, symbolic, bm25), the untrained Qwen3-1.7B writer and fit_terse, each read by the frozen Qwen3-4B reader
with greedy decoding, scored by exact match with aliases. Optionally, a trained LoRA writer is added as one more arm.

  bash scripts/run_baselines.sh EPISODES.jsonl ALIASES.json MQUAKE.json OUT_DIR [LORA_DIR]

Writes OUT_DIR/{untrained,fit_terse[,lora]}.jsonl (memories), OUT_DIR/eval.jsonl (per-episode answers and EM) and
OUT_DIR/summary.json (mean EM and EM per question category, per arm). oracle reads the hidden truth and is an upper
reference, not a baseline. Each prompted arm is one greedy run; the report uses three runs per arm and the two-level
bootstrap in stalestream.report for every comparison.
DOC
set -euo pipefail
EP=$1 AL=$2 MQ=$3 OUT=$4 LORA=${5:-}
mkdir -p "$OUT"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
python -m stalestream.writer --episodes "$EP" --arm prompted_1.7b --out "$OUT/untrained.jsonl"
python -m stalestream.writer --episodes "$EP" --arm prompted_1.7b_fit --prompt-variant fit_terse --out "$OUT/fit_terse.jsonl"
MEMS=(--memories "$OUT/untrained.jsonl" --memories "$OUT/fit_terse.jsonl")
ARMS=(oracle no_memory write_all newest_wins symbolic bm25 prompted_1.7b prompted_1.7b_fit)
if [ -n "$LORA" ]; then
  python -m stalestream.writer --episodes "$EP" --arm lora --lora "$LORA" --out "$OUT/lora.jsonl"
  MEMS+=(--memories "$OUT/lora.jsonl")
  ARMS+=(lora)
fi
python -m stalestream.reader --episodes "$EP" --aliases "$AL" --mquake "$MQ" --arms "${ARMS[@]}" "${MEMS[@]}" \
  --out "$OUT/eval.jsonl"
python - "$OUT/eval.jsonl" > "$OUT/summary.json" <<'EOF'
import json, sys
from collections import defaultdict
em, cat = defaultdict(list), defaultdict(lambda: defaultdict(list))
for r in map(json.loads, open(sys.argv[1])):
    em[r["arm"]].append(r["qa_exact_match"])
    for c, h in zip(r.get("categories", []), r["hits"]):
        cat[r["arm"]][c].append(h)
print(json.dumps({a: {"em": round(sum(v) / len(v), 4), "episodes": len(v),
                      **{c: round(sum(x) / len(x), 4) for c, x in sorted(cat[a].items())}} for a, v in em.items()}, indent=1))
EOF
cat "$OUT/summary.json"
