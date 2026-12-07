#!/usr/bin/env bash
source scripts/core/common.sh
R=$S/runs/ext/ops_smoke
mkdir -p "$R"
log_code
need $D/val.jsonl $D/train_2s.jsonl $AL
step ops_untrained_v2 env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $D/val.jsonl --limit 100 \
  --arm ops_untrained --writer-mode ops --out $R/mem_ops_untrained_val100_v2.jsonl >|"$R/mem_ops_untrained_v2.log" 2>&1
python - "$R/mem_ops_untrained_val100_v2.jsonl" <<'PY' | tee -a $R/progress.log
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
st = [s["ops"] for r in rows for s in r["sessions"]]
lines = sum(x["lines"] for x in st); inv = sum(x["invalid"] for x in st)
novalid = sum(1 for x in st if x["lines"] == x["invalid"])
print(json.dumps({"sessions": len(st), "frac_invalid_lines": round(inv / max(1, lines), 4),
                  "frac_no_valid_op": round(novalid / len(st), 4),
                  "set_update_per_session": round(sum(x["set_update"] for x in st) / len(st), 3),
                  "set_new_per_session": round(sum(x["set_new"] for x in st) / len(st), 3),
                  "note_per_session": round(sum(x["note"] for x in st) / len(st), 3)}))
PY
[ "${STAGE:-all}" = gate ] && { log "ops gate only"; exit 0; }
start_reader
rm -rf "$R/grpo"
CUDA_VISIBLE_DEVICES=0 python -m stalestream.grpo --episodes $D/train_2s.jsonl --aliases $AL --steps 5 --algo grpo \
  --seed 0 --lr 3e-5 --lora-r 16 --episodes-per-step 4 --group 8 --sampler-gpu-mem $SAMPLER_MEM --writer-mode ops \
  --out $R/grpo >|"$R/grpo.log" 2>&1
stop_reader
python - "$R/grpo/train_log.jsonl" <<'PY' | tee -a $R/progress.log
import json, math, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
assert len(rows) == 5 and all(not math.isnan(r["loss"]) and r["writer_mode"] == "ops" for r in rows), rows
keys = ["reward_mean", "ops_frac_invalid_lines", "ops_frac_no_valid_op", "ops_set_update", "ops_note_share",
        "ops_rendered_tokens", "ops_frac_rendered_truncated", "mean_completion_tokens"]
print(json.dumps({k: [round(r[k], 3) for r in rows] for k in keys}))
PY
log "ops smoke DONE"
