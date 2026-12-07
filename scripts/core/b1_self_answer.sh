#!/usr/bin/env bash
source scripts/core/common.sh
STAGE=${STAGE:?STAGE=gate|crossread}
SELF=Qwen/Qwen3-1.7B
R=$S/runs/ext/b1_self_answer
C=$S/runs/core
E=$S/runs/ext
mkdir -p "$R"
log_code

gate_stage() {
  steplog r_oracle_val_17b "$R/eval_oracle_val_17b.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader \
    --episodes $D/val.jsonl --aliases $AL --mquake $MQ --model $SELF --arms oracle --out $R/eval_oracle_val_17b.jsonl
  python - $R/eval_oracle_val_17b.jsonl <<'EOF' | tee -a $R/progress.log
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
em = sum(r["qa_exact_match"] for r in rows) / len(rows)
pf = sum(not r["list_parsed"] for r in rows) / len(rows)
print(json.dumps({"qwen3_1.7b_oracle_val_em": round(em, 4), "parse_fail": round(pf, 4), "episodes": len(rows), "gate": 0.90, "pass": em >= 0.90}))
EOF
}

crossread_stage() {
  local B=$C/baselines_fresh s
  need $B/prompted_1.7b.jsonl $C/fit_fresh/prompted_1.7b_fit.jsonl
  steplog r_base_17b "$R/eval_base_fresh_17b.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader \
    --episodes $DF/test.jsonl --aliases $AL --mquake $MQ --model $SELF --arms oracle no_memory prompted_1.7b \
    --memories $B/prompted_1.7b.jsonl --out $R/eval_base_fresh_17b.jsonl
  steplog r_fit_17b "$R/eval_fit_fresh_17b.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader \
    --episodes $DF/test.jsonl --aliases $AL --mquake $MQ --model $SELF --arms prompted_1.7b_fit \
    --memories $C/fit_fresh/prompted_1.7b_fit.jsonl --out $R/eval_fit_fresh_17b.jsonl
  for s in 0 1 2; do
    steplog r_ril_s${s}_17b "$R/eval_ril_s${s}_fresh_17b.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader \
      --episodes $DF/test.jsonl --aliases $AL --mquake $MQ --model $SELF --arms grpo \
      --memories $C/grpo_lr3e-5_s$s/mem_grpo_fresh.jsonl --out $R/eval_ril_s${s}_fresh_17b.jsonl
    steplog r_sa_s${s}_17b "$R/eval_sa_s${s}_fresh_17b.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader \
      --episodes $DF/test.jsonl --aliases $AL --mquake $MQ --model $SELF --arms grpo \
      --memories $E/grpo_selfans_lr3e-5_s$s/mem_grpo_fresh.jsonl --out $R/eval_sa_s${s}_fresh_17b.jsonl
  done
}

case $STAGE in
  gate) gate_stage ;;
  crossread) crossread_stage ;;
  *) log "unknown STAGE $STAGE"; exit 1 ;;
esac
log "b1 $STAGE DONE"
