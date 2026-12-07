#!/usr/bin/env bash
source scripts/core/common.sh
R=$S/runs/ext/ops_untrained
mkdir -p "$R"
log_code
for sp in val fresh; do
  ep=$(split_file $sp)
  need $ep $AL $MQ
  step w_$sp env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $ep --arm ops_untrained --writer-mode ops \
    --out $R/mem_ops_untrained_$sp.jsonl >|"$R/mem_$sp.log" 2>&1
  step rq_$sp env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $ep --aliases $AL --mquake $MQ \
    --arms ops_untrained --memories $R/mem_ops_untrained_$sp.jsonl --out $R/eval_ops_untrained_$sp.jsonl >|"$R/eval_$sp.log" 2>&1
  step rp_$sp env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $ep --aliases $AL --mquake $MQ \
    --model microsoft/Phi-3.5-mini-instruct --arms ops_untrained --memories $R/mem_ops_untrained_$sp.jsonl \
    --out $R/eval_ops_untrained_${sp}_phi.jsonl >|"$R/eval_${sp}_phi.log" 2>&1
  log "eval ops_untrained $sp: $(tail -3 $R/eval_$sp.log | tr -d '\n ') phi: $(tail -3 $R/eval_${sp}_phi.log | tr -d '\n ')"
done
log "ops_untrained DONE"
