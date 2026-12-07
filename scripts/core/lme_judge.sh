#!/usr/bin/env bash
source scripts/core/common.sh
F=$S/data/lme
R=$S/runs/ext/lme
log_code
need $F/lme_ku_both.jsonl $R/eval_qwen.jsonl $R/eval_phi.jsonl
step judge env CUDA_VISIBLE_DEVICES=0 python -m stalestream.lme_judge --episodes $F/lme_ku_both.jsonl \
  --aliases $F/lme_aliases.json --evals $R/eval_qwen.jsonl $R/eval_phi.jsonl --out $R/judged.jsonl >|"$R/judge.log" 2>&1
log "judge: $(tail -1 $R/judge.log)"
log "LME KU judge DONE"
