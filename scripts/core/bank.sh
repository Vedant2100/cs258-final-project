#!/usr/bin/env bash
source scripts/core/common.sh
SEED=$1
R=$S/runs/core/bank_s$SEED
mkdir -p "$R"
log_code
step gen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.bank gen --episodes $D/train_2s.jsonl \
  --n 600 --seed $SEED --out $R/bank_raw.jsonl >|"$R/gen.log" 2>&1
log "gen: $(tail -1 $R/gen.log)"
step score env CUDA_VISIBLE_DEVICES=0 python -m stalestream.bank score --bank $R/bank_raw.jsonl \
  --episodes $D/train_2s.jsonl --aliases $AL --mquake $MQ --out $R/bank_scored.jsonl >|"$R/score.log" 2>&1
log "score: $(tail -1 $R/score.log)"
python -m stalestream.bank build --bank $R/bank_scored.jsonl --out-dir $R --target-budget 160 --strict --pairs all >|"$R/build.log" 2>&1
log "build: $(tail -1 $R/build.log)"
