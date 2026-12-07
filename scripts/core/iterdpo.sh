#!/usr/bin/env bash
source scripts/core/common.sh
SEED=$1 LR=$2 BETA=${3:-0.1} SPLITS=${4-"val test fresh"} ROUNDS=${ROUNDS:-3} PER_ROUND=${PER_ROUND:-200} EPOCHS=${EPOCHS:-1}
R=$S/runs/core/iterdpo_lr${LR}_ep${EPOCHS}_b${BETA}_s${SEED}
mkdir -p "$R"
log_code
prev=""
for r in $(seq 0 $((ROUNDS - 1))); do
  RR=$R/round$r
  mkdir -p $RR
  lora_arg=""; init_arg="--lora-r 16"
  [ -z "$prev" ] || { lora_arg="--lora $prev"; init_arg="--init-adapter $prev"; }
  step r${r}_gen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.bank gen --episodes $D/train_2s.jsonl \
    --n $PER_ROUND --offset $((r * PER_ROUND)) --seed $SEED $lora_arg --out $RR/bank_raw.jsonl >|"$RR/gen.log" 2>&1
  step r${r}_score env CUDA_VISIBLE_DEVICES=0 python -m stalestream.bank score --bank $RR/bank_raw.jsonl \
    --episodes $D/train_2s.jsonl --aliases $AL --mquake $MQ --out $RR/bank_scored.jsonl >|"$RR/score.log" 2>&1
  python -m stalestream.bank build --bank $RR/bank_scored.jsonl --out-dir $RR --target-budget 160 --strict --pairs all \
    >|"$RR/build.log" 2>&1
  log "round $r: gen $(tail -1 $RR/gen.log) score $(tail -1 $RR/score.log) build $(tail -1 $RR/build.log)"
  np=$(wc -l < $RR/dpo.jsonl)
  if [ $r = 0 ] && [ $np -lt ${MIN_ROUND1_PAIRS:-250} ] && [ -z "${IGNORE_PAIR_FLAG:-}" ]; then
    log "FLAG: round 0 yielded $np DPO pairs (< ${MIN_ROUND1_PAIRS:-250}); stopping before training for an advisor decision (rerun with IGNORE_PAIR_FLAG=1 to continue)"
    exit 1
  fi
  step r${r}_train env CUDA_VISIBLE_DEVICES=0 python -m stalestream.train_offline --mode dpo --data $RR/dpo.jsonl \
    --out $RR $init_arg --lr $LR --epochs $EPOCHS --beta $BETA --seed $SEED >|"$RR/train.log" 2>&1
  prev=$RR/final
done
rm -rf $R/final && cp -r $prev $R/final
run_evals iterdpo $R/final "$SPLITS"
log "iterDPO s$SEED lr$LR b$BETA DONE"
