#!/usr/bin/env bash
source scripts/core/common.sh
MODE=$1 SEED=$2 LR=$3 EP=$4 SPLITS=${5:-"val test fresh"} BETA=${BETA:-0.1}
B=$S/runs/core/bank_s$SEED
[ -s $B/$MODE.jsonl ] || { echo "missing $B/$MODE.jsonl: run scripts/core/bank.sh $SEED" >&2; exit 1; }
R=$S/runs/core/${MODE}_lr${LR}_ep${EP}_s${SEED}
[ $MODE = dpo ] && [ "$BETA" != 0.1 ] && R=${R}_b$BETA
mkdir -p "$R"
log_code
if [ -f $R/final/adapter_config.json ]; then
  log "adapter exists, evaluating only"
else
  log "train $MODE seed=$SEED lr=$LR epochs=$EP beta=$BETA on $(wc -l < $B/$MODE.jsonl) examples"
  CUDA_VISIBLE_DEVICES=0 python -m stalestream.train_offline --mode $MODE --data $B/$MODE.jsonl --out $R \
    --lora-r 16 --lr $LR --epochs $EP --beta $BETA --seed $SEED >|"$R/train.log" 2>&1
  log "trained"
fi
run_evals $MODE $R/final "$SPLITS"
log "$MODE s$SEED lr$LR ep$EP DONE"
