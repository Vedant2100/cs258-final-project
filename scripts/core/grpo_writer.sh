#!/usr/bin/env bash
source scripts/core/common.sh
SEED=$1 LR=$2 SPLITS=${3:-"val test fresh"} STEPS=${STEPS:-300} PEN=${STALE_PENALTY:-0}
export WRITER_MODE=${WRITER_MODE:-free}
R=$S/runs/core/grpo_lr${LR}_s${SEED}
[ "$PEN" = 0 ] || R=$S/runs/ext/grpo_stalepen${PEN}_lr${LR}_s${SEED}
[ "$WRITER_MODE" = free ] || R=$S/runs/ext/grpo_${WRITER_MODE}_lr${LR}_s${SEED}
[ -z "${REWARD_READER:-}" ] || R=$S/runs/ext/grpo_selfans_lr${LR}_s${SEED}
UNK=${UNK_CREDIT:-0} REP=${REP_PEN:-0}
BARGS=""
if [ -n "${BUDGET:-}" ]; then
  case $BUDGET in 512) MN=820 ;; 1024) MN=1640 ;; *) echo "BUDGET must be 512 or 1024 (b2 preregistration)" >&2; exit 2 ;; esac
  BARGS="--budget $BUDGET --loss-budget $BUDGET --max-new $MN"
  export READER_MAX_LEN=4096
  export EVAL_WRITER_ARGS="--budget $BUDGET --prompt-budget $BUDGET --max-tokens $((2 * BUDGET)) --max-len 6144"
  export EVAL_READER_ARGS="--max-len 4096"
fi
[ "$UNK" = 0 ] || R=$S/runs/ext/grpo_unkcredit${UNK}_lr${LR}_s${SEED}
[ "$REP" = 0 ] || R=$S/runs/ext/grpo_reppen${REP}_lr${LR}_s${SEED}
[ -z "${RUN_DIR:-}" ] || R=$RUN_DIR
mkdir -p "$R"
log_code
if [ -f $R/adapter_final/adapter_config.json ]; then
  log "adapter exists, evaluating only"
else
  rm -f $R/train_log.jsonl
  start_reader
  log "train grpo seed=$SEED lr=$LR steps=$STEPS stale_penalty=$PEN writer_mode=$WRITER_MODE reward_reader=${REWARD_READER:-Qwen/Qwen3-4B} unknown_credit=$UNK rep_penalty=$REP group=${GROUP:-8} eps_per_step=${EPS_PER_STEP:-4} lora_r=${LORA_R:-16} save_at=${SAVE_AT:-none} budget_args=${BARGS:-none}"
  CUDA_VISIBLE_DEVICES=0 python -m stalestream.grpo --episodes $D/train_2s.jsonl --aliases $AL --steps $STEPS \
    --algo grpo --seed $SEED --lr $LR --lora-r ${LORA_R:-16} --episodes-per-step ${EPS_PER_STEP:-4} --group ${GROUP:-8} --sampler-gpu-mem $SAMPLER_MEM --stale-penalty $PEN --writer-mode $WRITER_MODE --reader-model ${REWARD_READER:-Qwen/Qwen3-4B} --unknown-credit $UNK --rep-penalty $REP ${SAVE_AT:+--save-at $SAVE_AT} $BARGS ${DUMP_STEP0:+--dump-step0 $R/step0_samples.jsonl} --out $R >|"$R/train.log" 2>&1
  log "trained: $(wc -l < $R/train_log.jsonl) steps"
  stop_reader
fi
run_evals grpo $R/adapter_final "$SPLITS"
for n in ${SAVE_AT:-}; do run_evals grpo_step$n $R/adapter_step$n "${CKPT_SPLITS:-val fresh}"; done
log "GRPO s$SEED lr$LR DONE"
