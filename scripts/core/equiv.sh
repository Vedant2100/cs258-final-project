#!/usr/bin/env bash
source scripts/core/common.sh
MODE=$1
R=$S/runs/equiv/$MODE
mkdir -p "$R"
log_code
log "equivalence check $MODE on $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
case $MODE in
  A)
    run_evals grpo $S/runs/core/grpo_lr3e-5_s0/adapter_final val ;;
  B)
    start_reader
    CUDA_VISIBLE_DEVICES=0 python -m stalestream.grpo --episodes $D/train_2s.jsonl --aliases $AL --steps ${STEPS:-10} \
      --algo grpo --seed 0 --lr 3e-5 --lora-r 16 --episodes-per-step 4 --group 8 --sampler-gpu-mem $SAMPLER_MEM --out $R \
      >|"$R/train.log" 2>&1
    stop_reader
    log "B: $(wc -l < $R/train_log.jsonl) steps" ;;
esac
log "equiv $MODE DONE"
