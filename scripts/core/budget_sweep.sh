#!/usr/bin/env bash
source scripts/core/common.sh
EP=$(split_file fresh)
R=$S/runs/ext/budget_sweep
mkdir -p "$R"
log_code
need $EP $AL $MQ
ARMS="untrained fit_terse grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2"
writer_args() {
  case $1 in
    untrained) echo "--arm prompted_1.7b" ;;
    fit_terse) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    grpo_s*) echo "--arm $1 --lora $S/runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final" ;;
    dpo_s*) echo "--arm $1 --lora $S/runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final" ;;
    iterdpo_s*) echo "--arm $1 --lora $S/runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final" ;;
  esac
}
run_cfg() {
  local tag=$1 B=$2 PB=$3 arms=$4 mems=() names=(no_memory) a
  for a in $arms; do
    step w_${tag}_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
      --budget $B --prompt-budget $PB --max-tokens $((2 * B)) --max-len 6144 \
      --out $R/mem_${tag}_$a.jsonl >|"$R/mem_${tag}_$a.log" 2>&1
    mems+=(--memories $R/mem_${tag}_$a.jsonl); names+=($(writer_args $a | awk '{print $2}'))
  done
  step r_${tag}_qwen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --max-len 4096 --arms ${names[@]} ${mems[@]} --out $R/eval_${tag}_qwen.jsonl >|"$R/eval_${tag}_qwen.log" 2>&1
  step r_${tag}_phi env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --model microsoft/Phi-3.5-mini-instruct --max-len 4096 --arms ${names[@]} ${mems[@]} \
    --out $R/eval_${tag}_phi.jsonl >|"$R/eval_${tag}_phi.log" 2>&1
  log "eval $tag: $(tail -3 $R/eval_${tag}_qwen.log | tr -d '\n ' | cut -c1-400)"
}
run_cfg b512 512 160 "$ARMS"
run_cfg b1024 1024 160 "$ARMS"
run_cfg b1024p 1024 1024 "$ARMS"
log "budget sweep DONE"
