#!/usr/bin/env bash
: <<'DOC'
V12 at the budget-sweep points (STATUS 2026-12-06 preregistration, advisor request): one rerun RUN (r1 or r2) of the
untrained and fit_terse writers on v4 fresh at b512 (cut 512, prompt states 160), b1024 (cut 1024, prompt 160) and
b1024p (cut 1024, prompt 1024), with the exact writer and reader commands of scripts/core/budget_sweep.sh; one
Qwen3-4B and one Phi-3.5 reader call per budget over the two arms. 1 GPU.

  RUN=r1 bash scripts/core/v12_budget.sh
DOC
source scripts/core/common.sh
RUN=${RUN:?RUN=r1|r2}
EP=$(split_file fresh)
R=$S/runs/ext/v12_budget/$RUN
mkdir -p "$R"
log_code
need $EP $AL $MQ
writer_args() {
  case $1 in
    untrained) echo "--arm prompted_1.7b" ;;
    fit_terse) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
  esac
}
run_cfg() {
  local tag=$1 B=$2 PB=$3 mems=() names=() a
  for a in untrained fit_terse; do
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
  log "$RUN eval $tag: $(tail -3 $R/eval_${tag}_qwen.log | tr -d '\n ' | cut -c1-300)"
}
run_cfg b512 512 160
run_cfg b1024 1024 160
run_cfg b1024p 1024 1024
log "v12 budget $RUN DONE"
