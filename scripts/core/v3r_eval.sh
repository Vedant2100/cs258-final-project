#!/usr/bin/env bash
source scripts/core/common.sh
SP=v3r_fresh
EP=$(split_file $SP)
VAL=$DV3F/value_aliases.json
R=$S/runs/core/v3r_eval
mkdir -p "$R"
log_code
need $EP $VAL $MQ
ARMS="untrained fit_terse grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2 rft_s0 rft_s1 rft_s2"
writer_args() {
  case $1 in
    untrained) echo "--arm prompted_1.7b" ;;
    fit_terse) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    grpo_s*) echo "--arm $1 --lora $S/runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final" ;;
    dpo_s*) echo "--arm $1 --lora $S/runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final" ;;
    iterdpo_s*) echo "--arm $1 --lora $S/runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final" ;;
    rft_s*) echo "--arm $1 --lora $S/runs/core/rft_lr1e-4_ep2_${1#rft_}/final" ;;
  esac
}
for a in $ARMS; do
  step w_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
    --out $R/mem_$a.jsonl >|"$R/mem_$a.log" 2>&1
done
mems=(); arms=(no_memory)
for a in $ARMS; do mems+=(--memories $R/mem_$a.jsonl); arms+=($(writer_args $a | awk '{print $2}')); done
step read_qwen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $VAL --mquake $MQ \
  --arms ${arms[@]} ${mems[@]} --out $R/eval_qwen.jsonl >|"$R/eval_qwen.log" 2>&1
log "eval qwen: $(tail -3 $R/eval_qwen.log | tr -d '\n ')"
step read_phi env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $VAL --mquake $MQ \
  --model microsoft/Phi-3.5-mini-instruct --arms ${arms[@]} ${mems[@]} --out $R/eval_phi.jsonl >|"$R/eval_phi.log" 2>&1
log "eval phi: $(tail -3 $R/eval_phi.log | tr -d '\n ')"
log "v3r_fresh eval DONE"
