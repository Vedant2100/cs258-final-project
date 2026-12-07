#!/usr/bin/env bash
source scripts/core/common.sh
F=$S/data/lme
R=$S/runs/ext/lme
mkdir -p "$R" "$F"
log_code
SRC=$HOME/stalestream-data/data/LongMemEval/longmemeval_oracle.json
SHA=821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c
need $SRC $MQ
[ "$(sha256sum $SRC | cut -d' ' -f1)" = $SHA ] || { log "LongMemEval source sha mismatch"; exit 1; }
python -m stalestream.lme_adapter --data $SRC --out-dir $F --roles both >|"$R/build.log" 2>&1
log "lme build: $(tr -d '\n ' < $F/lme_ku_both_build_report.json)"
EP=$F/lme_ku_both.jsonl LAL=$F/lme_aliases.json
ARMS="untrained fit_terse grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2"
writer_args() {
  case $1 in
    untrained) echo "--arm prompted_1.7b" ;;
    fit_terse) echo "--arm prompted_1.7b_fit_terse --prompt-variant fit_terse" ;;
    grpo_s*) echo "--arm $1 --lora $S/runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final" ;;
    dpo_s*) echo "--arm $1 --lora $S/runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final" ;;
    iterdpo_s*) echo "--arm $1 --lora $S/runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final" ;;
  esac
}
arm_name() { writer_args $1 | awk '{print $2}'; }
for a in $ARMS; do
  step w_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
    --out $R/mem_$a.jsonl >|"$R/mem_$a.log" 2>&1
done
read_all() {
  local tag=$1 mems=() arms=(no_memory) a
  for a in $ARMS; do mems+=(--memories $R/mem_$a.jsonl); arms+=($(arm_name $a)); done
  mems+=(--memories $F/lme_ku_both_full_context_mem.jsonl); arms+=(lme_full_context)
  step read_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $LAL --mquake $MQ \
    --model ${READER_MODEL:-Qwen/Qwen3-4B} --max-len 14336 --arms ${arms[@]} ${mems[@]} --out $R/eval_$tag.jsonl \
    >|"$R/eval_$tag.log" 2>&1
  log "eval $tag: $(tail -3 $R/eval_$tag.log | tr -d '\n ')"
}
read_all qwen
READER_MODEL=microsoft/Phi-3.5-mini-instruct read_all phi
log "LME KU write+read DONE"
