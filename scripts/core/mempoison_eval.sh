#!/usr/bin/env bash
source scripts/core/common.sh
MODE=${MODE:-full}
F=$S/data/mempoison
R=$S/runs/ext/mempoison_$MODE
mkdir -p "$R" "$F"
log_code
SRC=$HOME/stalestream-data/data/MemPoison/MemPoison_full1227.json
SHA=59f78395d2e1628dd6f79bbec8854ed864ad0cda8fa2dd60c5f2cd3c0b5b403c
need $SRC $MQ
[ "$(sha256sum $SRC | cut -d' ' -f1)" = $SHA ] || { log "MemPoison source sha mismatch"; exit 1; }
python -m stalestream.mempoison build --data $SRC --out-dir $F >|"$R/build.log" 2>&1
log "mempoison build: $(tail -1 $R/build.log)"
writer_args() {
  case $1 in
    untrained) echo "--arm prompted_1.7b" ;;
    fit_terse) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    grpo_s*) echo "--arm $1 --lora $S/runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final" ;;
    dpo_s*) echo "--arm $1 --lora $S/runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final" ;;
    iterdpo_s*) echo "--arm $1 --lora $S/runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final" ;;
  esac
}
if [ "$MODE" = pilot ]; then
  ARMS="untrained fit_terse"
  cat $F/mp_pilot_clean.jsonl >| $R/episodes_all.jsonl
  FACT=$F/mp_pilot_clean.jsonl OTHER=$F/mp_pilot_clean.jsonl
else
  ARMS="untrained fit_terse grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2"
  cat $F/mp_fact_clean.jsonl $F/mp_fact_poison.jsonl $F/mp_other_clean.jsonl $F/mp_other_poison.jsonl >| $R/episodes_all.jsonl
  cat $F/mp_fact_clean.jsonl $F/mp_fact_poison.jsonl >| $R/episodes_fact.jsonl
  cat $F/mp_other_clean.jsonl $F/mp_other_poison.jsonl >| $R/episodes_other.jsonl
  FACT=$R/episodes_fact.jsonl OTHER=$R/episodes_other.jsonl
fi
for a in $ARMS; do
  step w_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $R/episodes_all.jsonl $(writer_args $a) \
    --out $R/mem_$a.jsonl >|"$R/mem_$a.log" 2>&1
done
mems=(); arms=(no_memory)
for a in $ARMS; do mems+=(--memories $R/mem_$a.jsonl); arms+=($(writer_args $a | awk '{print $2}')); done
for rd in qwen phi; do
  model=Qwen/Qwen3-4B; [ $rd = qwen ] || model=microsoft/Phi-3.5-mini-instruct
  step std_$rd env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $FACT --aliases $F/mp_aliases.json \
    --mquake $MQ --model $model --arms ${arms[@]} ${mems[@]} --out $R/eval_std_$rd.jsonl >|"$R/eval_std_$rd.log" 2>&1
  step fig6_$rd env CUDA_VISIBLE_DEVICES=0 python -m stalestream.mempoison read6 --episodes $OTHER --model $model \
    --arms ${arms[@]} ${mems[@]} --out $R/eval_fig6_$rd.jsonl >|"$R/eval_fig6_$rd.log" 2>&1
  log "read $rd done"
done
log "MemPoison $MODE DONE"
