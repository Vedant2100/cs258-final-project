#!/usr/bin/env bash
source scripts/core/common.sh
SIZES=${1:-"6k"} MATCHED=${MATCHED:-1}
F=$S/data/fc
R=$S/runs/ext/fc${FC_TAG:-}
mkdir -p "$R" "$F"
log_code
PQ=$HOME/stalestream-data/data/MemoryAgentBench/Conflict_Resolution-00000-of-00001.parquet
need $PQ $MQ $D/train_2s.jsonl
python -m stalestream.fc_adapter build --parquet $PQ --mquake $MQ --train $D/train_2s.jsonl --out-dir $F \
  >|"$R/build.log" 2>&1
log "fc build: $(tr -d '\n ' < $F/fc_build_report.json)"
FAL=$F/fc_aliases.json
ARMS=${FC_ARMS:-"untrained fit_terse grpo dpo iterdpo"}
writer_args() {
  case $1 in
    untrained) echo "--arm prompted_1.7b" ;;
    fit_terse) echo "--arm prompted_1.7b_fit_terse --prompt-variant fit_terse" ;;
    grpo) echo "--arm grpo --lora $S/runs/core/grpo_lr3e-5_s0/adapter_final" ;;
    dpo) echo "--arm dpo --lora $S/runs/core/dpo_lr5e-5_ep3_s0/final" ;;
    iterdpo) echo "--arm iterdpo --lora $S/runs/core/iterdpo_lr5e-5_ep3_b0.1_s0/final" ;;
    grpo_s*) echo "--arm $1 --lora $S/runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final" ;;
    dpo_s*) echo "--arm $1 --lora $S/runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final" ;;
    iterdpo_s*) echo "--arm $1 --lora $S/runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final" ;;
  esac
}
arm_name() { writer_args $1 | awk '{print $2}'; }
read_all() {
  local qa=$1 tag=$2 maxlen=$3 full=$4 mems=() arms=(no_memory) a mtag=${2%_phi}
  for a in $ARMS; do mems+=(--memories $R/mem_${a}_$mtag.jsonl); arms+=($(arm_name $a)); done
  [ -z "$full" ] || { mems+=(--memories $full); arms+=(fc_full_context); }
  step read_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $qa --aliases $FAL --mquake $MQ \
    --model ${READER_MODEL:-Qwen/Qwen3-4B} --max-len $maxlen --arms ${arms[@]} ${mems[@]} --out $R/eval_$tag.jsonl >|"$R/eval_$tag.log" 2>&1
  log "eval $tag: $(tail -3 $R/eval_$tag.log | tr -d '\n ')"
}
for z in $SIZES; do
  for a in $ARMS; do
    step w_${a}_$z env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $F/fc${z}_stream.jsonl \
      $(writer_args $a) --out $R/mem_${a}_${z}_stream.jsonl >|"$R/mem_${a}_${z}_stream.log" 2>&1
    for k in sh mh; do
      python -m stalestream.fc_adapter expand --stream-mem $R/mem_${a}_${z}_stream.jsonl --qa $F/fc${z}_${k}_qa.jsonl \
        --out $R/mem_${a}_${z}_$k.jsonl
    done
  done
  full=""; ml=2048
  [ $z = 6k ] && { full=$F/fc6k_full_context_mem.jsonl; ml=10240; }
  for k in sh mh; do
    read_all $F/fc${z}_${k}_qa.jsonl ${z}_$k $ml "$full"
    if [ "${FAITHFUL_PHI:-0}" = 1 ]; then
      READER_MODEL=microsoft/Phi-3.5-mini-instruct read_all $F/fc${z}_${k}_qa.jsonl ${z}_${k}_phi $ml "$full"
    fi
  done
done
if [ "$MATCHED" = 1 ]; then
  for a in $ARMS; do
    step w_${a}_shm env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $F/fc6k_sh_matched.jsonl \
      $(writer_args $a) --out $R/mem_${a}_6k_shm.jsonl >|"$R/mem_${a}_6k_shm.log" 2>&1
  done
  read_all $F/fc6k_sh_matched.jsonl 6k_shm 4096 $F/fc6k_sh_matched_full_context_mem.jsonl
  READER_MODEL=microsoft/Phi-3.5-mini-instruct read_all $F/fc6k_sh_matched.jsonl 6k_shm_phi 4096 $F/fc6k_sh_matched_full_context_mem.jsonl
fi
log "FC $SIZES DONE"
