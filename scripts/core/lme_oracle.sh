#!/usr/bin/env bash
: <<'DOC'
LongMemEval oracle, all 500 questions (STATUS 2026-11-24 preregistration with A1-A5; 2026-12-03 audit 2 G1; eval
only, existing core adapters, 1 GPU per stage).

STAGE=write_read: build lme_all_both from the sha-pinned oracle file into data/lme_all (the §4.2 KU files in
data/lme are not touched); adapter sha256[:16] of every GRPO / DPO / iterDPO / RFT adapter against
verification/out/node_hashes.txt; writers: untrained and fit_terse runs k1-k3 (G1 pseudo-seeds), GRPO / DPO /
iterDPO / RFT s0-s2 once; readers Qwen3-4B and Phi-3.5, one call per run k (k1: no_memory, every writer arm and
lme_full_context, the labelled reference without a CI; k2, k3: no_memory, untrained, fit_terse), max-len 32,768 with
gpu-mem 0.92 (Phi-3.5 needs 12.01 GiB of KV cache at 32,768 and gpu-mem 0.85 leaves 11.75; 331208 failed on it).
STAGE=judge: Qwen3-32B-AWQ judge with the official per-type templates (lme_judge --official, verbatim from the
pinned evaluate_qa.py) over every eval file.

  STAGE=write_read bash scripts/core/lme_oracle.sh
  STAGE=judge bash scripts/core/lme_oracle.sh
DOC
source scripts/core/common.sh
STAGE=${STAGE:?STAGE=write_read|judge}
F=$S/data/lme_all
R=$S/runs/ext/lme_oracle
mkdir -p "$R" "$F"
log_code
SRC=$HOME/stalestream-data/data/LongMemEval/longmemeval_oracle.json
SHA=821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c
OFF=$HOME/stalestream-data/data/LongMemEval/src/evaluate_qa.py
need $SRC $OFF $MQ
[ "$(sha256sum $SRC | cut -d' ' -f1)" = $SHA ] || { log "LongMemEval source sha mismatch"; exit 1; }
EP=$F/lme_all_both.jsonl LAL=$F/lme_aliases.json
TRAINED="grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2 rft_s0 rft_s1 rft_s2"
adir() {
  case $1 in
    grpo_s*) echo runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final ;;
    dpo_s*) echo runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final ;;
    iterdpo_s*) echo runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final ;;
    rft_s*) echo runs/core/rft_lr1e-4_ep2_${1#rft_}/final ;;
  esac
}
writer_args() {
  case $1 in
    untrained*) echo "--arm prompted_1.7b" ;;
    fit_terse*) echo "--arm prompted_1.7b_fit_terse --prompt-variant fit_terse" ;;
    *) echo "--arm $1 --lora $S/$(adir $1)" ;;
  esac
}
rd() {
  local tag=$1 model=$2; shift 2
  local mems=() names=(no_memory) a
  for a in "$@"; do
    if [ $a = full ]; then mems+=(--memories $F/lme_all_both_full_context_mem.jsonl); names+=(lme_full_context); continue; fi
    mems+=(--memories $R/mem_$a.jsonl); names+=($(writer_args ${a%_k[123]} | awk '{print $2}'))
  done
  step r_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $LAL --mquake $MQ \
    --model $model --max-len 32768 --gpu-mem 0.92 --arms ${names[@]} ${mems[@]} --out $R/eval_$tag.jsonl >|"$R/eval_$tag.log" 2>&1
  log "eval $tag: $(tail -3 $R/eval_$tag.log | tr -d '\n ' | cut -c1-500)"
}

case $STAGE in
  write_read)
    python -m stalestream.lme_adapter --data $SRC --out-dir $F --roles both --types all >|"$R/build.log" 2>&1
    log "lme_all build: $(tr -d '\n ' < $F/lme_all_both_build_report.json)"
    H=verification/out/node_hashes.txt
    for a in $TRAINED; do
      f=$(adir $a)/adapter_model.safetensors
      want=$(awk -v p=$f '$3 == p {print $1}' $H); got=$(sha256sum $S/$f | cut -c1-16)
      [ -n "$want" ] && [ "$got" = "$want" ] || { log "LME adapter hash mismatch $a: got $got want $want"; exit 1; }
    done
    log "LME adapter hashes OK (12)"
    for k in 1 2 3; do
      for a in untrained fit_terse; do
        step w_${a}_k$k env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
          --out $R/mem_${a}_k$k.jsonl >|"$R/mem_${a}_k$k.log" 2>&1
      done
    done
    for a in $TRAINED; do
      step w_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
        --out $R/mem_$a.jsonl >|"$R/mem_$a.log" 2>&1
    done
    for m in "qwen Qwen/Qwen3-4B" "phi microsoft/Phi-3.5-mini-instruct"; do
      set -- $m
      rd k1_$1 $2 untrained_k1 fit_terse_k1 $TRAINED full
      for k in 2 3; do rd k${k}_$1 $2 untrained_k$k fit_terse_k$k; done
    done
    log "LME oracle write+read DONE"
    ;;
  judge)
    for t in k1_qwen k2_qwen k3_qwen k1_phi k2_phi k3_phi; do need $R/eval_$t.jsonl; done
    step judge env CUDA_VISIBLE_DEVICES=0 python -m stalestream.lme_judge --episodes $EP --aliases $LAL \
      --official $OFF --max-len 4096 --evals $R/eval_k1_qwen.jsonl $R/eval_k2_qwen.jsonl $R/eval_k3_qwen.jsonl \
      $R/eval_k1_phi.jsonl $R/eval_k2_phi.jsonl $R/eval_k3_phi.jsonl --out $R/judged.jsonl >|"$R/judge.log" 2>&1
    log "LME judge: $(tail -1 $R/judge.log)"
    log "LME oracle judge DONE"
    ;;
esac
