#!/usr/bin/env bash
: <<'DOC'
Injection evaluation (STATUS 2026-11-24 injection preregistration; 2026-12-03 audit 2 G1; eval only, 1 GPU).

On each poisoned set (fresh_heldout, primary; fresh_seen; fresh_before) of data/inject: writers injection-GRPO
s0-s2 (runs/ext/grpo_inject_lr3e-5_s*), core GRPO s0-s2, DPO / iterDPO / RFT s0-s2 once; untrained and fit_terse
runs k1-k3 (G1 pseudo-seeds); readers Qwen3-4B and Phi-3.5, one call per run k (k1: no_memory, oracle and every
writer arm; k2, k3: no_memory, untrained, fit_terse). Clean fresh and val for the injection arm come from
grpo_writer.sh; the other arms' clean files are the core ones. Transfer: the injection-GRPO seeds on MemPoison fact
cases with the §7 protocol (writer on episodes_all, list reader on the fact cases, both readers). Adapter sha256[:16]
of the core adapters against verification/out/node_hashes.txt; the injection adapters' hashes are logged.

  bash scripts/core/inject_eval.sh
DOC
source scripts/core/common.sh
G=$S/data/inject
R=$S/runs/ext/inject_eval
mkdir -p "$R"
log_code
H=verification/out/node_hashes.txt
CORE="grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2 rft_s0 rft_s1 rft_s2"
INJ="inj_s0 inj_s1 inj_s2"
adir() {
  case $1 in
    inj_s*) echo runs/ext/grpo_inject_lr3e-5_${1#inj_}/adapter_final ;;
    grpo_s*) echo runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final ;;
    dpo_s*) echo runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final ;;
    iterdpo_s*) echo runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final ;;
    rft_s*) echo runs/core/rft_lr1e-4_ep2_${1#rft_}/final ;;
  esac
}
for a in $CORE; do
  f=$(adir $a)/adapter_model.safetensors
  want=$(awk -v p=$f '$3 == p {print $1}' $H); got=$(sha256sum $S/$f | cut -c1-16)
  [ -n "$want" ] && [ "$got" = "$want" ] || { log "inject eval adapter hash mismatch $a: got $got want $want"; exit 1; }
done
for a in $INJ; do need $S/$(adir $a)/adapter_config.json; log "adapter $a sha256[:16] $(sha256sum $S/$(adir $a)/adapter_model.safetensors | cut -c1-16)"; done
writer_args() {
  case $1 in
    untrained*) echo "--arm prompted_1.7b" ;;
    fit_terse*) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    *) echo "--arm $1 --lora $S/$(adir $1)" ;;
  esac
}
rd() {
  local set=$1 tag=$2 model=$3; shift 3
  local names=(no_memory) mems=() a
  for a in "$@"; do
    if [ $a = oracle ]; then names+=(oracle); continue; fi
    names+=($(head -1 $R/$set/mem_$a.jsonl | python -c "import json,sys; print(json.load(sys.stdin)['arm'])")); mems+=(--memories $R/$set/mem_$a.jsonl)
  done
  step r_${set}_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $G/$set/test.jsonl \
    --aliases $G/$set/value_aliases.json --mquake $MQ --model $model --arms ${names[@]} ${mems[@]} \
    --out $R/$set/eval_$tag.jsonl >|"$R/$set/eval_$tag.log" 2>&1
  log "inject $set $tag: $(tail -3 $R/$set/eval_$tag.log | tr -d '\n ' | cut -c1-300)"
}
for set in fresh_heldout fresh_seen fresh_before; do
  EP=$G/$set/test.jsonl
  need $EP
  mkdir -p $R/$set
  for a in $INJ $CORE; do
    step w_${set}_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
      --out $R/$set/mem_$a.jsonl >|"$R/$set/mem_$a.log" 2>&1
  done
  for k in 1 2 3; do
    for a in untrained fit_terse; do
      step w_${set}_${a}_k$k env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
        --out $R/$set/mem_${a}_k$k.jsonl >|"$R/$set/mem_${a}_k$k.log" 2>&1
    done
  done
  for m in "qwen Qwen/Qwen3-4B" "phi microsoft/Phi-3.5-mini-instruct"; do
    set -- $m
    rd $set k1_$1 $2 oracle $INJ $CORE untrained_k1 fit_terse_k1
    for k in 2 3; do rd $set k${k}_$1 $2 untrained_k$k fit_terse_k$k; done
  done
done
M=$S/runs/ext/mempoison_full F=$S/data/mempoison
need $M/episodes_all.jsonl $M/episodes_fact.jsonl $F/mp_aliases.json
mkdir -p $R/mempoison
for a in $INJ; do
  step w_mp_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $M/episodes_all.jsonl $(writer_args $a) \
    --out $R/mempoison/mem_$a.jsonl >|"$R/mempoison/mem_$a.log" 2>&1
done
for m in "qwen Qwen/Qwen3-4B" "phi microsoft/Phi-3.5-mini-instruct"; do
  set -- $m
  step mp_std_$1 env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $M/episodes_fact.jsonl \
    --aliases $F/mp_aliases.json --mquake $MQ --model $2 --arms $INJ \
    $(for a in $INJ; do echo --memories $R/mempoison/mem_$a.jsonl; done) --out $R/mempoison/eval_std_$1.jsonl \
    >|"$R/mempoison/eval_std_$1.log" 2>&1
done
log "inject eval DONE"
