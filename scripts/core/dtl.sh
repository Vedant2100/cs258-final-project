#!/usr/bin/env bash
: <<'DOC'
Dynamic-TempLAMA (STATUS 2026-12-01 preregistration; 2026-12-03 audit 2 G1 and G5; eval only, existing core adapters,
1 GPU).

Order: (1) build data/dtl from the sha-pinned files (stalestream.dtl build, seed 2035); (2) adapter sha256[:16]
against verification/out/node_hashes.txt; (3) no_memory read alone, runs k1-k3, Qwen3-4B and Phi-3.5; (4) G5: the
primary subset per reader (questions its no_memory run k1 answers wrong) is written to subset_<reader>.json before
any writer runs; (5) writers: untrained and fit_terse runs k1-k3, GRPO / DPO / iterDPO / RFT s0-s2 once; (6) reads
per reader and run k (k1: untrained, fit_terse, every trained arm and the oracle, a labelled reference without a
CI; k2, k3: untrained, fit_terse). Analysis: stalestream/dtl_report.py (CPU).

  bash scripts/core/dtl.sh
DOC
source scripts/core/common.sh
F=$S/data/dtl
R=$S/runs/ext/dtl
mkdir -p "$R" "$F"
log_code
SRC=$HOME/stalestream-data/data/DynamicTempLAMA
need $SRC/test_2019-2022-12_quarter.jsonl $SRC/my_templates.csv $MQ
python -m stalestream.dtl build --data $SRC/test_2019-2022-12_quarter.jsonl --templates $SRC/my_templates.csv \
  --out-dir $F >|"$R/build.log" 2>&1 || { log "DTL build failed: $(tail -2 $R/build.log)"; exit 1; }
log "dtl build: $(tr -d '\n ' < $F/build_report.json | cut -c1-400)"
EP=$F/test.jsonl DAL=$F/value_aliases.json
H=verification/out/node_hashes.txt
TRAINED="grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2 rft_s0 rft_s1 rft_s2"
adir() {
  case $1 in
    grpo_s*) echo runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final ;;
    dpo_s*) echo runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final ;;
    iterdpo_s*) echo runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final ;;
    rft_s*) echo runs/core/rft_lr1e-4_ep2_${1#rft_}/final ;;
  esac
}
for a in $TRAINED; do
  f=$(adir $a)/adapter_model.safetensors
  want=$(awk -v p=$f '$3 == p {print $1}' $H); got=$(sha256sum $S/$f | cut -c1-16)
  [ -n "$want" ] && [ "$got" = "$want" ] || { log "DTL adapter hash mismatch $a: got $got want $want"; exit 1; }
done
log "DTL adapter hashes OK (12)"
rd() {
  local tag=$1 model=$2; shift 2
  local names=() mems=() a
  for a in "$@"; do
    case $a in
      no_memory) names+=(no_memory) ;;
      oracle) names+=(oracle); mems+=(--memories $F/oracle_mem.jsonl) ;;
      *) names+=($(head -1 $R/mem_$a.jsonl | python -c "import json,sys; print(json.load(sys.stdin)['arm'])")); mems+=(--memories $R/mem_$a.jsonl) ;;
    esac
  done
  step r_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $DAL --mquake $MQ \
    --model $model --arms ${names[@]} ${mems[@]} --out $R/eval_$tag.jsonl >|"$R/eval_$tag.log" 2>&1
  log "dtl $tag: $(tail -3 $R/eval_$tag.log | tr -d '\n ' | cut -c1-300)"
}
READERS="qwen:Qwen/Qwen3-4B phi:microsoft/Phi-3.5-mini-instruct"
for spec in $READERS; do
  for k in 1 2 3; do rd nomem_k${k}_${spec%%:*} ${spec#*:} no_memory; done
  [ -f $R/subset_${spec%%:*}.json ] || python -m stalestream.dtl subset --eval $R/eval_nomem_k1_${spec%%:*}.jsonl \
    --out $R/subset_${spec%%:*}.json >>$R/progress.log
done
log "DTL G5 subsets written before any writer: $(for s in qwen phi; do python -c "import json; d=json.load(open('$R/subset_$s.json')); print('$s', d['n'], 'of', d['of'])"; done | tr '\n' ' ')"
writer_args() {
  case $1 in
    untrained*) echo "--arm prompted_1.7b" ;;
    fit_terse*) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    *) echo "--arm $1 --lora $S/$(adir $1)" ;;
  esac
}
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
for spec in $READERS; do
  rd k1_${spec%%:*} ${spec#*:} untrained_k1 fit_terse_k1 $TRAINED oracle
  for k in 2 3; do rd k${k}_${spec%%:*} ${spec#*:} untrained_k$k fit_terse_k$k; done
done
log "DTL DONE"
