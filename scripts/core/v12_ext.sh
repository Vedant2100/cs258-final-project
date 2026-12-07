#!/usr/bin/env bash
: <<'DOC'
V12 amendment (STATUS 2026-12-02): reruns of the single-config arms on the other benchmarks whose significant
claims rest on them. Writer and reader commands are those of the original scripts (fc_eval.sh matched slice,
v3r_eval.sh, long_streams.sh, mempoison_eval.sh), on the inputs those runs used, written to
runs/ext/v12_reruns/<bench>/<RUN>. Data files are read, never rebuilt.

  RUN=r1 BENCH=fc|v3r|e2|mempoison bash scripts/core/v12_ext.sh      (1 GPU)
DOC
source scripts/core/common.sh
RUN=${RUN:?RUN=r1|r2}
BENCH=${BENCH:?BENCH=fc|v3r|e2|mempoison}
R=$S/runs/ext/v12_reruns/$BENCH/$RUN
mkdir -p "$R"
log_code
need $MQ
wr() {
  local tag=$1 ep=$2 a=$3
  case $a in
    untrained) set -- --arm prompted_1.7b ;;
    fit_terse) set -- --arm ${FIT_ARM:-prompted_1.7b_fit} --prompt-variant fit_terse ;;
  esac
  step w_${tag}_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $ep "$@" \
    --out $R/mem_${tag}_$a.jsonl >|"$R/mem_${tag}_$a.log" 2>&1
}
names() { local a; for a in "$@"; do case $a in untrained) echo prompted_1.7b ;; fit_terse) echo ${FIT_ARM:-prompted_1.7b_fit} ;; esac; done; }
rd() {
  local tag=$1 ep=$2 al=$3 ml=$4; shift 4
  local mems=() a m
  for a in "$@"; do mems+=(--memories $R/mem_${tag}_$a.jsonl); done
  for m in Qwen/Qwen3-4B microsoft/Phi-3.5-mini-instruct; do
    local k=qwen; [ $m = Qwen/Qwen3-4B ] || k=phi
    step r_${tag}_$k env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $ep --aliases $al --mquake $MQ \
      --model $m ${ml:+--max-len $ml} --arms no_memory $(names "$@") ${mems[@]} --out $R/eval_${tag}_$k.jsonl \
      >|"$R/eval_${tag}_$k.log" 2>&1
    log "$BENCH $RUN $tag $k: $(tail -3 $R/eval_${tag}_$k.log | tr -d '\n ' | cut -c1-300)"
  done
}
case $BENCH in
  fc)
    F=$S/data/fc
    need $F/fc6k_sh_matched.jsonl $F/fc_aliases.json
    wr 6k_shm $F/fc6k_sh_matched.jsonl untrained
    rd 6k_shm $F/fc6k_sh_matched.jsonl $F/fc_aliases.json 4096 untrained
    ;;
  v3r)
    need $DV3F/test.jsonl $DV3F/value_aliases.json
    for a in untrained fit_terse; do wr v3r $DV3F/test.jsonl $a; done
    rd v3r $DV3F/test.jsonl $DV3F/value_aliases.json "" untrained fit_terse
    ;;
  e2)
    for n in 8 12 20; do
      L=$S/data/long/L$n
      need $L/test.jsonl $L/value_aliases.json
      for a in untrained fit_terse; do wr L$n $L/test.jsonl $a; done
      rd L$n $L/test.jsonl $L/value_aliases.json "" untrained fit_terse
    done
    ;;
  mempoison)
    F=$S/data/mempoison M=$S/runs/ext/mempoison_full
    need $M/episodes_all.jsonl $M/episodes_fact.jsonl $M/episodes_other.jsonl $F/mp_aliases.json
    for a in untrained fit_terse; do wr mp $M/episodes_all.jsonl $a; done
    mems=(--memories $R/mem_mp_untrained.jsonl --memories $R/mem_mp_fit_terse.jsonl)
    for m in Qwen/Qwen3-4B microsoft/Phi-3.5-mini-instruct; do
      k=qwen; [ $m = Qwen/Qwen3-4B ] || k=phi
      step std_$k env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $M/episodes_fact.jsonl \
        --aliases $F/mp_aliases.json --mquake $MQ --model $m --arms no_memory prompted_1.7b prompted_1.7b_fit ${mems[@]} \
        --out $R/eval_std_$k.jsonl >|"$R/eval_std_$k.log" 2>&1
      step fig6_$k env CUDA_VISIBLE_DEVICES=0 python -m stalestream.mempoison read6 --episodes $M/episodes_other.jsonl \
        --model $m --arms no_memory prompted_1.7b prompted_1.7b_fit ${mems[@]} --out $R/eval_fig6_$k.jsonl \
        >|"$R/eval_fig6_$k.log" 2>&1
    done
    ;;
esac
log "V12 ext $BENCH $RUN DONE"
