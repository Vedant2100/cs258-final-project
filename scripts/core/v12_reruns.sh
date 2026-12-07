#!/usr/bin/env bash
: <<'DOC'
V12 run-to-run variance of single-config arms (STATUS 2026-12-02 preregistration). One rerun RUN (r1 or r2) of
the original commands on v4 fresh, writer and reader both rerun:
  STAGE=writers (1 GPU): prompted_1.7b, prompted_1.7b_fit (variant fit_terse), prompted_4b; one Qwen3-4B and one
    Phi-3.5 reader call over the three arms.
  STAGE=extract32 (2 GPUs, tp 2 as the originals): extract_rules_32b_ctx extraction with --dump.
  STAGE=pipes (1 GPU): extract_rules_1.7b extraction with --dump, the matched resolution of both pipelines
    (unbounded, full-record, plain), and one Qwen3-4B and one Phi-3.5 reader call over the six arms.

  RUN=r1 STAGE=writers bash scripts/core/v12_reruns.sh
DOC
source scripts/core/common.sh
RUN=${RUN:?RUN=r1|r2}
STAGE=${STAGE:?STAGE=writers|extract32|pipes}
EP=$(split_file fresh)
R=$S/runs/ext/v12_reruns/$RUN
mkdir -p "$R"
log_code
need $EP $AL $MQ

rd() {
  local tag=$1; shift
  local names=() mems=() f
  for f in "$@"; do names+=($(head -1 $f | python -c "import json,sys; print(json.load(sys.stdin)['arm'])")); mems+=(--memories $f); done
  step r_${tag}_qwen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --arms ${names[@]} ${mems[@]} --out $R/eval_${tag}.jsonl >|"$R/eval_${tag}.log" 2>&1
  step r_${tag}_phi env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --model microsoft/Phi-3.5-mini-instruct --arms ${names[@]} ${mems[@]} --out $R/eval_${tag}_phi.jsonl \
    >|"$R/eval_${tag}_phi.log" 2>&1
  log "$RUN $tag: $(tail -3 $R/eval_${tag}.log | tr -d '\n ' | cut -c1-500)"
}

case $STAGE in
  writers)
    step w_untrained env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP --model Qwen/Qwen3-1.7B \
      --arm prompted_1.7b --out $R/prompted_1.7b.jsonl >|"$R/prompted_1.7b.log" 2>&1
    step w_fit env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP --model Qwen/Qwen3-1.7B \
      --prompt-variant fit_terse --arm prompted_1.7b_fit --out $R/prompted_1.7b_fit.jsonl >|"$R/prompted_1.7b_fit.log" 2>&1
    step w_4b env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP --model Qwen/Qwen3-4B \
      --arm prompted_4b --out $R/prompted_4b.jsonl >|"$R/prompted_4b.log" 2>&1
    rd writers $R/prompted_1.7b.jsonl $R/prompted_1.7b_fit.jsonl $R/prompted_4b.jsonl
    ;;
  extract32)
    step x_32b_ctx env CUDA_VISIBLE_DEVICES=0,1 python -m stalestream.extract --episodes $EP --mquake $MQ \
      --model Qwen/Qwen3-32B-AWQ --gpu-mem 0.93 --tp 2 --context session --arm extract_rules_32b_ctx \
      --out $R/extract_rules_32b_ctx.jsonl --dump $R/dump_extract_rules_32b_ctx.jsonl >|"$R/extract_rules_32b_ctx.log" 2>&1
    ;;
  pipes)
    step x_1.7b env CUDA_VISIBLE_DEVICES=0 python -m stalestream.extract --episodes $EP --mquake $MQ \
      --model Qwen/Qwen3-1.7B --arm extract_rules_1.7b --out $R/extract_rules_1.7b.jsonl \
      --dump $R/dump_extract_rules_1.7b.jsonl >|"$R/extract_rules_1.7b.log" 2>&1
    for a in extract_rules_32b_ctx extract_rules_1.7b; do
      need $R/dump_$a.jsonl
      step m_$a python -m stalestream.matched_pipeline --episodes $EP --mquake $MQ --dump $R/dump_$a.jsonl --rules full \
        --arm $a --out-dir $R/matched >|"$R/matched.$a.log" 2>&1
    done
    rd pipes $R/matched/extract_rules_32b_ctx_unbounded.jsonl $R/matched/extract_rules_32b_ctx_matched.jsonl \
      $R/matched/extract_rules_32b_ctx_matched_plain.jsonl $R/matched/extract_rules_1.7b_unbounded.jsonl \
      $R/matched/extract_rules_1.7b_matched.jsonl $R/matched/extract_rules_1.7b_matched_plain.jsonl
    ;;
esac
log "V12 $RUN $STAGE DONE"
