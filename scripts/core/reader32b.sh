#!/usr/bin/env bash
source scripts/core/common.sh
EP=$(split_file fresh)
R=$S/runs/ext/reader32b
mkdir -p "$R"
log_code
C=$S/runs/core
need $EP $AL $MQ $C/baselines_fresh/eval_fresh.jsonl $C/fit_fresh/eval_fresh.jsonl
mems=(--memories $C/baselines_fresh/eval_fresh.jsonl --memories $C/fit_fresh/eval_fresh.jsonl)
names=(oracle no_memory extract_rules_32b_ctx prompted_1.7b prompted_1.7b_fit)
for spec in grpo:grpo_lr3e-5 dpo:dpo_lr5e-5_ep3 iterdpo:iterdpo_lr5e-5_ep3_b0.1 rft:rft_lr1e-4_ep2; do
  m=${spec%%:*} d=${spec#*:}
  for s in 0 1 2; do
    src=$C/${d}_s$s/mem_${m}_fresh.jsonl
    need $src
    python -c "import json,sys; [print(json.dumps({**json.loads(l), 'arm': sys.argv[2]})) for l in open(sys.argv[1])]" \
      $src ${m}_s$s >| $R/mem_${m}_s$s.jsonl
    mems+=(--memories $R/mem_${m}_s$s.jsonl); names+=(${m}_s$s)
  done
done
step read32b env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
  --model Qwen/Qwen3-32B-AWQ --gpu-mem 0.92 --max-len 2048 --arms ${names[@]} ${mems[@]} --out $R/eval_32b.jsonl >|"$R/eval_32b.log" 2>&1
log "eval 32b: $(tail -3 $R/eval_32b.log | tr -d '\n ' | cut -c1-600)"
log "reader32b DONE"
