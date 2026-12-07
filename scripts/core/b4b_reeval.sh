#!/usr/bin/env bash
: <<'DOC'
b4b re-evaluation at 1,024 tokens (STATUS 2026-11-24 b4b preregistration; eval only, 1 GPU). The three
repetition-penalty writers are re-run on fresh exactly as the §8.2 primary b1024 configuration (budget_sweep.sh):
stored-memory cut 1,024, prompt states 160, generation cap 2,048, max-len 6144; read by Qwen3-4B and Phi-3.5. The
duplicate-line share is computed later from the writer traces with the same metric as in training.

  bash scripts/core/b4b_reeval.sh
DOC
source scripts/core/common.sh
EP=$(split_file fresh)
R=$S/runs/ext/b4b_reeval_b1024
mkdir -p "$R"
log_code
need $EP $AL $MQ
MEMS=(); NAMES=(no_memory)
for s in 0 1 2; do
  ad=$S/runs/ext/grpo_reppen0.5_lr3e-5_s$s/adapter_final
  need $ad/adapter_config.json
  step w_s$s env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP --arm reppen_s$s --lora $ad \
    --budget 1024 --prompt-budget 160 --max-tokens 2048 --max-len 6144 --out $R/mem_b1024_reppen_s$s.jsonl \
    >|"$R/mem_b1024_reppen_s$s.log" 2>&1
  MEMS+=(--memories $R/mem_b1024_reppen_s$s.jsonl); NAMES+=(reppen_s$s)
done
step r_qwen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
  --max-len 4096 --arms ${NAMES[@]} ${MEMS[@]} --out $R/eval_b1024_qwen.jsonl >|"$R/eval_b1024_qwen.log" 2>&1
step r_phi env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
  --model microsoft/Phi-3.5-mini-instruct --max-len 4096 --arms ${NAMES[@]} ${MEMS[@]} \
  --out $R/eval_b1024_phi.jsonl >|"$R/eval_b1024_phi.log" 2>&1
log "b4b b1024: $(tail -3 $R/eval_b1024_qwen.log | tr -d '\n ' | cut -c1-400)"
log "b4b reeval DONE"
