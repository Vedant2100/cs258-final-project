#!/usr/bin/env bash
: <<'DOC'
V12 reader completion (advisor, 2026-12-03): the reader rows that the V12 reruns lacked. The r1 / r2 fresh memories
of untrained (prompted_1.7b) and fit_terse (prompted_1.7b_fit) from runs/ext/v12_reruns are read, reads only, with
each reader exactly as its original call: Qwen3-1.7B (§9.1 crossed reader, b1_self_answer.sh), Llama-3.1-8B-Instruct
@ 0e9e39f2 (§8.10 E1, llama_reader.sh) and Qwen3-32B-AWQ (§8.1, reader32b.sh: gpu-mem 0.92, max-len 2048).
Writes runs/ext/v12_reruns/<RUN>/eval_writers_{17b,llama,32b}.jsonl.

  bash scripts/core/v12_readers.sh      (1 GPU)
DOC
source scripts/core/common.sh
EP=$(split_file fresh)
R=$S/runs/ext/v12_reruns
log_code
need $EP $AL $MQ
for run in r1 r2; do
  M=$R/$run
  need $M/prompted_1.7b.jsonl $M/prompted_1.7b_fit.jsonl
  mems=(--memories $M/prompted_1.7b.jsonl --memories $M/prompted_1.7b_fit.jsonl)
  step r17b_$run env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --model Qwen/Qwen3-1.7B --arms prompted_1.7b prompted_1.7b_fit ${mems[@]} --out $M/eval_writers_17b.jsonl \
    >|"$M/eval_writers_17b.log" 2>&1
  step rllama_$run env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --model meta-llama/Llama-3.1-8B-Instruct --arms prompted_1.7b prompted_1.7b_fit ${mems[@]} \
    --out $M/eval_writers_llama.jsonl >|"$M/eval_writers_llama.log" 2>&1
  step r32b_$run env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --model Qwen/Qwen3-32B-AWQ --gpu-mem 0.92 --max-len 2048 --arms prompted_1.7b prompted_1.7b_fit ${mems[@]} \
    --out $M/eval_writers_32b.jsonl >|"$M/eval_writers_32b.log" 2>&1
  log "V12 readers $run: 17b $(tail -2 $M/eval_writers_17b.log | tr -d '\n ' | cut -c1-200) llama $(tail -2 $M/eval_writers_llama.log | tr -d '\n ' | cut -c1-200) 32b $(tail -2 $M/eval_writers_32b.log | tr -d '\n ' | cut -c1-200)"
done
log "V12 readers DONE"
