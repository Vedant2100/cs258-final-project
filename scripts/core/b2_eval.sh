#!/usr/bin/env bash
: <<'DOC'
b2 comparison arms (STATUS 2026-12-01 b2 design; 2026-12-03 audit 2 G1 and G6; eval only, 1 GPU, v4 fresh).

At each B in {512, 1024}, with the prompt stating B (--prompt-budget B), stored cut B, generation cap 2 x B, writer
max-len 6144 and reader max-len 4096, as the GRPO@B runs' own evaluation (grpo_writer.sh with BUDGET): GRPO@160
s0-s2 (the core adapters) rewritten at B; untrained and fit_terse runs k1-k3 (G1 pseudo-seeds; fit_terse keeps the
160-token variant choice, not re-selected at B, G6). Readers Qwen3-4B and Phi-3.5, one call per run k (k1 also holds
no_memory and the GRPO@160 seeds). The GRPO@B seeds are evaluated by grpo_writer.sh.

  bash scripts/core/b2_eval.sh
DOC
source scripts/core/common.sh
EP=$(split_file fresh)
R=$S/runs/ext/b2_eval
mkdir -p "$R"
log_code
need $EP $AL $MQ
H=verification/out/node_hashes.txt
for s in 0 1 2; do
  f=runs/core/grpo_lr3e-5_s$s/adapter_final/adapter_model.safetensors
  want=$(awk -v p=$f '$3 == p {print $1}' $H); got=$(sha256sum $S/$f | cut -c1-16)
  [ -n "$want" ] && [ "$got" = "$want" ] || { log "b2 eval adapter hash mismatch s$s"; exit 1; }
done
writer_args() {
  case $1 in
    untrained*) echo "--arm prompted_1.7b" ;;
    fit_terse*) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    grpo160_s*) echo "--arm $1 --lora $S/runs/core/grpo_lr3e-5_${1#grpo160_}/adapter_final" ;;
  esac
}
for B in 512 1024; do
  wr() {
    step w_b${B}_$1 env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $1) \
      --budget $B --prompt-budget $B --max-tokens $((2 * B)) --max-len 6144 --out $R/mem_b${B}_$1.jsonl \
      >|"$R/mem_b${B}_$1.log" 2>&1
  }
  for a in grpo160_s0 grpo160_s1 grpo160_s2; do wr $a; done
  for k in 1 2 3; do wr untrained_k$k; wr fit_terse_k$k; done
  for m in "qwen Qwen/Qwen3-4B" "phi microsoft/Phi-3.5-mini-instruct"; do
    set -- $m
    for k in 1 2 3; do
      arms=(no_memory); mems=()
      fs="untrained_k$k fit_terse_k$k"
      [ $k = 1 ] && fs="$fs grpo160_s0 grpo160_s1 grpo160_s2"
      for a in $fs; do arms+=($(writer_args $a | awk '{print $2}')); mems+=(--memories $R/mem_b${B}_$a.jsonl); done
      step r_b${B}_k${k}_$1 env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL \
        --mquake $MQ --model $2 --max-len 4096 --arms ${arms[@]} ${mems[@]} --out $R/eval_b${B}_k${k}_$1.jsonl \
        >|"$R/eval_b${B}_k${k}_$1.log" 2>&1
    done
  done
  log "b2 eval b$B: $(tail -3 $R/eval_b${B}_k1_qwen.log | tr -d '\n ' | cut -c1-300)"
done
log "b2 eval DONE"
