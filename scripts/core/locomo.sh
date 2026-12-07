#!/usr/bin/env bash
: <<'DOC'
LoCoMo (STATUS 2026-12-01 preregistration; 2026-12-03 audit 2 G1; eval only, existing core adapters, 1 GPU).

Build data/locomo from the sha-pinned locomo10.json (stalestream.locomo build); adapter sha256[:16] against
verification/out/node_hashes.txt; CPU check of the longest full-context reader prompt (must fit 32,768); writers:
untrained and fit_terse runs k1-k3 (G1 pseudo-seeds), GRPO / DPO / iterDPO / RFT s0-s2 once; readers Qwen3-4B
and Phi-3.5 with the official prompts (stalestream.locomo read), one call per run k (k1: no_memory, every writer
arm and locomo_full_context, the labelled reference without a CI; k2, k3: no_memory, untrained, fit_terse).
Reads use gpu-mem 0.92 (Phi-3.5 at 32,768 needs more KV cache than 0.85 leaves; LME 331208 failed on it).
Scoring (official eval_question_answering) runs on CPU at home (stalestream/locomo_report.py).

  bash scripts/core/locomo.sh
DOC
source scripts/core/common.sh
F=$S/data/locomo
R=$S/runs/ext/locomo
mkdir -p "$R" "$F"
log_code
SRC=$HOME/stalestream-data/data/LoCoMo/locomo10.json
GU=$HOME/stalestream-data/data/LoCoMo/src/gpt_utils.py
need $SRC $GU
python -m stalestream.locomo build --data $SRC --out-dir $F >|"$R/build.log" 2>&1 || { log "LoCoMo build failed"; exit 1; }
log "locomo build: $(tr -d '\n ' < $F/locomo_build_report.json | cut -c1-300)"
EP=$F/locomo.jsonl
python - $F/locomo_full_context_mem.jsonl $GU >>$R/progress.log <<'PY' || { log "LoCoMo full context exceeds 32768"; exit 1; }
import json, sys
from pathlib import Path
from transformers import AutoTokenizer
from stalestream.locomo import official
p, p5, _ = official(Path(sys.argv[2]))
out = {}
for m in ("Qwen/Qwen3-4B", "microsoft/Phi-3.5-mini-instruct"):
    tok = AutoTokenizer.from_pretrained(m)
    out[m] = max(len(tok.encode(r["memory"] + "\n\n" + p5.format("x " * 60))) for r in map(json.loads, open(sys.argv[1]))) + 32 + 64
print(json.dumps({"locomo_full_context_longest_tokens_plus_margin": out}))
sys.exit(0 if max(out.values()) <= 32768 else 1)
PY
log "locomo max-len check: $(tail -1 $R/progress.log)"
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
  [ -n "$want" ] && [ "$got" = "$want" ] || { log "LoCoMo adapter hash mismatch $a: got $got want $want"; exit 1; }
done
log "LoCoMo adapter hashes OK (12)"
writer_args() {
  case $1 in
    untrained*) echo "--arm untrained" ;;
    fit_terse*) echo "--arm fit_terse --prompt-variant fit_terse" ;;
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
rd() {
  local tag=$1 model=$2; shift 2
  local mems=() a
  for a in "$@"; do mems+=(--memories $a); done
  step r_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.locomo read --episodes $EP --gpt-utils $GU --model $model --gpu-mem 0.92 \
    ${mems[@]} --arms $ARMS --out $R/eval_$tag.jsonl >|"$R/eval_$tag.log" 2>&1
  log "locomo $tag: $(tail -1 $R/eval_$tag.log | cut -c1-300)"
}
for m in "qwen Qwen/Qwen3-4B" "phi microsoft/Phi-3.5-mini-instruct"; do
  set -- $m
  ARMS="no_memory untrained fit_terse $TRAINED locomo_full_context"
  rd k1_$1 $2 $R/mem_untrained_k1.jsonl $R/mem_fit_terse_k1.jsonl $(for a in $TRAINED; do echo $R/mem_$a.jsonl; done) \
    $F/locomo_full_context_mem.jsonl
  ARMS="no_memory untrained fit_terse"
  for k in 2 3; do rd k${k}_$1 $2 $R/mem_untrained_k$k.jsonl $R/mem_fit_terse_k$k.jsonl; done
done
log "LoCoMo DONE"
