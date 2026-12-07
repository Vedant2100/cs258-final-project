#!/usr/bin/env bash
: <<'DOC'
S2 memory-budget points 80 / 320 / 640 / 1280 (STATUS 2026-12-01 preregistration, 2026-12-03 audit 2 G1 and G3;
eval only, existing writers, 1 GPU, v4 fresh). §8.2 primary protocol: prompt states 160, cut B, generation cap
2 x B, writer max-len 6144 (8192 at B = 1280 only if the in-job check below needs it), reader max-len 4096;
Qwen3-4B and Phi-3.5.

Order: (1) adapter sha256[:16] of every GRPO / DPO / iterDPO adapter against verification/out/node_hashes.txt;
(2) parity (G3): fit_terse at B = 160, cap 320, runs k1-k3, read by Qwen3-4B; pass if the 3-run range of EM
includes 0.3833 or the 3-run mean is within 0.015 of it, else stop before any S2 number; (3) max-len check: the
longest fresh writer prompt carrying a B-token memory plus the 2 x B cap, per B, written to progress.log; (4) per B:
untrained and fit_terse runs k1-k3 (G1 pseudo-seeds), GRPO / DPO / iterDPO s0-s2 once; reader calls per run k (k1
holds no_memory and every trained arm as well).

  bash scripts/core/s2_budgets.sh
DOC
source scripts/core/common.sh
EP=$(split_file fresh)
R=$S/runs/ext/s2_budgets
mkdir -p "$R"
log_code
need $EP $AL $MQ
H=verification/out/node_hashes.txt
need $H
TRAINED="grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2"
adir() {
  case $1 in
    grpo_s*) echo runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final ;;
    dpo_s*) echo runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final ;;
    iterdpo_s*) echo runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final ;;
  esac
}
for a in $TRAINED; do
  f=$(adir $a)/adapter_model.safetensors
  want=$(awk -v p=$f '$3 == p {print $1}' $H)
  got=$(sha256sum $S/$f | cut -c1-16)
  [ -n "$want" ] && [ "$got" = "$want" ] || { log "S2 adapter hash mismatch $a: got $got want $want"; exit 1; }
done
log "S2 adapter hashes OK (9)"
writer_args() {
  case $1 in
    untrained*) echo "--arm prompted_1.7b" ;;
    fit_terse*) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    *) echo "--arm $1 --lora $S/$(adir $1)" ;;
  esac
}
ML=6144
wr() {
  local tag=$1 B=$2 a=$3 ml=$4
  step w_${tag}_$a env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP $(writer_args $a) \
    --budget $B --prompt-budget 160 --max-tokens $((2 * B)) --max-len $ml \
    --out $R/mem_${tag}_$a.jsonl >|"$R/mem_${tag}_$a.log" 2>&1
}
rd() {
  local tag=$1; shift
  local mems=() names=() a
  for a in "$@"; do
    if [ $a = no_memory ]; then names+=(no_memory); continue; fi
    mems+=(--memories $R/mem_$a.jsonl); names+=($(head -1 $R/mem_$a.jsonl | python -c "import json,sys; print(json.load(sys.stdin)['arm'])"))
  done
  step r_${tag}_qwen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --max-len 4096 --arms ${names[@]} ${mems[@]} --out $R/eval_${tag}_qwen.jsonl >|"$R/eval_${tag}_qwen.log" 2>&1
  step r_${tag}_phi env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --model microsoft/Phi-3.5-mini-instruct --max-len 4096 --arms ${names[@]} ${mems[@]} \
    --out $R/eval_${tag}_phi.jsonl >|"$R/eval_${tag}_phi.log" 2>&1
}

for k in 1 2 3; do
  wr b160_k$k 160 fit_terse $ML
  step r_parity_k$k env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --max-len 4096 --arms prompted_1.7b_fit --memories $R/mem_b160_k${k}_fit_terse.jsonl \
    --out $R/eval_parity_k$k.jsonl >|"$R/eval_parity_k$k.log" 2>&1
done
if ! python - $R/eval_parity_k1.jsonl $R/eval_parity_k2.jsonl $R/eval_parity_k3.jsonl >>$R/progress.log <<'PY'
import json, statistics, sys
em = [round(statistics.mean(json.loads(l)["qa_exact_match"] for l in open(p)), 4) for p in sys.argv[1:]]
ref = 0.3833
ok = min(em) <= ref <= max(em) or abs(statistics.mean(em) - ref) <= 0.015
print(json.dumps({"parity_fit_terse_b160_fresh_em_runs": em, "mean": round(statistics.mean(em), 4), "reference": ref,
                  "rule": "range includes ref or |mean - ref| <= 0.015", "pass": ok}))
sys.exit(0 if ok else 3)
PY
then
  log "S2 PARITY FAILED, stopping before any S2 number: $(tail -1 $R/progress.log)"
  exit 1
fi
log "S2 parity: $(tail -1 $R/progress.log)"

python - $EP $R/max_len.json >>$R/progress.log <<'PY'
import json, sys
from transformers import AutoTokenizer
from stalestream.writer import build_prompt
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
eps = [json.loads(l) for l in open(sys.argv[1])]
filler = tok.encode(" ".join(["record"] * 3000))
out = {}
for B in (80, 320, 640, 1280):
    mem = tok.decode(filler[:B])
    m = max(len(tok.encode(build_prompt(tok, mem, sess, s, budget=160, variant=v)))
            for ep in eps for s, sess in enumerate(ep["sessions"]) for v in ("default", "fit_terse"))
    out[B] = {"longest_prompt": m, "plus_cap": m + 2 * B, "max_len": 6144 if m + 2 * B <= 6144 else 8192}
json.dump(out, open(sys.argv[2], "w"))
print(json.dumps({"s2_max_len_check": out}))
PY
need_ml() { python -c "import json; print(json.load(open('$R/max_len.json'))['$1']['max_len'])"; }
log "S2 max-len check: $(tail -1 $R/progress.log)"

for B in 80 320 640 1280; do
  ml=$(need_ml $B)
  for k in 1 2 3; do
    wr b${B}_k$k $B untrained $ml
    wr b${B}_k$k $B fit_terse $ml
  done
  for a in $TRAINED; do wr b${B}_k1 $B $a $ml; done
  rd b${B}_k1 no_memory b${B}_k1_untrained b${B}_k1_fit_terse $(for a in $TRAINED; do echo b${B}_k1_$a; done)
  for k in 2 3; do rd b${B}_k$k b${B}_k${k}_untrained b${B}_k${k}_fit_terse; done
  log "S2 b$B k1: $(tail -3 $R/eval_b${B}_k1_qwen.log | tr -d '\n ' | cut -c1-400)"
done
log "S2 DONE"
