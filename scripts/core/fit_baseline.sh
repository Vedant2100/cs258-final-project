#!/usr/bin/env bash
source scripts/core/common.sh
SP=$1
EP=$(split_file $SP)
R=$S/runs/core/fit_$SP
CHOICE=$S/runs/core/fit_choice.json
mkdir -p "$R"
log_code
need $EP $AL
if [ "$SP" = val ]; then
  for v in fit_lines fit_tokens fit_terse; do
    step $v env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP --model Qwen/Qwen3-1.7B \
      --prompt-variant $v --arm prompted_1.7b_$v --out $R/$v.jsonl >|"$R/$v.log" 2>&1
  done
  step reader_val env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
    --arms prompted_1.7b_fit_lines prompted_1.7b_fit_tokens prompted_1.7b_fit_terse \
    --memories $R/fit_lines.jsonl --memories $R/fit_tokens.jsonl --memories $R/fit_terse.jsonl \
    --out $R/eval_variants_val.jsonl >|"$R/eval_variants_val.log" 2>&1
  python - "$R/eval_variants_val.jsonl" "$CHOICE" <<'PY' | tee -a $R/progress.log
import json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
em = {}
for r in rows:
    em.setdefault(r["arm"], []).append(r["qa_exact_match"])
em = {a: round(statistics.mean(v), 4) for a, v in em.items()}
best = max(sorted(em), key=lambda a: em[a])
json.dump({"variant": best.removeprefix("prompted_1.7b_"), "val_em": em}, open(sys.argv[2], "w"))
print(json.dumps({"fit_choice": best, "val_em": em}))
PY
fi
need $CHOICE
V=$(python -c "import json; print(json.load(open('$CHOICE'))['variant'])")
step fit env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP --model Qwen/Qwen3-1.7B \
  --prompt-variant $V --arm prompted_1.7b_fit --out $R/prompted_1.7b_fit.jsonl >|"$R/fit.log" 2>&1
step reader env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
  --arms prompted_1.7b_fit --memories $R/prompted_1.7b_fit.jsonl --out $R/eval_$SP.jsonl >|"$R/eval_$SP.log" 2>&1
step reader_phi env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
  --model microsoft/Phi-3.5-mini-instruct --arms prompted_1.7b_fit --memories $R/prompted_1.7b_fit.jsonl \
  --out $R/eval_${SP}_phi.jsonl >|"$R/eval_${SP}_phi.log" 2>&1
log "FIT $SP ($V): $(tail -3 $R/eval_$SP.log | tr -d '\n ')"
