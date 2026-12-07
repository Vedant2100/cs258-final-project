#!/usr/bin/env bash
source scripts/core/common.sh
SP=$1
EP=$(split_file $SP)
R=$S/runs/core/results_$SP
mkdir -p "$R"
need $EP $AL $MQ
BE=$S/runs/core/baselines_$SP/eval_$SP.jsonl
[ -f "$BE" ] || { BE=$S/runs/core/baselines_$SP/eval_early_$SP.jsonl; echo "results $SP: full baselines eval missing, using early eval (32B-ctx pipelines only)"; }
need $BE
for reader in qwen phi; do
  sfx=""; [ $reader = qwen ] || sfx=_phi
  be=${BE%.jsonl}$sfx.jsonl
  [ -f "$be" ] || { echo "results $SP $reader: no baselines eval, skipped"; continue; }
  ARGS=()
  for a in $(python -c "import json,sys; print(' '.join(dict.fromkeys(json.loads(l)['arm'] for l in open(sys.argv[1]))))" "$be"); do
    ARGS+=(--arm "$a=$be@$a")
  done
  fe=$S/runs/core/fit_$SP/eval_$SP$sfx.jsonl
  REF=""
  [ -f "$fe" ] && { ARGS+=(--arm "prompted_1.7b_fit=$fe@prompted_1.7b_fit"); REF="--ref prompted_1.7b_fit"; }
  for spec in ${EXTRA_ARMS:-}; do
    name=${spec%%=*}; paths=${spec#*=}
    [ $reader = qwen ] || paths=$(echo "$paths" | sed "s/\.jsonl/$sfx.jsonl/g")
    ARGS+=(--arm "$name=$paths")
  done
  python -m stalestream.report --episodes $EP --aliases $AL --mquake $MQ "${ARGS[@]}" $REF \
    --out $R/report_$reader.jsonl >|$R/report_$reader.log 2>&1 || { echo "results $SP $reader: report failed: $(tail -3 $R/report_$reader.log)"; exit 1; }
  python -m stalestream.results_table $R/report_$reader.jsonl --title "$SP / reader $reader" | tee $R/table_$reader.md
done
