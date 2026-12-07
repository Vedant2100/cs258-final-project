#!/usr/bin/env bash
source scripts/core/common.sh
SP=$1
EP=$(split_file $SP)
R=$S/runs/core/baselines_$SP
mkdir -p "$R"
log_code

need $EP $AL $MQ

early_gate() {
  step early_reader env CUDA_VISIBLE_DEVICES=$LANE1_GPU python -m stalestream.reader --episodes $EP --aliases $AL \
    --mquake $MQ --arms oracle no_memory extract_rules_32b_ctx newest_wins_32b_ctx \
    --memories $R/extract_rules_32b_ctx.jsonl --memories $R/newest_wins_32b_ctx.jsonl \
    --out $R/eval_early_$SP.jsonl >|"$R/eval_early_$SP.log" 2>&1
  python headroom_gate.py $R/eval_early_$SP.jsonl --baseline no_memory --baseline extract_rules_32b_ctx \
    --baseline newest_wins_32b_ctx >|$R/gate_early.json 2>$R/gate_early.err || true
  log "EARLY GATE $SP (vs 32B-ctx pipelines only, preliminary): $(python -c "import json;d=json.load(open('$R/gate_early.json'));print(d['oracle'],d['strongest_nonprivileged_baseline'],d['oracle_minus_strongest'],d['paired_bootstrap_gap_95_percent'],'PASS' if d['pass'] else 'FAIL')" 2>&1)"
}

lane0() {
  for m in 1.7B 4B; do
    step prompted_${m,,} env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $EP --model Qwen/Qwen3-$m \
      --arm prompted_${m,,} --out $R/prompted_${m,,}.jsonl >|"$R/prompted_${m,,}.log" 2>&1
  done
  step extract_rules_1.7b env CUDA_VISIBLE_DEVICES=0 python -m stalestream.extract --episodes $EP --mquake $MQ \
    --model Qwen/Qwen3-1.7B --arm extract_rules_1.7b --out $R/extract_rules_1.7b.jsonl >|"$R/extract_rules_1.7b.log" 2>&1
  step extract_rules_1.7b_ctx env CUDA_VISIBLE_DEVICES=0 python -m stalestream.extract --episodes $EP --mquake $MQ \
    --model Qwen/Qwen3-1.7B --context session --arm extract_rules_1.7b_ctx --out $R/extract_rules_1.7b_ctx.jsonl \
    >|"$R/extract_rules_1.7b_ctx.log" 2>&1
  step extract_rules env CUDA_VISIBLE_DEVICES=0 python -m stalestream.extract --episodes $EP --mquake $MQ \
    --model Qwen/Qwen3-4B --arm extract_rules --out $R/extract_rules.jsonl >|"$R/extract_rules.log" 2>&1
  step extract_rules_4b_ctx env CUDA_VISIBLE_DEVICES=0 python -m stalestream.extract --episodes $EP --mquake $MQ \
    --model Qwen/Qwen3-4B --context session --arm extract_rules_4b_ctx --out $R/extract_rules_4b_ctx.jsonl \
    >|"$R/extract_rules_4b_ctx.log" 2>&1
  for m in 1.7B 4B; do
    step knows_${m,,} env CUDA_VISIBLE_DEVICES=0 python -m stalestream.probe_knowledge --episodes $EP --mquake $MQ \
      --aliases $AL --model Qwen/Qwen3-$m --out $R/knows_${m,,}.jsonl >|"$R/knows_${m,,}.log" 2>&1
  done
  log "lane0 done"
}

L1DEV=$LANE1_GPU; TPARG=""
[ "${TP32:-1}" = 1 ] || { L1DEV=$(seq -s, 0 $((TP32 - 1))); TPARG="--tp $TP32"; }

lane1() {
  step extract_rules_32b_ctx env CUDA_VISIBLE_DEVICES=$L1DEV python -m stalestream.extract --episodes $EP --mquake $MQ \
    --model Qwen/Qwen3-32B-AWQ --gpu-mem 0.93 $TPARG --context session --arm extract_rules_32b_ctx \
    --out $R/extract_rules_32b_ctx.jsonl --newest-out $R/newest_wins_32b_ctx.jsonl --dump $R/dump_32b_ctx.jsonl \
    >|"$R/extract_rules_32b_ctx.log" 2>&1
  early_gate
  step extract_rules_32b env CUDA_VISIBLE_DEVICES=$L1DEV python -m stalestream.extract --episodes $EP --mquake $MQ \
    --model Qwen/Qwen3-32B-AWQ --gpu-mem 0.93 $TPARG --arm extract_rules_32b --out $R/extract_rules_32b.jsonl \
    >|"$R/extract_rules_32b.log" 2>&1
  step prompted_32b env CUDA_VISIBLE_DEVICES=$L1DEV python -m stalestream.writer --episodes $EP --model Qwen/Qwen3-32B-AWQ \
    --arm prompted_32b --gpu-mem 0.93 $TPARG --max-len 3072 --out $R/prompted_32b.jsonl >|"$R/prompted_32b.log" 2>&1
  log "lane1 done"
}

wait_all() {
  local rc=0 p
  for p in "$@"; do wait "$p" || rc=1; done
  [ $rc = 0 ] || { log "a lane failed; finished steps are kept and skipped on rerun"; exit 1; }
}

log "baselines $SP ($EP) ONLY=${ONLY:-all} TP32=${TP32:-1}"
if [ "${ONLY:-}" = lane1 ]; then
  lane1
  log "BASELINES $SP lane1 DONE"
  exit 0
elif [ "${ONLY:-}" = rest ]; then
  for f in extract_rules_32b_ctx extract_rules_32b prompted_32b; do need $R/$f.jsonl; done
  lane0
elif [ "$LAYOUT" = 1gpu ]; then
  lane1
  lane0
else
  lane0 & P0=$!
  lane1 & P1=$!
  wait_all $P0 $P1
fi

LLM_ARMS="prompted_1.7b prompted_4b prompted_32b extract_rules_1.7b extract_rules_1.7b_ctx extract_rules extract_rules_4b_ctx extract_rules_32b extract_rules_32b_ctx newest_wins_32b_ctx"
MEMS=""; for a in $LLM_ARMS; do MEMS="$MEMS --memories $R/$a.jsonl"; done
ARMS="oracle no_memory write_all bm25 $LLM_ARMS"
step reader_qwen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
  --arms $ARMS $MEMS --out $R/eval_$SP.jsonl >|"$R/eval_$SP.log" 2>&1 &
P0=$!
[ "$LAYOUT" = 2gpu ] || { wait_all $P0; P0=; }
step reader_phi env CUDA_VISIBLE_DEVICES=$LANE1_GPU python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
  --arms $ARMS $MEMS --model microsoft/Phi-3.5-mini-instruct --out $R/eval_${SP}_phi.jsonl \
  >|"$R/eval_${SP}_phi.log" 2>&1 &
P1=$!
wait_all $P0 $P1
log "reader: $(tail -18 $R/eval_$SP.log | tr -d '\n ')"

BL=""; for a in no_memory write_all bm25 $LLM_ARMS; do BL="$BL --baseline $a"; done
set +e
python headroom_gate.py $R/eval_$SP.jsonl $BL >|$R/gate.json 2>$R/gate.err
rc=$?
set -e
python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if 'pass' in d else 1)" $R/gate.json 2>/dev/null \
  || { log "GATE $SP: headroom_gate.py crashed (rc $rc): $(tail -1 $R/gate.err)"; exit 1; }
log "GATE $SP: $(python -c "import json;d=json.load(open('$R/gate.json'));print(d['oracle'],d['strongest_nonprivileged_baseline'],d['oracle_minus_strongest'],d['paired_bootstrap_gap_95_percent'],'PASS' if d['pass'] else 'FAIL')")"
log "BASELINES $SP DONE"
