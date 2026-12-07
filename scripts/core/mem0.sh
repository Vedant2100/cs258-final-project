#!/usr/bin/env bash
: <<'DOC'
Mem0 baseline (STATUS 2026-12-01 Mem0 preregistration; 2026-12-03 audit 2 G1 and G4; eval only).

The LLM is our vLLM server from the locked GPU env (`vllm serve`, OpenAI-compatible, --default-chat-template-kwargs
'{"enable_thinking": false}', --seed = the run's sampling seed); Mem0 runs in its own CPU-only venv per release
($HOME/stalestream-data/mem0_venv_<version>, lock files infra/requirements-mem0-<version>-lock.txt) through
stalestream/mem0_run.py, with HF_HOME=$HOME/stalestream-data/hf_mem0 (embedder and writer tokenizer at pinned
revisions, offline) and MEM0_TELEMETRY=False. A background `ss -tpn` sampler logs every connection the job opens.

STAGE=gate (1 GPU): 20 val episodes, Qwen3-1.7B backend, seed 0: 1.0.11 matched, 2.2.1 matched, 2.2.1 unbounded;
then verification/mem0_gate.py (stored memories or logged empty extraction, dates in created_at and the render,
renders <= 160 tokens after every session, no <think>, <= 1% failed add() calls, no posthog lookup, connection or
ss line; prints one UPDATE event for the hand check of G4). Exit non-zero on any failure.
STAGE=run BACKEND=17b (1 GPU) | 32b (2 GPUs, tp 2): seeds 0-2 (runs k1-k3), splits fresh and val; per seed and
split: 1.0.11 matched, 2.2.1 matched, 2.2.1 unbounded (which gives M-unbounded and M-native; 3 runs each, G1);
then Qwen3-4B and Phi-3.5 reads of every memory file, one reader call per split and run.

  STAGE=gate bash scripts/core/mem0.sh
  STAGE=run BACKEND=17b bash scripts/core/mem0.sh
DOC
source scripts/core/common.sh
STAGE=${STAGE:?STAGE=gate|run}
BACKEND=${BACKEND:-17b}
R=$S/runs/ext/mem0_gate
[ $STAGE = gate ] || R=$S/runs/ext/mem0_$BACKEND
mkdir -p "$R"
log_code
case $BACKEND in
  17b) MODEL=Qwen/Qwen3-1.7B TP=1 GPUS=0 ;;
  32b) MODEL=Qwen/Qwen3-32B-AWQ TP=2 GPUS=0,1 ;;
esac
PORT=8411
HFM=$HOME/stalestream-data/hf_mem0
for v in 2.2.1 1.0.11; do need $HOME/stalestream-data/mem0_venv_$v/bin/python; done
need $HFM
( while true; do ss -tpn 2>/dev/null | grep -v "127.0.0.1\|::1" >> $R/ss.log; sleep 5; done ) &
SSPID=$!
trap 'kill $SSPID ${VS:-} 2>/dev/null || true' EXIT
serve() {
  CUDA_VISIBLE_DEVICES=$GPUS vllm serve $MODEL --port $PORT --seed $1 --tensor-parallel-size $TP --max-model-len 8192 \
    --gpu-memory-utilization 0.85 --default-chat-template-kwargs '{"enable_thinking": false}' >|"$R/vllm_seed$1.log" 2>&1 &
  VS=$!
  wait_up $PORT $VS
}
unserve() { kill $VS 2>/dev/null || true; wait $VS 2>/dev/null || true; VS=""; }
m0() {
  local v=$1 mode=$2 ep=$3 tag=$4 lim=${5:-0}
  local out=$R/mem_${tag}_${v}_${mode}.jsonl
  [ -f $out ] && return 0
  rm -rf $R/store_${tag}_${v}_${mode}
  env HF_HOME=$HFM HF_HUB_OFFLINE=1 FASTEMBED_CACHE_PATH=$HOME/stalestream-data/fastembed_cache MEM0_TELEMETRY=False $HOME/stalestream-data/mem0_venv_$v/bin/python -m stalestream.mem0_run \
    --episodes $ep --mode $mode --version $v --vllm-url http://127.0.0.1:$PORT/v1 --model $MODEL \
    --store $R/store_${tag}_${v}_${mode} --out $out.tmp --footprint $R/footprint_${tag}_${v}_${mode}.jsonl \
    --limit $lim --tag _$tag >|"$R/m0_${tag}_${v}_${mode}.log" 2>&1 || { log "STOP mem0 $tag $v $mode: $(tail -1 $R/m0_${tag}_${v}_${mode}.log | cut -c1-400)"; exit 1; }
  mv $out.tmp $out
  log "mem0 $tag $v $mode: $(tail -1 $R/m0_${tag}_${v}_${mode}.log | cut -c1-400)"
}
case $STAGE in
  gate)
    serve 0
    for x in "1.0.11 matched" "2.2.1 matched" "2.2.1 unbounded"; do set -- $x; m0 $1 $2 $D/val.jsonl gate 20; done
    unserve
    kill $SSPID 2>/dev/null || true
    python verification/mem0_gate.py $R $D/val.jsonl >>$R/progress.log 2>&1 || { log "STOP Mem0 gate failed: $(tail -3 $R/progress.log | tr -d '\n' | cut -c1-600)"; exit 1; }
    log "Mem0 gate PASS: $(tail -1 $R/progress.log | cut -c1-600)"
    ;;
  run)
    for k in 1 2 3; do
      serve $((k - 1))
      for sp in fresh val; do
        EP=$(split_file $sp)
        for x in "1.0.11 matched" "2.2.1 matched" "2.2.1 unbounded"; do set -- $x; m0 $1 $2 $EP ${sp}_k$k; done
      done
      unserve
    done
    for sp in fresh val; do
      EP=$(split_file $sp)
      for k in 1 2 3; do
        mems=(); arms=()
        for f in $R/mem_${sp}_k${k}_*.jsonl; do
          mems+=(--memories $f)
          arms+=($(python -c "import json,sys; print(' '.join(sorted({json.loads(l)['arm'] for l in open(sys.argv[1])})))" $f))
        done
        for m in "qwen Qwen/Qwen3-4B" "phi microsoft/Phi-3.5-mini-instruct"; do
          set -- $m
          step r_${sp}_k${k}_$1 env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL \
            --mquake $MQ --model $2 --arms ${arms[@]} ${mems[@]} --out $R/eval_${sp}_k${k}_$1.jsonl \
            >|"$R/eval_${sp}_k${k}_$1.log" 2>&1
        done
      done
    done
    kill $SSPID 2>/dev/null || true
    grep -i posthog $R/ss.log && { log "STOP: posthog connection seen"; exit 1; }
    log "Mem0 $BACKEND DONE"
    ;;
esac
