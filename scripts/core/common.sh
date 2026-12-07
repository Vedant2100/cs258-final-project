set -euo pipefail
if [ -z "${STALESTREAM_ON_MODAL:-}" ]; then
  : "${S:?set S to the work directory (data, models, runs)}"
  [ -f "$S/env.sh" ] && source "$S/env.sh"
fi
export S HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=${DATA_MAIN:-$S/data/v4}
DF=${DATA_FRESH:-$S/data/v4_fresh}
DV3F=$S/data/v3r_fresh
MQ=$S/data/MQuAKE-CF-3k-v2.json
AL=$D/value_aliases.json
READER_PORT=8401
NGPU=${NGPU:-$( (nvidia-smi -L 2>/dev/null || true) | wc -l)}
if [ "${NGPU:-0}" -ge 2 ]; then
  LAYOUT=2gpu READER_GPU=${READER_GPU:-1} READER_MEM=${READER_MEM:-0.50} SAMPLER_MEM=${SAMPLER_MEM:-0.35} LANE1_GPU=1
else
  LAYOUT=1gpu READER_GPU=${READER_GPU:-0} READER_MEM=${READER_MEM:-0.25} SAMPLER_MEM=${SAMPLER_MEM:-0.20} LANE1_GPU=0
fi

log() { echo "[$(date +%F' '%T)] $*" | tee -a "$R/progress.log"; }

log_code() { log "code ${STALESTREAM_CODE:-unknown} host $(hostname) layout $LAYOUT reader_mem $READER_MEM sampler_mem $SAMPLER_MEM gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort | uniq -c | tr -s ' ' | tr '\n' ' ')"; }

wait_up() {
  local deadline=$(( $(date +%s) + ${SERVER_START_TIMEOUT:-900} ))
  until curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null; do
    kill -0 "$2" 2>/dev/null || { log "server on $1 died"; exit 1; }
    [ $(date +%s) -lt $deadline ] || { log "server on $1 not up after ${SERVER_START_TIMEOUT:-900} s"; kill "$2" 2>/dev/null; exit 1; }
    sleep 3
  done
}

step() {
  local mark=$R/.done_$1
  shift
  if [ -f "$mark" ]; then log "skip (done): ${mark##*/.done_}"; return 0; fi
  "$@"
  touch "$mark"
}

steplog() {
  local name=$1 lf=$2 mark=$R/.done_$1
  shift 2
  if [ -f "$mark" ]; then log "skip (done): $name"; return 0; fi
  "$@" >|"$lf" 2>&1
  touch "$mark"
}

need() {
  local f
  for f in "$@"; do [ -s "$f" ] || { log "missing input: $f"; exit 1; }; done
}

start_reader() {
  CUDA_VISIBLE_DEVICES=$READER_GPU vllm serve ${REWARD_READER:-Qwen/Qwen3-4B} --port $READER_PORT --gpu-memory-utilization $READER_MEM \
    --max-model-len ${READER_MAX_LEN:-2048} >|"$R/reader_server.log" 2>&1 &
  RS=$!
  trap 'kill ${RS:-} 2>/dev/null || true' EXIT
  wait_up $READER_PORT $RS
}

stop_reader() { kill ${RS:-} 2>/dev/null || true; wait ${RS:-} 2>/dev/null || true; trap - EXIT; sleep 5; }

split_file() {
  case $1 in fresh) echo $DF/test.jsonl ;; v3r_fresh) echo $DV3F/test.jsonl ;; *) echo $D/$1.jsonl ;; esac
}

eval_lora() {
  local arm=$1 ad=$2 sp=$3 g=$4 ep
  ep=$(split_file $sp)
  CUDA_VISIBLE_DEVICES=$g python -m stalestream.writer --episodes $ep --model Qwen/Qwen3-1.7B --lora $ad \
    --lora-r ${LORA_R:-16} --arm $arm --writer-mode ${WRITER_MODE:-free} ${EVAL_WRITER_ARGS:-} --out $R/mem_${arm}_$sp.jsonl >|"$R/mem_${arm}_$sp.log" 2>&1
  CUDA_VISIBLE_DEVICES=$g python -m stalestream.reader --episodes $ep --aliases $AL --mquake $MQ \
    --arms $arm --memories $R/mem_${arm}_$sp.jsonl ${EVAL_READER_ARGS:-} --out $R/eval_${arm}_$sp.jsonl >|"$R/eval_${arm}_$sp.log" 2>&1
  CUDA_VISIBLE_DEVICES=$g python -m stalestream.reader --episodes $ep --aliases $AL --mquake $MQ \
    --model microsoft/Phi-3.5-mini-instruct --arms $arm --memories $R/mem_${arm}_$sp.jsonl ${EVAL_READER_ARGS:-} \
    --out $R/eval_${arm}_${sp}_phi.jsonl >|"$R/eval_${arm}_${sp}_phi.log" 2>&1
  log "eval $arm $sp: $(tail -3 $R/eval_${arm}_$sp.log | tr -d '\n ') phi: $(tail -3 $R/eval_${arm}_${sp}_phi.log | tr -d '\n ')"
}

run_evals() {
  local arm=$1 ad=$2 g=0 pids=() p sp
  for sp in $3; do
    if [ "$LAYOUT" = 1gpu ]; then
      eval_lora $arm $ad $sp 0
      continue
    fi
    eval_lora $arm $ad $sp $g &
    pids+=($!)
    g=$((1 - g))
    if [ ${#pids[@]} -eq 2 ]; then for p in "${pids[@]}"; do wait $p; done; pids=(); fi
  done
  for p in "${pids[@]+"${pids[@]}"}"; do wait $p; done
}
