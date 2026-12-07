#!/usr/bin/env bash
: <<'DOC'
State-matched pipelines (STATUS 2026-12-01 preregistration). Extraction commands are those of baselines.sh with
--dump added (32B with tp 2 on 2 GPUs as the originals; the others on 1 GPU). Each dump is resolved on CPU by
stalestream.matched_pipeline into unbounded (parity), matched (full-record state, primary) and matched_plain
memories, then every memory file is read by Qwen3-4B and Phi-3.5. The read stage exits 1 unless every unbounded arm
with a reference reproduces its original EM (Qwen3-4B) within 0.01 (fresh §2.2, val baselines_val, test baselines_test).

  STAGE=extract32 bash scripts/core/matched_pipelines.sh fresh|val|test      (2 GPUs)
  STAGE=small bash scripts/core/matched_pipelines.sh fresh|val               (1 GPU: 4B/1.7B extraction)
  STAGE=read bash scripts/core/matched_pipelines.sh fresh|val|test           (1 GPU: CPU resolution, then reads)
DOC
source scripts/core/common.sh
SP=$1
STAGE=${STAGE:?STAGE=extract32|small|read}
EP=$(split_file $SP)
R=$S/runs/ext/matched_pipelines/$SP
mkdir -p "$R"
log_code
need $EP $AL $MQ

ex() {
  local arm=$1 gpus=$2; shift 2
  step x_$arm env CUDA_VISIBLE_DEVICES=$gpus python -m stalestream.extract "$@" --episodes $EP --mquake $MQ --arm $arm \
    --out $R/$arm.jsonl --dump $R/dump_$arm.jsonl >|"$R/$arm.log" 2>&1
}

case $STAGE in
  extract32)
    step x_extract_rules_32b_ctx env CUDA_VISIBLE_DEVICES=0,1 python -m stalestream.extract --episodes $EP --mquake $MQ \
      --model Qwen/Qwen3-32B-AWQ --gpu-mem 0.93 --tp 2 --context session --arm extract_rules_32b_ctx \
      --out $R/extract_rules_32b_ctx.jsonl --newest-out $R/newest_wins_32b_ctx.jsonl --dump $R/dump_extract_rules_32b_ctx.jsonl \
      >|"$R/extract_rules_32b_ctx.log" 2>&1
    if [ "$SP" != test ]; then
      ex extract_rules_32b 0,1 --model Qwen/Qwen3-32B-AWQ --gpu-mem 0.93 --tp 2
    fi
    ;;
  small)
    ex extract_rules_1.7b 0 --model Qwen/Qwen3-1.7B
    ex extract_rules_1.7b_ctx 0 --model Qwen/Qwen3-1.7B --context session
    ex extract_rules 0 --model Qwen/Qwen3-4B
    ex extract_rules_4b_ctx 0 --model Qwen/Qwen3-4B --context session
    ;;
  read)
    M=$R/matched
    ARMS=(extract_rules_32b_ctx); [ "$SP" = test ] || ARMS+=(extract_rules_32b extract_rules_1.7b extract_rules_1.7b_ctx extract_rules extract_rules_4b_ctx)
    for a in "${ARMS[@]}"; do
      need $R/dump_$a.jsonl
      step r_$a python -m stalestream.matched_pipeline --episodes $EP --mquake $MQ --dump $R/dump_$a.jsonl --rules full \
        --arm $a --out-dir $M >|"$M.$a.log" 2>&1
    done
    step r_newest_wins_32b_ctx python -m stalestream.matched_pipeline --episodes $EP --mquake $MQ \
      --dump $R/dump_extract_rules_32b_ctx.jsonl --rules newest --arm newest_wins_32b_ctx --out-dir $M >|"$M.newest_wins_32b_ctx.log" 2>&1
    if [ "$SP" != test ]; then
      for x in newest_wins symbolic; do
        step r_$x python -m stalestream.matched_pipeline --episodes $EP --mquake $MQ --regex $x --out-dir $M >|"$M.$x.log" 2>&1
      done
    fi
    for a in "${ARMS[@]}" newest_wins_32b_ctx; do
      python - $R/$a.jsonl $M/${a}_unbounded.jsonl <<'PY' | tee -a $R/progress.log
import json, sys
a = {r["episode_id"]: r["memory"] for r in map(json.loads, open(sys.argv[1]))}
b = {r["episode_id"]: r["memory"] for r in map(json.loads, open(sys.argv[2]))}
print(json.dumps({"parity_file": sys.argv[1].split("/")[-1], "episodes": len(a), "same_ids": sorted(a) == sorted(b),
                  "memory_identical": sum(a[i] == b.get(i) for i in a)}))
PY
    done
    MEMS=(); NAMES=()
    for f in $M/*_unbounded.jsonl $M/*_matched.jsonl $M/*_matched_plain.jsonl; do
      MEMS+=(--memories $f); NAMES+=($(basename $f .jsonl))
    done
    step read_qwen env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
      --arms ${NAMES[@]} ${MEMS[@]} --out $R/eval_$SP.jsonl >|"$R/eval_$SP.log" 2>&1
    step read_phi env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $EP --aliases $AL --mquake $MQ \
      --model microsoft/Phi-3.5-mini-instruct --arms ${NAMES[@]} ${MEMS[@]} --out $R/eval_${SP}_phi.jsonl \
      >|"$R/eval_${SP}_phi.log" 2>&1
    log "read $SP: $(tail -3 $R/eval_$SP.log | tr -d '\n ' | cut -c1-1500)"
    case $SP in fresh) REF=baselines_fresh/eval_fresh.jsonl ;; val) REF=baselines_val/eval_val.jsonl ;; test) REF=baselines_test/eval_early_test.jsonl ;; esac
    if ! python - $R/eval_$SP.jsonl $HOME/stalestream-data/node/runs/core/$REF >>$R/progress.log <<'PY'
import json, statistics, sys
def em(path):
    d = {}
    for r in map(json.loads, open(path)):
        d.setdefault(r["arm"], []).append(r["qa_exact_match"])
    return {a: statistics.mean(v) for a, v in d.items()}
new, ref = em(sys.argv[1]), em(sys.argv[2])
rows = {}
for arm, e in new.items():
    if arm.endswith("_unbounded") and arm.removesuffix("_unbounded") in ref:
        r = ref[arm.removesuffix("_unbounded")]
        rows[arm] = {"em": round(e, 4), "ref": round(r, 4), "pass": abs(e - r) <= 0.01}
ok = bool(rows) and all(v["pass"] for v in rows.values())
print(json.dumps({"gate": "matched_unbounded_parity", "split": sys.argv[1].split("/")[-1], "arms": rows, "pass": ok}))
sys.exit(0 if ok else 1)
PY
    then
      log "MATCHED PARITY FAILED $SP: $(tail -1 $R/progress.log)"
      exit 1
    fi
    log "matched parity PASS $SP: $(tail -1 $R/progress.log)"
    ;;
esac
log "matched pipelines $SP $STAGE DONE"
