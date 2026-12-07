#!/usr/bin/env bash
source scripts/core/common.sh
STAGE=${STAGE:?STAGE=data|write|read}
SEED=${SEED:-2040}
LENS=${LENS:-"8 12 20"}
G=$S/data/long_build
L=$S/data/long
R=$S/runs/ext/long_streams
mkdir -p "$R" "$G" "$L"
log_code
GEN="--v4 --mquake $MQ --date-style mixed --split3 --dates-v3 \
  --exclude-subjects $S/data/factconsolidation_6k_subjects.json --abstain-allow $S/data/abstain_i_allow.json"

slots_for() { case $1 in 8) echo "17 19" ;; 12) echo "27 29" ;; 20) echo "46 48" ;; *) log "no slot range for $1"; exit 1 ;; esac; }

data_stage() {
  need $MQ $S/data/factconsolidation_6k_subjects.json $S/data/abstain_i_allow.json $DF/test.jsonl
  python -m stalestream.generator $GEN --slots 6 7 --seed 2032 --out $G/identity_2032 >|"$R/identity.log" 2>&1
  python - $G/identity_2032/test.jsonl $DF/test.jsonl <<'PYID' | tee -a $R/progress.log \
    || { log "STOP: default-flag generator output does not reproduce the canonical v4 fresh labels"; exit 1; }
import json, sys
a = [json.loads(l) for l in open(sys.argv[1])]
b = [json.loads(l) for l in open(sys.argv[2])]
keys = ("truth", "answers", "asked_slots", "categories", "must_keep")
same = len(a) == len(b) and all(x["episode_id"] == y["episode_id"] and [len(s) for s in x["sessions"]] ==
                                [len(s) for s in y["sessions"]] and all(x["hidden"][k] == y["hidden"][k] for k in keys)
                                for x, y in zip(a, b))
print(json.dumps({"identity_default_flags_vs_v4_fresh": same, "episodes": len(a)}))
sys.exit(0 if same else 1)
PYID
  for n in $LENS; do
    python -m stalestream.generator $GEN --slots $(slots_for $n) --eval-sessions $n $n --seed $SEED \
      --n-train 0 --n-val 0 --n-test 300 --out $G/raw_L$n >|"$R/gen_L$n.log" 2>&1
    python -m stalestream.labels_v4 --mquake $MQ $G/raw_L$n/test.jsonl | tee -a $R/progress.log
    steplog para_L$n "$R/para_L$n.log" env VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 python -m stalestream.paraphrase \
      --episodes $G/raw_L$n/test.jsonl --out $G/para_A_L$n/test.jsonl --per-line-seed --strict-guard --warmup \
      --mquake $MQ
    python -m stalestream.data_check validate $G/para_A_L$n/test.jsonl $MQ | tee -a $R/progress.log \
      || { log "STOP: validator failed at L$n"; exit 1; }
    python -m stalestream.data_check guard $G/raw_L$n/test.jsonl $G/para_A_L$n/test.jsonl $MQ | tee -a $R/progress.log \
      || { log "STOP: strict guard failed at L$n"; exit 1; }
    steplog judge_L$n "$R/judge_L$n.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.judge --raw $G/raw_L$n/test.jsonl \
      --para $G/para_A_L$n/test.jsonl --n 400 --out $R/judge_L${n}_flagged.jsonl
    line=$(grep '^{"judged' $R/judge_L$n.log) || { log "STOP: judge L$n has no result line"; exit 1; }
    log "judge L$n: $line"
    python -c "import json,sys; r=json.loads(sys.argv[1]); sys.exit(0 if r['judged']>=400 and r['rate']<=0.02 else 1)" "$line" \
      || { log "STOP: judge L$n above the 2% unfaithful bar (or fewer than 400 lines judged)"; exit 1; }
    mkdir -p $L/L$n
    cp $G/para_A_L$n/test.jsonl $G/raw_L$n/value_aliases.json $G/raw_L$n/meta.json $L/L$n/
  done
  python - $S/data/v4 $S/data/v4_fresh $L $LENS <<'EOF' | tee -a $R/progress.log
import json, sys
from pathlib import Path
v4, fresh, long_dir, lens = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
def eps(p):
    return [json.loads(l) for l in open(p)]
def subjects(es):
    return {t["subject"] for e in es for t in e["hidden"]["truth"].values()
            if t["kind"] in ("conflict", "stable", "hop1", "abstain_ii")}
def asked(es):
    return {(t["subject"], t["relation"]) for e in es for sid in e["hidden"]["asked_slots"]
            for t in [e["hidden"]["truth"][sid]]}
def texts(es):
    return {json.dumps(e["sessions"]) for e in es}
ref = {"train": eps(v4 / "train_2s.jsonl"), "val": eps(v4 / "val.jsonl"), "test": eps(v4 / "test.jsonl"),
       "fresh": eps(fresh / "test.jsonl")}
out = {}
for n in lens:
    es = eps(long_dir / f"L{n}" / "test.jsonl")
    out[f"L{n}"] = {k: {"subject_overlap": len(subjects(es) & subjects(v)), "asked_slot_overlap": len(asked(es) & asked(v)),
                        "identical_episodes": len(texts(es) & texts(v))} for k, v in ref.items()}
print(json.dumps({"disjointness": out}))
bad = [(n, k) for n, d in out.items() for k in ("train", "val") if d[k]["subject_overlap"]]
bad += [(n, k) for n, d in out.items() for k in d if d[k]["identical_episodes"]]
sys.exit(1 if bad else 0)
EOF
  log "LONG DATA DONE"
}

writer_args() {
  case $1 in
    untrained) echo "--arm prompted_1.7b" ;;
    fit_terse) echo "--arm prompted_1.7b_fit --prompt-variant fit_terse" ;;
    grpo_s*) echo "--arm $1 --lora $S/runs/core/grpo_lr3e-5_${1#grpo_}/adapter_final" ;;
    dpo_s*) echo "--arm $1 --lora $S/runs/core/dpo_lr5e-5_ep3_${1#dpo_}/final" ;;
    iterdpo_s*) echo "--arm $1 --lora $S/runs/core/iterdpo_lr5e-5_ep3_b0.1_${1#iterdpo_}/final" ;;
    rft_s*) echo "--arm $1 --lora $S/runs/core/rft_lr1e-4_ep2_${1#rft_}/final" ;;
    *) log "unknown arm $1"; exit 1 ;;
  esac
}
ALL_ARMS="untrained fit_terse grpo_s0 grpo_s1 grpo_s2 dpo_s0 dpo_s1 dpo_s2 iterdpo_s0 iterdpo_s1 iterdpo_s2 rft_s0 rft_s1 rft_s2"

write_stage() {
  local n a
  for n in $LENS; do
    need $L/L$n/test.jsonl
    for a in ${ARMS:-$ALL_ARMS}; do
      steplog w_L${n}_$a "$R/mem_L${n}_$a.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $L/L$n/test.jsonl \
        $(writer_args $a) --out $R/mem_L${n}_$a.jsonl
    done
    log "writers L$n done: ${ARMS:-$ALL_ARMS}"
  done
}

read_stage() {
  local n a rd model mems names
  for n in $LENS; do
    mems=(); names=(oracle no_memory)
    for a in $ALL_ARMS; do need $R/mem_L${n}_$a.jsonl; mems+=(--memories $R/mem_L${n}_$a.jsonl); names+=($(writer_args $a | awk '{print $2}')); done
    for rd in qwen phi; do
      model=Qwen/Qwen3-4B; [ $rd = phi ] && model=microsoft/Phi-3.5-mini-instruct
      steplog r_L${n}_$rd "$R/eval_L${n}_$rd.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $L/L$n/test.jsonl \
        --aliases $L/L$n/value_aliases.json --mquake $MQ --model $model --arms ${names[@]} ${mems[@]} \
        --out $R/eval_L${n}_$rd.jsonl
      log "eval L$n $rd: $(tail -3 $R/eval_L${n}_$rd.log | tr -d '\n ' | cut -c1-400)"
    done
  done
}

case $STAGE in
  data) data_stage ;;
  write) write_stage ;;
  read) read_stage ;;
  *) log "unknown STAGE $STAGE"; exit 1 ;;
esac
log "long_streams $STAGE DONE"
