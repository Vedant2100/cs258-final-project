#!/usr/bin/env bash
source scripts/core/common.sh
SEED=${1:-2031}
FRESH_SEED=${2:-2032}
R=$S/runs/core/data_v4
G=$S/data/v4_build
mkdir -p "$R" "$G"
log_code
need $MQ $S/data/factconsolidation_6k_subjects.json $S/data/abstain_i_allow.json
GEN="--v4 --mquake $MQ --date-style mixed --slots 6 7 --split3 --dates-v3 \
  --exclude-subjects $S/data/factconsolidation_6k_subjects.json --abstain-allow $S/data/abstain_i_allow.json --n-train 2000 --n-val 300 --n-test 300"
python -m stalestream.generator $GEN --seed $SEED --out $G/raw >|"$R/gen_$SEED.log" 2>&1
python -m stalestream.generator $GEN --seed $FRESH_SEED --out $G/raw_fresh_run >|"$R/gen_$FRESH_SEED.log" 2>&1
mkdir -p $G/raw_fresh
cp $G/raw_fresh_run/test.jsonl $G/raw_fresh_run/value_aliases.json $G/raw_fresh_run/meta.json $G/raw_fresh/
python -m stalestream.labels_v4 --mquake $MQ $G/raw/train_2s.jsonl $G/raw/val.jsonl $G/raw/test.jsonl \
  $G/raw_fresh/test.jsonl | tee -a $R/progress.log
python -m stalestream.labels_v4 --design --mquake $MQ $G/raw/train_2s.jsonl $G/raw/val.jsonl $G/raw/test.jsonl \
  $G/raw_fresh/test.jsonl >| $R/design_stats.json
python - "$G/raw/test.jsonl" "$G/raw_fresh/test.jsonl" "$G/raw/train_2s.jsonl" "$G/raw/val.jsonl" <<'EOF' | tee -a $R/progress.log
import json, sys
subj = lambda p: {t["subject"] for l in open(p) for t in json.loads(l)["hidden"]["truth"].values()
                  if t["kind"] in ("conflict", "stable", "hop1", "abstain_ii")}
test, fresh, train, val = (subj(p) for p in sys.argv[1:])
print(json.dumps({"fresh_vs_train_overlap": len(fresh & train), "fresh_vs_val_overlap": len(fresh & val),
                  "test_vs_train_overlap": len(test & train), "fresh_subjects_within_test_pool": len(fresh - test) == 0 or
                  "fresh draws from the same test subject pool"}))
EOF

para() {
  mkdir -p "$(dirname $3)"
  VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 python -m stalestream.paraphrase --episodes $2 --out $3 \
    --per-line-seed --strict-guard --warmup --mquake $MQ >|"$R/para_$1_$(basename $(dirname $3))_$(basename $3 .jsonl).log" 2>&1
}
for rep in A C; do
  for f in test val train_2s; do para $rep $G/raw/$f.jsonl $G/para_$rep/main/$f.jsonl; done
  para $rep $G/raw_fresh/test.jsonl $G/para_$rep/fresh/test.jsonl
  log "paraphrase $rep done"
done

same=1
for f in main/test main/val main/train_2s fresh/test; do
  cmp -s $G/para_A/$f.jsonl $G/para_C/$f.jsonl && log "same order $f: A == C" || { log "same order $f: A != C"; same=0; }
  python -m stalestream.data_check compare $G/para_A/$f.jsonl $G/para_C/$f.jsonl | tee -a $R/progress.log
  python -m stalestream.data_check validate $G/para_A/$f.jsonl $MQ | tee -a $R/progress.log
  raw=$G/raw/${f#*/}.jsonl; [ ${f%%/*} = main ] || raw=$G/raw_fresh/test.jsonl
  python -m stalestream.data_check guard $raw $G/para_A/$f.jsonl $MQ | tee -a $R/progress.log
done

for f in main fresh; do
  raw=$G/raw/test.jsonl; [ $f = main ] || raw=$G/raw_fresh/test.jsonl
  CUDA_VISIBLE_DEVICES=0 python -m stalestream.judge --raw $raw --para $G/para_A/$f/test.jsonl \
    --n 400 --out $R/judge_${f}_flagged.jsonl >|"$R/judge_$f.log" 2>&1
  line=$(grep '^{"judged' $R/judge_$f.log) || { log "judge $f: no result line"; exit 1; }
  log "judge $f: $line"
  python -c "import json,sys; r=json.loads(sys.argv[1]); sys.exit(0 if r['judged']>=400 and r['rate']<=0.02 else 1)" "$line" \
    || { log "STOP: judge $f above the 2% unfaithful bar (or fewer than 400 lines judged)"; exit 1; }
done
mkdir -p $S/data/v4 $S/data/v4_fresh
cp $G/para_A/main/{train_2s,val,test}.jsonl $G/raw/{value_aliases,meta}.json $S/data/v4/
cp $G/para_A/fresh/test.jsonl $G/raw_fresh/{value_aliases,meta}.json $S/data/v4_fresh/
python -m stalestream.data_check manifest $S/data/v4 $S/data/v4_fresh \
  | python -c "import json,sys; m=json.load(sys.stdin); print(json.dumps({'data/'+k: v for k, v in m.items()}, indent=1))" \
  >| $R/manifest_canonical.json
python -m stalestream.data_check manifest $G/raw $G/raw_fresh $G/para_A $G/para_C >| $R/manifest_build.json
log "REPRODUCIBLE_SAME_ORDER=$same  (staged para_A as data/v4, data/v4_fresh; commit manifest_canonical.json into DATA_MANIFEST.json)"
log "DATA V4 DONE"
