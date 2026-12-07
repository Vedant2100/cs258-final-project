#!/usr/bin/env bash
source scripts/core/common.sh
R=$S/runs/core/regen_data
G=$S/data/regen
mkdir -p "$R"
log_code "$G"
GEN="--mquake $MQ --date-style mixed --slots 8 12 --conflict-questions --split3 --dates-v3 \
  --exclude-subjects $S/data/factconsolidation_6k_subjects.json --n-train 2000 --n-val 300 --n-test 300"

python -m stalestream.generator $GEN --seed 2029 --out $G/raw_v3 >|"$R/gen_2029.log" 2>&1
python -m stalestream.generator $GEN --seed 2030 --out $G/raw_fresh >|"$R/gen_2030.log" 2>&1
ok=1
same_as_manifest() {
  python -c "import json,sys; from stalestream.data_check import sha256; from pathlib import Path; \
m=json.load(open('DATA_MANIFEST.json'))['files']; sys.exit(0 if m['$2']['sha256']==sha256(Path('$1')) else 1)"
}
for f in train_2s val test value_aliases meta; do
  ext=jsonl; case $f in value_aliases|meta) ext=json ;; esac
  same_as_manifest $G/raw_v3/$f.$ext data/episodes_v3_raw/$f.$ext && log "raw v3 $f: IDENTICAL (sha256 = manifest)" \
    || { log "raw v3 $f: DIFFERS from manifest"; ok=0; }
done
for f in test.jsonl value_aliases.json meta.json; do
  same_as_manifest $G/raw_fresh/$f data/episodes_v3_fresh_raw/$f && log "raw fresh $f: IDENTICAL (sha256 = manifest)" \
    || { log "raw fresh $f: DIFFERS from manifest"; ok=0; }
done
[ $ok = 1 ] || { log "STOP: raw regeneration is not byte-identical"; exit 1; }

para() {
  local extra=""
  [ $1 = B ] && extra="--reverse-batch"
  mkdir -p "$(dirname $3)"
  VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 python -m stalestream.paraphrase --episodes $2 --out $3 \
    --per-line-seed --strict-guard $extra >|"$R/para_$1_$(basename $(dirname $3))_$(basename $3 .jsonl).log" 2>&1
}
for rep in A B C; do
  for f in test val train_2s; do para $rep $G/raw_v3/$f.jsonl $G/para_$rep/v3/$f.jsonl; done
  para $rep $G/raw_fresh/test.jsonl $G/para_$rep/fresh/test.jsonl
  log "paraphrase $rep done"
done

det=1
rep=1
for f in v3/test v3/val v3/train_2s fresh/test; do
  cmp -s $G/para_A/$f.jsonl $G/para_C/$f.jsonl && log "same order $f: A == C" || { log "same order $f: A != C"; rep=0; }
  cmp -s $G/para_A/$f.jsonl $G/para_B/$f.jsonl && log "reversed order $f: A == B" || { log "reversed order $f: A != B"; det=0; }
  python -m stalestream.data_check compare $G/para_A/$f.jsonl $G/para_B/$f.jsonl | tee -a $R/progress.log
  python -m stalestream.data_check validate $G/para_A/$f.jsonl | tee -a $R/progress.log
  raw=$G/raw_${f%%/*}/${f#*/}.jsonl; [ ${f%%/*} = v3 ] || raw=$G/raw_fresh/test.jsonl
  python -m stalestream.data_check guard $raw $G/para_A/$f.jsonl | tee -a $R/progress.log
done
if [ -f $S/data/episodes_v3/test.jsonl ]; then
  for f in test val train_2s; do
    python -m stalestream.data_check compare $G/para_A/v3/$f.jsonl $S/data/episodes_v3/$f.jsonl | tee -a $R/progress.log
  done
  python -m stalestream.data_check compare $G/para_A/fresh/test.jsonl $S/data/episodes_v3_fresh/test.jsonl | tee -a $R/progress.log
else
  log "BCC archive not on the volume: skipping line agreement with the BCC paraphrases"
fi

for f in v3 fresh; do
  CUDA_VISIBLE_DEVICES=0 python -m stalestream.judge --raw $G/raw_$f/test.jsonl --para $G/para_A/$f/test.jsonl \
    --n 400 --out $R/judge_${f}_flagged.jsonl >|"$R/judge_$f.log" 2>&1
  line=$(grep '^{"judged' $R/judge_$f.log) || { log "judge $f: no result line"; exit 1; }
  log "judge $f: $line"
  python -c "import json,sys; r=json.loads(sys.argv[1]); sys.exit(0 if r['judged']>=400 and r['rate']<=0.02 else 1)" "$line" \
    || { log "STOP: judge $f above the 2% unfaithful bar (or fewer than 400 lines judged)"; exit 1; }
done
mkdir -p $S/data/v3r $S/data/v3r_fresh
cp $G/para_A/v3/{train_2s,val,test}.jsonl $G/raw_v3/{value_aliases,meta}.json $S/data/v3r/
cp $G/para_A/fresh/test.jsonl $G/raw_fresh/{value_aliases,meta}.json $S/data/v3r_fresh/
python -m stalestream.data_check manifest $S/data/v3r $S/data/v3r_fresh \
  | python -c "import json,sys; m=json.load(sys.stdin); print(json.dumps({'data/'+k: v for k, v in m.items()}, indent=1))" \
  >| $R/manifest_canonical.json
python -m stalestream.data_check manifest $G/raw_v3 $G/raw_fresh $G/para_A $G/para_B $G/para_C >| $R/manifest_regen.json
log "REPRODUCIBLE_SAME_ORDER=$rep BATCH_INVARIANT=$det  (staged para_A as data/v3r, data/v3r_fresh; commit manifest_canonical.json into DATA_MANIFEST.json)"
log "REGEN DONE"
