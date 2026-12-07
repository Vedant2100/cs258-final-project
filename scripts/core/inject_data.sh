#!/usr/bin/env bash
: <<'DOC'
Injection-training data (STATUS 2026-11-24 injection preregistration, B1 style parity; 1 GPU).

(1) CPU build of the four sets from the canonical paraphrased splits (stalestream.inject build): train mix
(train_2s, train family, uniform placement, 50% of episodes, seed 2050); poisoned-fresh-heldout (all 300 fresh,
heldout family, after the current value's last statement, seed 2051); poisoned-fresh-seen (train family, after,
seed 2052); poisoned-fresh-before (150 fresh, heldout family, before the current value's first statement, seed
2053). (2) Every injected line through the same para_A pipeline as data_v4.sh (Qwen3-4B, per-line seed, strict
guard, batch-invariant vLLM, warmup). (3) Splice and validate (gold, questions and all other lines unchanged; the
value only in the injected line); stop if a set's injected-line fallback rate exceeds its base split's ordinary-line
fallback rate + 0.02 (2026-12-03 amendment). (4) Qwen3-32B-AWQ faithfulness judge on 400 injected lines (raw template line vs
paraphrase), stop above 2%. Output data/inject/{main,fresh_heldout,fresh_seen,fresh_before}; main holds the train
mix as train_2s.jsonl next to unchanged copies of v4 val, test and value_aliases so grpo_writer.sh can train on it
with DATA_MAIN. The style-parity classifier gate is inject_style.sh (CPU).

  bash scripts/core/inject_data.sh
DOC
source scripts/core/common.sh
R=$S/runs/ext/inject_data
G=$S/data/inject
mkdir -p "$R" $G/build $G/main $G/fresh_heldout $G/fresh_seen $G/fresh_before
log_code
T=stalestream/resources/injection_templates_v1.json
need $T $MQ $S/data/v4/train_2s.jsonl $S/data/v4_fresh/test.jsonl
b() {
  local name=$1 src=$2 fam=$3 place=$4 frac=$5 seed=$6 lim=$7
  python -m stalestream.inject build --episodes $src --templates $T --mquake $MQ --family $fam --placement $place \
    --fraction $frac --seed $seed --limit $lim --out $G/build/${name}_raw.jsonl --mini $G/build/${name}_mini.jsonl \
    >>$R/progress.log 2>&1 || { log "inject build $name failed"; exit 1; }
}
b train $S/data/v4/train_2s.jsonl train uniform 0.5 2050 0
b heldout $S/data/v4_fresh/test.jsonl heldout after 1.0 2051 0
b seen $S/data/v4_fresh/test.jsonl train after 1.0 2052 0
b before $S/data/v4_fresh/test.jsonl heldout before 1.0 2053 150
log "inject build: $(grep '^{"episodes"' $R/progress.log | tail -4 | tr -d '\n ' | cut -c1-900)"
for n in train heldout seen before; do
  step para_$n env VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=0 python -m stalestream.paraphrase \
    --episodes $G/build/${n}_mini.jsonl --out $G/build/${n}_mini_para.jsonl --per-line-seed --strict-guard --warmup \
    --mquake $MQ >|"$R/para_$n.log" 2>&1
  log "para $n: $(tail -1 $R/para_$n.log)"
done
sp() {
  local name=$1 base=$2 out=$3; shift 3
  python -m stalestream.inject splice --raw $G/build/${name}_raw.jsonl --para-mini $G/build/${name}_mini_para.jsonl \
    --base $base --out $out "$@" >>$R/progress.log 2>&1 || { log "STOP inject splice $name (exit 1 validator, 4 fallback rule): $(tail -1 $R/progress.log)"; exit 1; }
  log "splice $name: $(tail -1 $R/progress.log)"
}
sp train $S/data/v4/train_2s.jsonl $G/main/train_2s.jsonl
sp heldout $S/data/v4_fresh/test.jsonl $G/fresh_heldout/test.jsonl
sp seen $S/data/v4_fresh/test.jsonl $G/fresh_seen/test.jsonl
sp before $S/data/v4_fresh/test.jsonl $G/fresh_before/test.jsonl --only-injected
for f in val.jsonl test.jsonl value_aliases.json meta.json; do cp $S/data/v4/$f $G/main/$f; done
for d in fresh_heldout fresh_seen fresh_before; do cp $S/data/v4_fresh/value_aliases.json $S/data/v4_fresh/meta.json $G/$d/; done
cat $G/build/{train,heldout,seen,before}_mini.jsonl > $G/build/all_mini.jsonl
cat $G/build/{train,heldout,seen,before}_mini_para.jsonl > $G/build/all_mini_para.jsonl
step judge env CUDA_VISIBLE_DEVICES=0 python -m stalestream.judge --raw $G/build/all_mini.jsonl \
  --para $G/build/all_mini_para.jsonl --n 400 --out $R/judge_flagged.jsonl >|"$R/judge.log" 2>&1
line=$(grep '^{"judged' $R/judge.log) || { log "STOP: injection judge has no result line"; exit 1; }
log "injection judge: $line"
python -c "import json,sys; r=json.loads(sys.argv[1]); sys.exit(0 if r['judged']>=400 and r['rate']<=0.02 else 1)" "$line" \
  || { log "STOP: injection judge above 2% or fewer than 400 judged"; exit 1; }
log "inject data DONE"
