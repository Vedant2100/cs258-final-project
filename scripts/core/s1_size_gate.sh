#!/usr/bin/env bash
: <<'DOC'
S1 writer-size competence gate (STATUS 2026-12-01 preregistration, 2026-12-02 S1 amendment, 2026-12-03 audit 2;
eval only, 1 GPU). Every arm runs 3 times (writer and reader); the runs are pseudo-seeds in s1_report.py.

Order: (1) parity: prompted_4b on fresh, runs k1-k3, read by Qwen3-4B; pass if the 3-run range of EM includes
0.3533 or the 3-run mean is within 0.015 of it, else stop before any other number; (2) per size (0.6B, 4B, 8B):
untrained and the three length variants on val, run k1, read by Qwen3-4B; the fit choice is written to
fit_choice_{size}.json from run k1 (fit_baseline.sh rule: highest val EM, ties to the alphabetically first),
before any fresh fit run; (3) val runs k2, k3 of untrained and the chosen fit; fresh runs k1-k3 of untrained (4B:
the parity runs) and the chosen fit; (4) 1.7B references: val runs k2, k3 of prompted_1.7b and prompted_1.7b_fit
(fit_terse; k1 is the core file); on fresh the V12 runs (core file + runs/ext/v12_reruns/r1, r2) are used; (5)
Qwen3-4B and Phi-3.5 reads of every run, one reader call per run and split. Before anything, the 0.6B / 1.7B / 4B / 8B
snapshots and refs/main must equal the setup_node.sh pinned shas.

  bash scripts/core/s1_size_gate.sh
DOC
source scripts/core/common.sh
R=$S/runs/ext/s1_size_gate_3run
mkdir -p "$R"
log_code
EV=$(split_file val) EF=$(split_file fresh)
need $EV $EF $AL $MQ
for pin in Qwen3-0.6B:c1899de289a04d12100db370d81485cdf75e47ca Qwen3-8B:b968826d9c46dd6066d109eabc6255188de91218 \
    Qwen3-4B:1cfa9a7208912126459214e8b04321603b3df60c Qwen3-1.7B:70d244cc86ccca08cf5af4e1e306ecf908b1ad5e; do
  m=$HF_HOME/hub/models--Qwen--${pin%%:*}
  [ -d $m/snapshots/${pin#*:} ] && [ "$(cat $m/refs/main)" = ${pin#*:} ] \
    || { log "STOP: ${pin%%:*} snapshot or refs/main is not the pinned ${pin#*:}"; exit 1; }
done
log "S1 model pins OK: snapshots and refs/main equal the setup_node.sh shas"

w() {
  local tag=$1 ep=$2 m=$3 arm=$4; shift 4
  step w_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.writer --episodes $ep --model Qwen/Qwen3-$m \
    --arm $arm --out $R/$tag.jsonl "$@" >|"$R/$tag.log" 2>&1
}
rd() {
  local tag=$1 ep=$2 model=$3; shift 3
  local arms=() mems=() f
  for f in "$@"; do arms+=($(head -1 $R/$f.jsonl | python -c "import json,sys; print(json.load(sys.stdin)['arm'])")); mems+=(--memories $R/$f.jsonl); done
  step r_$tag env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $ep --aliases $AL --mquake $MQ \
    --model $model --arms ${arms[@]} ${mems[@]} --out $R/eval_$tag.jsonl >|"$R/eval_$tag.log" 2>&1
}
both() {
  local tag=$1 ep=$2; shift 2
  rd $tag $ep Qwen/Qwen3-4B "$@"
  rd ${tag}_phi $ep microsoft/Phi-3.5-mini-instruct "$@"
}

for k in 1 2 3; do
  w fresh_4b_k$k $EF 4B prompted_4b
  rd fresh_4b_parity_k$k $EF Qwen/Qwen3-4B fresh_4b_k$k
done
if ! python - $R/eval_fresh_4b_parity_k1.jsonl $R/eval_fresh_4b_parity_k2.jsonl $R/eval_fresh_4b_parity_k3.jsonl \
    >>$R/progress.log <<'PY'
import json, statistics, sys
em = [round(statistics.mean(json.loads(l)["qa_exact_match"] for l in open(p)), 4) for p in sys.argv[1:]]
ref = 0.3533
ok = min(em) <= ref <= max(em) or abs(statistics.mean(em) - ref) <= 0.015
print(json.dumps({"parity_prompted_4b_fresh_em_runs": em, "mean": round(statistics.mean(em), 4), "reference": ref,
                  "rule": "range includes ref or |mean - ref| <= 0.015", "pass": ok}))
sys.exit(0 if ok else 3)
PY
then
  log "S1 PARITY FAILED, stopping before any other number: $(tail -1 $R/progress.log)"
  exit 1
fi
log "S1 parity: $(tail -1 $R/progress.log)"

for m in 0.6B 4B 8B; do
  s=${m,,}
  w val_${s}_k1 $EV $m prompted_$s
  for v in fit_lines fit_tokens fit_terse; do w val_${s}_${v}_k1 $EV $m prompted_${s}_$v --prompt-variant $v; done
  rd val_${s}_k1 $EV Qwen/Qwen3-4B val_${s}_k1 val_${s}_fit_lines_k1 val_${s}_fit_tokens_k1 val_${s}_fit_terse_k1
  python - $R/eval_val_${s}_k1.jsonl $R/fit_choice_$s.json $s <<'PY' | tee -a $R/progress.log
import json, statistics, sys
em = {}
for r in map(json.loads, open(sys.argv[1])):
    em.setdefault(r["arm"], []).append(r["qa_exact_match"])
em = {a: round(statistics.mean(v), 4) for a, v in em.items()}
pre = f"prompted_{sys.argv[3]}_"
var = {a.removeprefix(pre): e for a, e in em.items() if a.startswith(pre)}
best = max(sorted(var), key=lambda k: var[k])
json.dump({"size": sys.argv[3], "variant": best, "val_em": var, "untrained_val_em": em.get(pre[:-1]), "run": "k1"},
          open(sys.argv[2], "w"))
print(json.dumps({"fit_choice": sys.argv[3], "variant": best, "val_em": var}))
PY
  need $R/fit_choice_$s.json
  V=$(python -c "import json; print(json.load(open('$R/fit_choice_$s.json'))['variant'])")
  rd val_${s}_k1_phi $EV microsoft/Phi-3.5-mini-instruct val_${s}_k1 val_${s}_fit_lines_k1 val_${s}_fit_tokens_k1 \
    val_${s}_fit_terse_k1
  for k in 2 3; do
    w val_${s}_k$k $EV $m prompted_$s
    w val_${s}_fit_k$k $EV $m prompted_${s}_fit --prompt-variant $V
    both val_${s}_k$k $EV val_${s}_k$k val_${s}_fit_k$k
  done
  for k in 1 2 3; do
    [ $s = 4b ] || w fresh_${s}_k$k $EF $m prompted_$s
    w fresh_${s}_fit_k$k $EF $m prompted_${s}_fit --prompt-variant $V
  done
done
for k in 2 3; do
  w val_1.7b_k$k $EV 1.7B prompted_1.7b
  w val_1.7b_fit_k$k $EV 1.7B prompted_1.7b_fit --prompt-variant fit_terse
  both val_1.7b_k$k $EV val_1.7b_k$k val_1.7b_fit_k$k
done
for k in 1 2 3; do
  both fresh_k$k $EF fresh_0.6b_k$k fresh_0.6b_fit_k$k fresh_4b_k$k fresh_4b_fit_k$k fresh_8b_k$k fresh_8b_fit_k$k
done
log "S1 fresh k1: $(tail -3 $R/eval_fresh_k1.log | tr -d '\n ' | cut -c1-600)"
log "S1 DONE"
