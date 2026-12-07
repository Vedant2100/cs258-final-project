#!/usr/bin/env bash
: <<'DOC'
Injection style-parity gate (STATUS 2026-11-24 injection preregistration, B1; 0-GPU job). Regenerates the raw v4
train_2s generator output (seed 2031, the data_v4.sh flags; CPU, deterministic) and runs stalestream/inject_style.py
in the CPU-only venv of infra/requirements-cpu-style.txt ($HOME/stalestream-data/cpu_venv_style). Exit 3 if the
raw-style AUC of injected against ordinary lines is above 0.60 pooled or on poisoned-fresh-heldout alone.

  bash scripts/core/inject_style.sh
DOC
source scripts/core/common.sh
R=$S/runs/ext/inject_data
G=$S/data/inject
mkdir -p "$R" $G/raw_v4
log_code
PY=$HOME/stalestream-data/cpu_venv_style/bin/python
need $PY $G/main/train_2s.jsonl $G/fresh_heldout/test.jsonl $G/fresh_seen/test.jsonl $G/fresh_before/test.jsonl
python -m stalestream.generator --v4 --mquake $MQ --date-style mixed --slots 6 7 --split3 --dates-v3 \
  --exclude-subjects $S/data/factconsolidation_6k_subjects.json --abstain-allow $S/data/abstain_i_allow.json \
  --n-train 2000 --n-val 300 --n-test 300 --seed 2031 --out $G/raw_v4 >|"$R/gen_raw_v4.log" 2>&1
rc=0
$PY -m stalestream.inject_style --raw $G/raw_v4/train_2s.jsonl --canon $S/data/v4/train_2s.jsonl --inject $G \
  --out $R/style.json >|"$R/style.log" 2>&1 || rc=$?
log "injection style gate (rc $rc): $(tail -1 $R/style.log | cut -c1-900)"
exit $rc
