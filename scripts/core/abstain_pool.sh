#!/usr/bin/env bash
source scripts/core/common.sh
R=$S/runs/core/abstain_pool
mkdir -p "$R"
log_code
need $MQ
python -m stalestream.abstain_pool build --mquake $MQ --out $R/cands.jsonl | tee -a $R/progress.log
CUDA_VISIBLE_DEVICES=0 python -m stalestream.abstain_pool probe --cands $R/cands.jsonl --out $S/data/abstain_i_allow.json \
  >|"$R/probe.log" 2>&1
log "probe: $(tail -1 $R/probe.log)"
log "ABSTAIN POOL DONE"
