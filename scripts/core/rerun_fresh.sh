#!/usr/bin/env bash
source scripts/core/common.sh
R=$S/runs/core/rerun_fresh
mkdir -p "$R"
log_code
need $(split_file fresh) $AL $MQ
for spec in "grpo:$S/runs/core/grpo_lr3e-5_s0/adapter_final" "dpo:$S/runs/core/dpo_lr5e-5_ep3_s0/final" \
            "iterdpo:$S/runs/core/iterdpo_lr5e-5_ep3_b0.1_s0/final"; do
  arm=${spec%%:*} ad=${spec#*:}
  need $ad/adapter_config.json
  step rerun_$arm eval_lora $arm $ad fresh 0
done
log "rerun fresh DONE"
