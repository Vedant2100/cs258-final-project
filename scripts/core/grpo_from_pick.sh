#!/usr/bin/env bash
source scripts/core/common.sh
P=$S/runs/core/grpo_pick_lr WAIT=${PICK_WAIT:-10800} t=0
until [ -s $P ]; do
  [ $t -lt $WAIT ] || { echo "no GRPO lr pick at $P after ${WAIT}s" >&2; exit 1; }
  sleep 30; t=$((t + 30))
done
LR=$(tr -d '[:space:]' < $P)
echo "GRPO lr pick $LR (waited ${t}s)"
exec bash scripts/core/grpo_writer.sh "$1" "$LR" "${@:2}"
