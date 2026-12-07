#!/usr/bin/env bash
source scripts/core/common.sh
STAGE=${STAGE:?STAGE=fetch|pilot|fresh}
LLAMA=meta-llama/Llama-3.1-8B-Instruct
LLAMA_REV=0e9e39f249a16976918f6564b8830bc894c89659
R=$S/runs/ext/llama_reader
C=$S/runs/core
mkdir -p "$R"
log_code

fetch_stage() {
  HF_HOME=$S/hf HF_HUB_OFFLINE=0 HF_TOKEN_PATH=$HOME/.cache/huggingface/token python - "$LLAMA" "$LLAMA_REV" <<'EOF' | tee -a $R/progress.log
import os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1:]
p = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
refs = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--")) / "refs"
refs.mkdir(parents=True, exist_ok=True)
(refs / "main").write_text(rev)
print(f"{repo} @ {rev}: {sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())} bytes", flush=True)
EOF
}

read_one() {
  local name=$1 ep=$2; shift 2
  steplog r_$name "$R/eval_$name.log" env CUDA_VISIBLE_DEVICES=0 python -m stalestream.reader --episodes $ep \
    --aliases $AL --mquake $MQ --model $LLAMA "$@" --out $R/eval_$name.jsonl
  log "eval $name: $(tail -4 $R/eval_$name.log | tr -d '\n ' | cut -c1-300)"
}

pilot_stage() {
  read_one oracle_val $D/val.jsonl --arms oracle
  python - $R/eval_oracle_val.jsonl <<'EOF' | tee -a $R/progress.log
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
em = sum(r["qa_exact_match"] for r in rows) / len(rows)
pf = sum(not r["list_parsed"] for r in rows) / len(rows)
print(json.dumps({"llama_oracle_val_em": round(em, 4), "parse_fail": round(pf, 4), "episodes": len(rows), "gate": 0.90, "pass": em >= 0.90}))
EOF
}

gate_ok() {
  python - $R/eval_oracle_val.jsonl <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
sys.exit(0 if sum(r["qa_exact_match"] for r in rows) / len(rows) >= 0.90 else 1)
EOF
}

fresh_stage() {
  [ -f $R/eval_oracle_val.jsonl ] || { log "STOP: run the pilot first"; exit 1; }
  gate_ok || { log "STOP: Llama oracle pilot below 0.90 on v4 val"; exit 1; }
  local B=$C/baselines_fresh s
  need $B/prompted_1.7b.jsonl $B/extract_rules_32b_ctx.jsonl $C/fit_fresh/prompted_1.7b_fit.jsonl
  read_one baselines_fresh $DF/test.jsonl --arms oracle no_memory prompted_1.7b extract_rules_32b_ctx \
    --memories $B/prompted_1.7b.jsonl --memories $B/extract_rules_32b_ctx.jsonl
  read_one fit_fresh $DF/test.jsonl --arms prompted_1.7b_fit --memories $C/fit_fresh/prompted_1.7b_fit.jsonl
  for s in 0 1 2; do
    read_one grpo_s${s}_fresh $DF/test.jsonl --arms grpo --memories $C/grpo_lr3e-5_s$s/mem_grpo_fresh.jsonl
    read_one dpo_s${s}_fresh $DF/test.jsonl --arms dpo --memories $C/dpo_lr5e-5_ep3_s$s/mem_dpo_fresh.jsonl
    read_one iterdpo_s${s}_fresh $DF/test.jsonl --arms iterdpo --memories $C/iterdpo_lr5e-5_ep3_b0.1_s$s/mem_iterdpo_fresh.jsonl
    read_one rft_s${s}_fresh $DF/test.jsonl --arms rft --memories $C/rft_lr1e-4_ep2_s$s/mem_rft_fresh.jsonl
  done
}

case $STAGE in
  fetch) fetch_stage ;;
  pilot) pilot_stage ;;
  fresh) fresh_stage ;;
  *) log "unknown STAGE $STAGE"; exit 1 ;;
esac
log "llama_reader $STAGE DONE"
