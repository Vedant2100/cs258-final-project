"""iterDPO reference check (advisor, 2026-11-19): with --init-adapter, the DPO reference must equal the
round's starting policy and must not be the base model.

Builds the DPOTrainer exactly as train_offline.py does, then computes reference log-probs for the first
examples three ways by redirecting TRL's adapter selection: through TRL's "ref" adapter, through the
trained "default" adapter (the round-start policy), and with adapters disabled (base).

  python -m stalestream.check_dpo_ref --init-adapter round0/final --data round1/dpo.jsonl --out check.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    import torch
    import trl.trainer.dpo_trainer as dt
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(a.init_adapter), is_trainable=True)
    ds = load_dataset("json", data_files=str(a.data), split="train").select(range(a.n))
    ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "chosen", "rejected")])
    cfg = DPOConfig(output_dir=str(a.out.parent / "check_tmp"), per_device_train_batch_size=a.n, bf16=True,
                    precompute_ref_log_probs=False, report_to=[], max_length=2048)
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    assert "ref" in unwrapped.peft_config, "TRL did not create a 'ref' adapter"
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(a.n)])
    batch = {k: v.to(trainer.accelerator.device) if hasattr(v, "to") else v for k, v in batch.items()}
    orig = dt.use_adapter

    def logps(target):
        dt.use_adapter = lambda m, adapter_name: orig(m, target)
        try:
            c, r = trainer.compute_ref_log_probs(trainer.model, batch)
        finally:
            dt.use_adapter = orig
        return torch.cat([c, r]).float().cpu()

    ref, pol, bas = logps("ref"), logps("default"), logps(None)
    res = {"n_sequences": int(ref.numel()), "max_abs_ref_minus_policy": float((ref - pol).abs().max()),
           "mean_abs_ref_minus_base": float((ref - bas).abs().mean()),
           "mean_abs_policy_minus_base": float((pol - bas).abs().mean())}
    res["check1_ref_equals_round_start_policy"] = res["max_abs_ref_minus_policy"] < 1e-3
    res["check2_ref_is_not_base"] = res["mean_abs_ref_minus_base"] > 10 * max(res["max_abs_ref_minus_policy"], 1e-4)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    raise SystemExit(0 if res["check1_ref_equals_round_start_policy"] and res["check2_ref_is_not_base"] else 1)


if __name__ == "__main__":
    main()
