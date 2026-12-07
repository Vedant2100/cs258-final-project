"""Offline training from the sample bank: RFT (supervised on best candidates) or DPO (preference pairs
from candidates for the same prompt). Full fine-tuning, no LoRA, one A30:
fp32 master weights with bf16 autocast, 8-bit AdamW, gradient checkpointing. DPO precomputes
reference log-probs, so no reference model is held in memory during training.

  python -m stalestream.train_offline --mode rft --data bank/rft.jsonl --out runs/rft
  python -m stalestream.train_offline --mode dpo --data bank/dpo.jsonl --out runs/dpo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rft", "dpo"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--lr", type=float, default=None, help="default 5e-6 (rft) / 1e-6 (dpo)")
    ap.add_argument("--epochs", type=float, default=None, help="default 2 (rft) / 1 (dpo)")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", type=Path, default=None,
                    help="continue training this LoRA adapter; for DPO the reference is a frozen copy of it "
                         "(TRL adds a 'ref' adapter), i.e. the starting policy of the round (iterDPO)")
    ap.add_argument("--heldout-frac", type=float, default=None,
                    help="DPO: hold out this fraction of prompt states (default 0.1; 0 = none), split by a fixed hash "
                         "of (episode, state) so pairs from one state never straddle the split; implicit-reward "
                         "accuracy and margin on it are written to dpo_heldout.json")
    ap.add_argument("--lora-r", type=int, default=0,
                    help="LoRA rank (canonical proposal: 16, same target modules as grpo.py); 0 = full fine-tuning")
    args = ap.parse_args()
    if args.lora_r and args.lr is None:
        ap.error("--lr is required with --lora-r: the full fine-tuning defaults are far too small for LoRA; "
                 "choose it on val")

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    peft_config = None
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    elif args.lora_r:
        from peft import LoraConfig
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                 "gate_proj", "up_proj", "down_proj"])
    keep = ["prompt", "completion"] if args.mode == "rft" else ["prompt", "chosen", "rejected"]
    ds = load_dataset("json", data_files=str(args.data), split="train")
    heldout = None
    frac = (0.1 if args.mode == "dpo" else 0.0) if args.heldout_frac is None else args.heldout_frac
    if frac > 0:
        import hashlib
        held = lambda r: int(hashlib.md5(f"{r['episode_id']}:{r['state']}".encode()).hexdigest(), 16) % 10000 < frac * 10000
        mask = [held(r) for r in ds]
        heldout = ds.select([i for i, m in enumerate(mask) if m])
        ds = ds.select([i for i, m in enumerate(mask) if not m])
        heldout = heldout.remove_columns([c for c in heldout.column_names if c not in keep]) if len(heldout) else None
    ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
    common = dict(output_dir=str(args.out), per_device_train_batch_size=args.batch,
                  gradient_accumulation_steps=args.grad_accum, bf16=True, gradient_checkpointing=True,
                  optim="adamw_bnb_8bit", lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=1,
                  save_strategy="no", report_to=[], seed=args.seed, max_length=args.max_length)
    if args.mode == "rft":
        from trl import SFTConfig, SFTTrainer
        cfg = SFTConfig(learning_rate=args.lr or 5e-6, num_train_epochs=args.epochs or 2,
                        completion_only_loss=True, packing=False, **common)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    else:
        from trl import DPOConfig, DPOTrainer
        cfg = DPOConfig(learning_rate=args.lr or 1e-6, num_train_epochs=args.epochs or 1, beta=args.beta,
                        precompute_ref_log_probs=True, **common)
        trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, eval_dataset=heldout, processing_class=tok,
                             peft_config=peft_config)
    step0 = None
    if args.mode == "dpo" and heldout is not None and len(heldout):
        step0 = {k: v for k, v in trainer.evaluate().items() if "accurac" in k or "margin" in k}
    trainer.train()
    if args.mode == "dpo":
        hist = trainer.state.log_history
        pick = lambda h, key: {k: v for k, v in h.items() if "accurac" in k or "margin" in k} if key in h else None
        train_logs = [pick(h, "rewards/accuracies") for h in hist if "rewards/accuracies" in h]
        held = {"n_train_pairs": len(ds), "n_heldout_pairs": len(heldout) if heldout is not None else 0,
                "train_last5": train_logs[-5:]}
        if heldout is not None and len(heldout):
            ev = trainer.evaluate()
            held["heldout"] = {k: v for k, v in ev.items() if "accurac" in k or "margin" in k}
            held["heldout_step0"] = step0
        (args.out / "dpo_heldout.json").write_text(json.dumps(held))
        print(json.dumps(held))
    hist = trainer.state.log_history
    lrs = [h["learning_rate"] for h in hist if "learning_rate" in h]
    budget = {"optimizer_steps": trainer.state.global_step, "lr_per_step": lrs, "sum_lr": sum(lrs),
              "peak_lr": args.lr, "scheduler": "cosine", "warmup_ratio": 0.05}
    (args.out / "lr_budget.json").write_text(json.dumps(budget))
    print(json.dumps({k: v for k, v in budget.items() if k != "lr_per_step"}))
    final = args.out / "final"
    if args.init_adapter:
        trainer.model.save_pretrained(final, selected_adapters=["default"])
    elif peft_config is not None:
        trainer.model.save_pretrained(final)
    else:
        trainer.model.to(torch.bfloat16).save_pretrained(final)
    tok.save_pretrained(final)
    print(f"saved {final}")


if __name__ == "__main__":
    main()
