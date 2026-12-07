"""Multi-session GRPO / RLOO for the memory writer (LoRA on Qwen3-1.7B).

One trajectory = the writer's memory rewrites over all sessions of an episode. Reward
= frozen reader's exact match on the six questions from the final memory. The
episode-level advantage is applied to every writer generation in the trajectory
(credit spread across sessions). One gradient step per batch, so this is on-policy
and the PPO ratio is 1 (no clipping needed); beta = 0 (no KL) in this version.

  advantages: grpo -> (r - mean_g) / (std_g + 1e-4)     rloo -> r - mean_{others}

Layout: rollouts with vLLM + LoRA on the writer GPU, gradients with HF+PEFT on the
same GPU, and the reader as an OpenAI-compatible `vllm serve` on another GPU:

  CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-4B --port 8401 --max-model-len 2048
  CUDA_VISIBLE_DEVICES=0 python -m stalestream.grpo --episodes train_2s.jsonl \
      --aliases value_aliases.json --steps 20 --algo grpo --out runs/grpo_timing
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch

from .baselines import BUDGET_TOKENS, n_tokens, truncate
from .ops import apply_ops, note_share
from .diagnostics import Mem, _names
from .reader import READER_MAX_TOKENS, exact_match, normalize, parse_answers, reader_prompts, score
from .writer import build_prompt, clean, lora_cap


def noncurrent_values(ep):
    """Per asked question: the non-current values claimed for that slot in the stream (superseded or from
    the unreliable source), from the generator labels; empty for non-conflict questions. Training reward only."""
    h = ep["hidden"]
    out = []
    for sid, cat in zip(h["asked_slots"], h["categories"]):
        if cat != "conflict":
            out.append([])
            continue
        t = h["truth"][sid]
        names = set(_names(h, t["subject"]))
        vals = {k[3] for sess in h["must_keep"] for k in sess
                if len(k) == 4 and k[0] != "Audit-Desk" and k[2] in names and k[3] != t["value"]}
        out.append(sorted(vals))
    return out


def stale_penalized(preds, golds, noncur, aliases, lam):
    """Per question: 1 if EM, -lam if a conflict answer matches a non-current value (an abstention never does), else 0; then the mean.
    Returns (reward, em, n_penalized)."""
    em, hits = score(preds, golds, aliases)
    r = []
    for p, hit, nc in zip(preds, hits, noncur):
        stale = normalize(p) != "unknown" and any(exact_match(p, v, aliases) for v in nc)
        r.append(1.0 if hit else (-lam if stale else 0.0))
    return sum(r) / len(r), em, sum(x < 0 for x in r)


def unknown_credited(preds, golds, cats, aliases, credit):
    """Per question: 1 if EM, CREDIT if a conflict answer is "unknown" (and not EM), else 0; then the mean.
    Returns (reward, em, n_credited)."""
    em, hits = score(preds, golds, aliases)
    r = [1.0 if hit else (credit if cat == "conflict" and normalize(p) == "unknown" else 0.0)
         for p, hit, cat in zip(preds, hits, cats)]
    return sum(r) / len(r), em, sum(0.0 < x < 1.0 for x in r)


def dup_share(text):
    """Duplicate-line share of one raw writer output: (lines - unique lines) / lines after Mem normalisation."""
    lines = Mem(text).lines
    return (len(lines) - len(set(lines))) / len(lines) if lines else 0.0


def reader_rewards(url, model, tok, memories, question_lists, golds, aliases, noncur=None, lam=0.0, cats=None,
                   unk_credit=0.0, capture=None):
    prompts = reader_prompts(tok, memories, question_lists)

    def call(chunk):
        r = requests.post(f"{url}/v1/completions", timeout=600, json={
            "model": model, "prompt": chunk, "temperature": 0.0, "max_tokens": READER_MAX_TOKENS})
        r.raise_for_status()
        return [c["text"] for c in sorted(r.json()["choices"], key=lambda c: c["index"])]

    chunks = [prompts[i:i + 32] for i in range(0, len(prompts), 32)]
    with ThreadPoolExecutor(4) as ex:
        texts = [t for out in ex.map(call, chunks) for t in out]
    if capture is not None:
        capture.extend(zip(prompts, texts))
    if unk_credit:
        return [unknown_credited(parse_answers(t, len(q)), g, c, aliases, unk_credit)
                for t, q, g, c in zip(texts, question_lists, golds, cats)]
    if not lam:
        return [score(parse_answers(t, len(q)), g, aliases)[0] for t, q, g in zip(texts, question_lists, golds)]
    return [stale_penalized(parse_answers(t, len(q)), g, nc, aliases, lam)
            for t, q, g, nc in zip(texts, question_lists, golds, noncur)]


def advantages(rewards, group, algo):
    out = []
    for i in range(0, len(rewards), group):
        g = rewards[i:i + group]
        mean = sum(g) / len(g)
        if algo == "grpo":
            std = math.sqrt(sum((x - mean) ** 2 for x in g) / len(g))
            out += [(x - mean) / (std + 1e-4) for x in g]
        else:
            out += [x - (sum(g) - x) / (len(g) - 1) for x in g]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--aliases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--reader-url", default="http://127.0.0.1:8401")
    ap.add_argument("--reader-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--algo", choices=["grpo", "rloo"], default="grpo")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--episodes-per-step", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampler-gpu-mem", type=float, default=0.35,
                    help="vLLM sampler share of the GPU; 0.35 = 2-GPU layout, smaller when the reader shares the GPU")
    ap.add_argument("--loss-budget", type=int, default=BUDGET_TOKENS,
                    help="score only the first N completion tokens: memory is head-truncated to the budget, so "
                         "later tokens cannot change the reward and only add gradient noise. 0 = all tokens "
                         "(the behavior of every run before 2026-11-17)")
    ap.add_argument("--stale-penalty", type=float, default=0.0,
                    help="post-core extension: reward -LAMBDA (instead of 0) on a conflict question whose answer "
                         "matches a non-current claimed value; 0 = plain EM, the preregistered reward")
    ap.add_argument("--writer-mode", choices=["free", "ops"], default="free",
                    help="ops: the policy emits edit operations applied by stalestream.ops (ablation S-b)")
    ap.add_argument("--unknown-credit", type=float, default=0.0,
                    help="ablation b4a: reward CREDIT (instead of 0) for an \"unknown\" answer on a conflict question; 0 = plain EM")
    ap.add_argument("--rep-penalty", type=float, default=0.0,
                    help="ablation b4b: subtract W x the episode's mean duplicate-line share of the raw outputs; 0 = plain EM")
    ap.add_argument("--dump-step0", type=Path, default=None,
                    help="replay-gate rule v2: write step 0's per-sample completion hash, reader prompt hash, reader "
                         "answer text and reward to this file; default off (no effect on training)")
    ap.add_argument("--budget", type=int, default=BUDGET_TOKENS,
                    help="b2: stored-memory cut in tokens, also the budget the writer prompt states; default 160 (core)")
    ap.add_argument("--save-at", type=int, nargs="*", default=[],
                    help="S3: also save the adapter after these step counts as adapter_step<N>; default none")
    args = ap.parse_args()
    if sum(bool(x) for x in (args.stale_penalty, args.unknown_credit, args.rep_penalty)) > 1:
        raise SystemExit("stale penalty, unknown credit and repetition penalty are separate arms; set at most one")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    aliases = json.loads(args.aliases.read_text())
    eps = [json.loads(l) for l in args.episodes.open()]
    reader_tok = AutoTokenizer.from_pretrained(args.reader_model)

    llm = LLM(model=args.model, enable_lora=True, max_lora_rank=lora_cap(args.lora_r), max_loras=1,
              gpu_memory_utilization=args.sampler_gpu_mem, max_model_len=4096, seed=args.seed)
    tok = llm.get_tokenizer()
    policy = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    policy.gradient_checkpointing_enable()
    policy.enable_input_require_grads()
    policy = get_peft_model(policy, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                               "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)
    sp = SamplingParams(temperature=args.temperature, top_p=1.0, max_tokens=args.max_new)
    log = (args.out / "train_log.jsonl").open("a")

    for step in range(args.steps):
        t0 = time.time()
        adapter = args.out / "adapter_current"
        policy.save_pretrained(adapter)
        lora = LoRARequest(f"s{step}", step + 1, str(adapter))
        batch = random.sample(eps, args.episodes_per_step)
        trajs = [ep for ep in batch for _ in range(args.group)]
        memories = [""] * len(trajs)
        gens = []
        ops_log = []
        dups = [[] for _ in trajs]
        for s in range(max(len(ep["sessions"]) for ep in batch)):
            idx = [i for i, ep in enumerate(trajs) if s < len(ep["sessions"])]
            prompts = [build_prompt(tok, memories[i], trajs[i]["sessions"][s], s, budget=args.budget, mode=args.writer_mode) for i in idx]
            outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
            for i, p, o in zip(idx, prompts, outs):
                gens.append((i, p, list(o.outputs[0].token_ids)))
                dups[i].append(dup_share(clean(o.outputs[0].text)))
                if args.writer_mode == "ops":
                    rendered, ost = apply_ops(memories[i], clean(o.outputs[0].text))
                    ops_log.append((ost, n_tokens(rendered), note_share(rendered, n_tokens)))
                    memories[i] = truncate(rendered, args.budget)
                else:
                    memories[i] = truncate(clean(o.outputs[0].text), args.budget)
        t_roll = time.time()

        cap = []
        rewards = reader_rewards(args.reader_url, args.reader_model, reader_tok, memories,
                                 [ep["questions"] for ep in trajs], [ep["hidden"]["answers"] for ep in trajs], aliases,
                                 [noncurrent_values(ep) for ep in trajs], args.stale_penalty,
                                 [ep["hidden"]["categories"] for ep in trajs], args.unknown_credit,
                                 capture=cap if (args.dump_step0 and step == 0) else None)
        if args.dump_step0 and step == 0:
            import hashlib
            toks = {}
            for i, _, t in gens:
                toks.setdefault(i, []).append(t)
            with open(args.dump_step0, "w") as fh:
                for i, (rp, rt) in enumerate(cap):
                    rw = rewards[i][0] if isinstance(rewards[i], (list, tuple)) else rewards[i]
                    fh.write(json.dumps({"i": i, "episode_id": trajs[i]["episode_id"],
                                         "completion_sha": hashlib.sha256(json.dumps(toks.get(i, [])).encode()).hexdigest(),
                                         "reader_prompt_sha": hashlib.sha256(rp.encode()).hexdigest(),
                                         "reader_text": rt, "reward": rw}) + "\n")
        ep_dup = [sum(d) / len(d) for d in dups]
        extra = {"dup_share_mean": sum(ep_dup) / len(ep_dup)}
        if ops_log:
            n_lines = sum(o[0]["lines"] for o in ops_log)
            extra.update({"writer_mode": "ops",
                          "ops_frac_invalid_lines": sum(o[0]["invalid"] for o in ops_log) / max(1, n_lines),
                          "ops_frac_no_valid_op": sum(1 for o in ops_log if o[0]["lines"] == o[0]["invalid"]) / len(ops_log),
                          "ops_set_update": sum(o[0]["set_update"] for o in ops_log) / len(ops_log),
                          "ops_set_new": sum(o[0]["set_new"] for o in ops_log) / len(ops_log),
                          "ops_del": sum(o[0]["del"] for o in ops_log) / len(ops_log),
                          "ops_note": sum(o[0]["note"] for o in ops_log) / len(ops_log),
                          "ops_rendered_tokens": sum(o[1] for o in ops_log) / len(ops_log),
                          "ops_frac_rendered_truncated": sum(o[1] > args.budget for o in ops_log) / len(ops_log),
                          "ops_note_share": sum(o[2] for o in ops_log) / len(ops_log)})
        if args.stale_penalty:
            n_q = sum(len(ep["questions"]) for ep in trajs)
            extra.update({"stale_penalty": args.stale_penalty, "em_mean": sum(x[1] for x in rewards) / len(rewards),
                          "frac_questions_penalized": sum(x[2] for x in rewards) / n_q})
            rewards = [x[0] for x in rewards]
        if args.unknown_credit:
            n_q = sum(len(ep["questions"]) for ep in trajs)
            extra.update({"unknown_credit": args.unknown_credit, "em_mean": sum(x[1] for x in rewards) / len(rewards),
                          "frac_questions_credited": sum(x[2] for x in rewards) / n_q})
            rewards = [x[0] for x in rewards]
        if args.rep_penalty:
            extra.update({"rep_penalty": args.rep_penalty, "em_mean": sum(rewards) / len(rewards)})
            rewards = [r - args.rep_penalty * d for r, d in zip(rewards, ep_dup)]
        adv = advantages(rewards, args.group, args.algo)
        t_rew = time.time()

        policy.train()
        opt.zero_grad(set_to_none=True)
        active = [g for g in gens if abs(adv[g[0]]) > 1e-8]
        total_loss = 0.0
        for k in range(0, len(active), args.micro_batch):
            mb = active[k:k + args.micro_batch]
            seqs, masks = [], []
            for i, p, comp in mb:
                pid = tok(p, add_special_tokens=False)["input_ids"]
                seqs.append(pid + comp)
                n_scored = min(len(comp), args.loss_budget) if args.loss_budget > 0 else len(comp)
                masks.append([0] * len(pid) + [1] * n_scored + [0] * (len(comp) - n_scored))
            L = max(map(len, seqs))
            ids = torch.full((len(mb), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(mb), L), dtype=torch.long)
            cm = torch.zeros((len(mb), L), dtype=torch.float)
            for j, (sq, m) in enumerate(zip(seqs, masks)):
                ids[j, :len(sq)] = torch.tensor(sq)
                att[j, :len(sq)] = 1
                cm[j, :len(sq)] = torch.tensor(m, dtype=torch.float)
            ids, att, cm = ids.cuda(), att.cuda(), cm.cuda()
            start = min(m.index(1) for m in masks) - 1
            logits = policy(input_ids=ids, attention_mask=att, logits_to_keep=L - start).logits[:, :-1]
            tgt = ids[:, start + 1:]
            lp = logits.gather(-1, tgt[..., None]).squeeze(-1).float() - torch.logsumexp(logits.float(), -1)
            m = cm[:, start + 1:]
            a = torch.tensor([adv[i] for i, _, _ in mb], device=lp.device)
            per_seq = (lp * m).sum(-1) / args.max_new
            loss = -(a * per_seq).sum() / max(1, len(gens))
            loss.backward()
            total_loss += loss.item()
            del logits, lp
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item()
        opt.step()
        t_end = time.time()

        rec = {"step": step, "algo": args.algo, "loss_budget": args.loss_budget, "reward_mean": sum(rewards) / len(rewards),
               "reward_std": float(torch.tensor(rewards).std()), "loss": total_loss, "grad_norm": gnorm,
               "frac_zero_adv_groups": sum(1 for i in range(0, len(rewards), args.group)
                                           if len(set(rewards[i:i + args.group])) == 1) / args.episodes_per_step,
               "mean_completion_tokens": sum(len(g[2]) for g in gens) / len(gens),
               "frac_truncated": sum(len(g[2]) > args.budget for g in gens) / len(gens),
               "frac_tokens_discarded": sum(max(0, len(g[2]) - args.budget) for g in gens)
                                        / max(1, sum(len(g[2]) for g in gens)),
               "t_rollout": round(t_roll - t0, 2), "t_reward": round(t_rew - t_roll, 2),
               "t_backward": round(t_end - t_rew, 2), "t_step": round(t_end - t0, 2), **extra}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if step + 1 in args.save_at:
            policy.save_pretrained(args.out / f"adapter_step{step + 1}")
    policy.save_pretrained(args.out / "adapter_final")


if __name__ == "__main__":
    main()
