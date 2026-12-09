# Methodology

## Terminology

Throughout the paper, the memory manager (or writer) refers to Qwen3-1.7B [@qwen3] with a rank-16 LoRA adapter [@lora]. It reads one session at a time and rewrites a free-text memory capped at 160 tokens. The QA model (or reader) is a separate model whose weights are never updated (Qwen3-4B during training, plus three held-out models at test time). It reads only the final memory, and its exact-match accuracy (EM) serves as the reward.

Our main untrained reference is a concise prompt (labeled `fit_terse` in the figures and tables): the same base Qwen3-1.7B model with "no commentary or notes" added to the token-limit rule, picked over two other short-length prompt wordings on validation. A conflict fact is any fact that gets competing values across sessions, where the latest valid date wins. We call a memory stale-only on a conflict fact if it keeps an outdated or unreliable value without the current one, and we call a QA reply a superseded answer if it outputs an older value. Abstention questions expect "unknown", either because the fact never appeared (unstated-fact abstention) or because only the unreliable source claimed it (unreliable-source abstention).

## Task and data

Fig. 1 outlines the episode loop and Table I summarizes the splits and methods. Evaluation episodes have 3–4 sessions of about 12 statements each (~930 characters per session); training episodes use 2 sessions. Statements are built from MQuAKE [@mquake] counterfactual edits and paraphrased by an LLM so regex rules do not work. After each session, the manager sees only its previous memory and the new session. Any output past 160 tokens is cut off before the next session or QA step. An oracle memory built from the true current facts fits inside 160 tokens on 99.8% of episodes (median 128 tokens) and gets 0.980 EM.

Every episode ends with eight questions: five conflict questions, one stable fact stated once, one two-step multi-hop question chaining a changed fact to a second fact, and one abstain question. Four constraints block trivial heuristics. Older claims arrive after current ones on 37% of changing facts, so keeping the last mention fails. Dates mix calendar dates (~40%), relative offsets (~35%), and references to earlier reports (~25%). Entities use aliases, and about 25% of lines are filler chatter. An Audit-Desk correction exposes one unreliable source per episode, and true answers match real-world facts only 44–46% of the time.

We generate 2,000 train, 300 validation, 300 test, and 300 fresh episodes from an independent seed never used for tuning. Asked subjects do not overlap across splits. Validation is used only for hyperparameter and prompt choices; all headline numbers come from the 300 fresh episodes.

## Training methods and baselines

Every trained method starts from Qwen3-1.7B [@qwen3] with rank-16 LoRA [@lora], optimizes Qwen3-4B exact match, and uses 9,600 scored memories per seed across three seeds. Hyperparameters were selected on validation at seed 0 and are listed in Table I.

GRPO [@grpo] is on-policy RL: at each step it samples 8 candidate memories per episode from the current policy and increases the probability of rollouts that score above the episode's group mean (300 steps, no KL penalty). Offline DPO [@dpo] trains on preference pairs sampled once from the base model whenever two rollouts on the same episode differ by at least 3 of 8 correct answers. Iterative DPO [@onlinedpo] repeats DPO for three rounds, resampling fresh memories from the updated model each round to test whether offline drift explains any gap to GRPO. RFT [@rft] runs supervised fine-tuning on the single highest-scoring rollout per episode whenever it beats the episode mean.

Untrained baselines cover the raw base prompt, the concise prompt, and extraction pipelines where a 1.7B, 4B, or 32B model extracts structured claims resolved by deterministic date, alias, and audit rules. Standard pipelines keep every extracted claim until the episode finishes. For a fair comparison, we also run pipelines held to 160 tokens between sessions, both with dates/sources kept and with plain fact sentences only. Finally, we test five GRPO reward modifications (stale penalties at λ = 0.25, 0.5, and 1.0; +0.25 partial credit for answering "unknown" on conflicts; and a 0.5 duplicate-line penalty) plus an operations manager that updates memory through explicit `SET`, `DEL`, and `NOTE` commands.

## Evaluation and statistical protocol

Evaluation uses greedy decoding on the 300 fresh episodes. Exact match normalizes case and known aliases. Every paired comparison reports a mean difference and a 95% confidence interval from a two-level bootstrap (4,000 resamples over both training seeds and paired episodes). Greedy decoding with LoRA in vLLM is not bitwise deterministic across runs, so we also ran every prompted baseline and pipeline three times (both manager and QA model) and included those runs in the bootstrap. We call a difference significant only when its 95% interval excludes zero. For staleness comparisons across methods, we also require non-overlapping seed or run ranges. Held-out QA model and per-category numbers are not adjusted for multiple testing.
