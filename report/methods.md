# Methodology

## Terminology

We use five terms consistently across the paper:

- **Memory manager (writer):** the small model (Qwen3-1.7B [@qwen3] with a lightweight Low-Rank Adaptation adapter, LoRA [@lora], rank 16, which updates a small set of adapter weights instead of the full model) that reads one session at a time and rewrites a free-text memory capped at 160 tokens.
- **QA model (reader):** a separate question-answering model whose weights are never updated (Qwen3-4B during training, plus three held-out models at test time). It answers questions using only the final memory, and its exact-match accuracy (fraction of questions answered right, EM) is the training reward.
- **Brevity prompt** (`fit_terse`): the untrained 1.7B memory manager given a short instruction picked from three prompt wordings on validation ("about 160 tokens; no commentary or notes"). It is our main baseline for checking whether training improves over simple formatting instructions.
- **Conflict fact & staleness:** a fact whose value changes across sessions, where the correct value is the one with the latest valid date. A memory is **stale-only** on a conflict fact if it stores an outdated or unreliable value without the current one, and a **superseded answer** is one where the QA model outputs an older value.
- **Abstention:** questions whose correct answer is "unknown", either because the fact was never stated (**unstated-fact abstention**) or because it was claimed only by the unreliable source (**unreliable-source abstention**).

## Task and data

Figure 1 shows the multi-session loop and Table I lists the data splits, training methods, and baselines. Each evaluation episode has 3–4 sessions of roughly 12 statements (~930 characters per session; training episodes use 2 sessions). Statements come from MQuAKE [@mquake] (real-world facts altered to fictional values) and are paraphrased by an LLM so regular-expression extractors fail. After each session, the memory manager sees only its previous memory and the new session; anything past 160 tokens is cut off before the next session or the QA model sees it. An upper-bound oracle memory (built directly from the true current facts) fits within 160 tokens in 99.8% of episodes (median 128 tokens) and reaches 0.980 exact match.

Every episode ends with eight questions: five **conflict** questions, one **stable** fact stated once, one two-step (**multi-hop**) question that chains a changed fact to a second fact, and one **abstain** question. Several rules prevent shortcuts. In 37% of changing facts, an older claim arrives after the current one, so keeping the latest mention fails. Dates mix absolute dates (~40%), session-relative offsets (~35%), and references to earlier reports (~25%), while entities appear under aliases and ~25% of lines are irrelevant chatter. An "Audit-Desk" retraction also exposes one unreliable source per episode, and current values agree with real-world facts only 44–46% of the time so guessing from pretraining knowledge fails.

We use 2,000 training, 300 validation (used for all model and prompt choices), 300 test, and 300 **fresh** episodes from an independent generator seed untouched by any tuning decision. Asked subjects do not overlap across splits, and all main results come from the fresh split because validation gaps are inflated by hyperparameter selection.

## Training methods and baselines

All trained methods start from Qwen3-1.7B [@qwen3] with rank-16 LoRA [@lora], optimize the same fixed Qwen3-4B QA exact-match reward, and use 9,600 scored memories per seed (three seeds each). Table I lists each method's hyperparameters, all picked on validation at seed 0:

- **GRPO** [@grpo]: samples 8 candidate memories ("rollouts") directly from the current model on each episode (on-policy RL) and reinforces whichever candidates score above the episode average (300 steps, with no Kullback–Leibler penalty pulling weights back toward the base model).
- **Offline DPO** [@dpo]: preference optimization on pairs of candidate memories sampled once from the untrained base model (preferring the higher-scoring memory whenever episode exact match differs by at least 3 of 8 questions).
- **Iterative DPO** [@onlinedpo]: three rounds of DPO, sampling fresh candidate memories from the updated model each round to test whether training on stale base-model outputs ("offline drift") explains any gap to GRPO.
- **RFT** [@rft]: standard supervised fine-tuning (SFT) on only the highest-scoring candidate memory in the pool whenever it beats the episode average.

Untrained baselines include the **untrained** base prompt, the **brevity prompt** (`fit_terse`), and **extraction pipelines** where a 1.7B, 4B, or 32B model extracts structured claims resolved by deterministic date, alias, and audit rules. Because standard pipelines keep every extracted claim until the episode ends, we also test **pipelines held to the same 160-token memory** between sessions (either keeping dates and sources so rules still apply, or keeping plain fact sentences only). We also test five GRPO reward variants (stale penalties at λ = 0.25, 0.5, and 1.0; +0.25 credit for answering "unknown" on conflicts; and a 0.5 duplicate-line penalty) and an **operations manager** that edits memory with explicit `SET`, `DEL`, and `NOTE` commands.

## Evaluation and statistical protocol

All evaluations use greedy decoding on the same 300 fresh episodes. Exact match (EM) normalizes case and known aliases. Every paired comparison reports a mean difference and 95% confidence interval from a **two-level bootstrap** (resampling both training seeds and paired test episodes 4,000 times so uncertainty reflects both training randomness and episode variation). Because greedy decoding with a LoRA adapter in the vLLM inference server is not bitwise deterministic, every prompted baseline and extraction pipeline was run three times (both manager and QA model) so run-to-run decoding variance enters the bootstrap alongside training seeds. A difference is treated as significant only when its 95% interval excludes zero; for cross-method staleness claims we also require non-overlapping seed or run ranges. Held-out QA model and per-category comparisons are not adjusted for multiple testing. Full per-seed tables, bootstrap intervals, and reproduction scripts are in the companion repository.
