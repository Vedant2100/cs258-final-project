# Methodology

## Terminology

To keep roles unambiguous throughout the paper, we use five standard terms:

- **Memory manager (writer):** the small model (Qwen3-1.7B [@qwen3] with a rank-16 Low-Rank Adaptation, LoRA [@lora], adapter) that reads one session at a time and rewrites a bounded free-text memory of at most 160 tokens.
- **QA model (reader):** the separate, frozen question-answering model (Qwen3-4B during training, plus three held-out models at test time) that answers questions solely from the final memory. Its exact-match accuracy is the training reward.
- **Length-tuned prompt** (`fit_terse`): the untrained 1.7B memory manager prompted with a validation-selected brevity instruction ("about 160 tokens; no commentary or notes"). It serves as our primary reference for gains beyond output formatting.
- **Conflict fact & staleness:** a fact whose value changes across sessions; the correct value is the one with the latest valid date. A memory is **stale-only** for a conflict fact if it stores an outdated or discredited value without the current one; a **superseded answer** is one where the QA model outputs an older value.
- **Abstention:** questions whose correct answer is "unknown", either because the fact was never mentioned (**unstated-fact abstention**) or because it was claimed only by the discredited source (**unreliable-source abstention**).

## Task and Data

Figure 1 illustrates the multi-session loop and Table I summarises the splits, training methods, and baselines. Each evaluation episode consists of 3–4 sessions of roughly 12 statements (~930 characters per session; training episodes use 2 sessions). Statements are built from MQuAKE counterfactual edits [@mquake] and paraphrased by an LLM so regular-expression extractors fail. After each session, the memory manager sees only its previous memory and the new session; any output past 160 tokens is head-truncated before the next session or the QA model sees it. An oracle memory fits within 160 tokens in 99.8% of episodes (median 128 tokens) and achieves 0.980 exact match.

Every episode ends with eight questions: five **conflict** questions, one **stable** fact stated once, one two-hop **multi-hop** question whose first hop changed, and one **abstain** question. Three properties prevent shortcuts: (i) in 37% of conflict facts, an older claim arrives after the current one; (ii) dates mix absolute formats (~40%), session-relative offsets (~35%), and cross-references to earlier reports (~25%); and (iii) entities appear under aliases, ~25% of lines are irrelevant chatter, and an "Audit-Desk" retraction identifies one unreliable source per episode. Current values agree with real-world facts only 44–46% of the time, preventing closed-book guessing.

We use 2,000 training, 300 validation (all model and prompt selection), 300 test, and 300 **fresh** episodes from an independent generator seed untouched by any tuning decision. Primary asked subjects are disjoint across splits; all headline results come from the fresh split because validation gaps are visibly inflated by hyperparameter selection.

## Training Methods and Baselines

All trained methods start from Qwen3-1.7B [@qwen3] with rank-16 LoRA [@lora], optimise the same frozen Qwen3-4B QA exact-match reward, and consume the same 9,600 scored memories per seed (three seeds each). Table I lists each method's hyperparameters, all selected on validation at seed 0:

- **GRPO** [@grpo]: on-policy group-relative RL (8 rollouts per episode, 300 steps, no Kullback–Leibler (KL) penalty).
- **Offline DPO** [@dpo]: preference optimisation on pairs drawn from a pool of sampled base-model rollouts whose episode exact match differs by at least 3/8.
- **Iterative DPO** [@onlinedpo]: three rounds of DPO, each sampling a fresh rollout pool from the current policy to test whether offline drift explains any gap to GRPO.
- **RFT** [@rft]: supervised fine-tuning on the highest-scoring candidate in the rollout pool whenever it beats the episode mean.

Non-trained references include the **untrained** prompt, the **length-tuned prompt** (`fit_terse`), and **extraction pipelines** in which a 1.7B, 4B, or 32B model extracts structured claims resolved by deterministic date/alias/audit rules. Because standard pipelines retain every extracted claim until the episode ends, we also evaluate **state-matched pipelines** restricted to a 160-token carried memory between sessions (either storing dates and sources so rules still apply, or plain fact sentences only). Finally, we test five GRPO reward variants (stale penalties at λ = 0.25, 0.5, and 1.0; +0.25 credit for answering "unknown" on conflicts; and a 0.5 duplicate-line penalty) and an **operations manager** that edits memory via explicit `SET`, `DEL`, and `NOTE` commands.

## Evaluation and Statistical Protocol

All evaluations use greedy decoding on the same 300 fresh episodes. Exact match (EM) normalises case and known aliases. Every paired comparison reports a mean difference and 95% confidence interval from a **two-level bootstrap** (4,000 draws resampling both training seeds and paired episodes). Because greedy vLLM decoding with LoRA is not bitwise deterministic, every prompted baseline and extraction pipeline was run three times (both manager and QA model) so run-to-run decoding variance enters the bootstrap alongside training seeds. A difference is reported as significant only when its 95% interval excludes zero; for cross-method staleness claims we additionally require non-overlapping seed/run ranges. Held-out QA model and per-category comparisons are not corrected for multiple comparisons. Full per-seed tables, bootstrap intervals, and reproduction scripts are archived in the companion repository.
