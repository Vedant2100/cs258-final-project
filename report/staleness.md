# Staleness and Conflict Resolution

## Accuracy training increases staleness

We initially expected accuracy training to push the memory manager to drop outdated values. Instead, the stored memories show the opposite (Figure 5, Table III). On both validation and fresh splits, every training method that improves exact match (GRPO, offline DPO, and iterative DPO) also **increases** the share of conflict facts stored in a stale-only state and increases superseded answers, with no range overlap against the prompted baselines. RFT, which adds no accuracy gain, stays at the prompt's staleness level.

The budget sweep confirms that staleness comes from keeping more of the stream rather than from RL itself. When the untrained model gets 1,024 tokens instead of 160, its superseded answers climb from 0.29 to 0.43–0.44 and its stale-only share enters the trained range. Any model that keeps more facts without resolving dates keeps more outdated values alongside current ones.

We also measured **late-stale overwrites**: when an older claim arrives *after* the current value while memory holds only the current one, how often does the manager overwrite it? Seed-to-seed variance is much larger than differences between algorithms (GRPO seeds span 0.12–0.46; Figure 5, right). One seed protected existing values while another overwrote them, so no training method reliably blocks late-arriving stale claims.

## Reward variants and an operations interface

Because accuracy-only rewards do not penalize stale answers directly, we tested five GRPO reward variants and an explicit operations interface across three seeds each, using fixed pass/fail criteria chosen before running the experiments (Figure 6, Tables III–IV).

**Stale-answer penalties and abstention credit raise "unknown" responses without fixing conflicts.** Penalizing a superseded conflict answer by −1 instead of 0 (λ = 1.0) cuts superseded answers in half, but conflict accuracy falls alongside it while "unknown" responses jump to 60.5% (Table IV). Two of the three seeds fall below the untrained baseline overall, and one seed opens every memory with a long preamble that pushes real facts past the 160-token cutoff. Softer penalties (λ = 0.25 and 0.5) and +0.25 partial credit for answering "unknown" on conflicts move along the same trade-off (Figure 6, left): superseded answers drop only as "unknown" rises, and the partial credit costs −0.034 EM and erases GRPO's lead over `fit_terse`. Across all six reward settings, **accuracy among answered conflict questions stays flat at 38–40%** (Figure 6, right). Penalizing stale answers taught the model to abstain rather than identify the current value.

**A duplicate-line penalty removes looping.** Subtracting 0.5 times the episode's duplicate-line share from the reward keeps plain GRPO's exact match at 160 tokens (−0.002, not significant) while holding duplicate lines below 4.3% even at 1,024 tokens (compared with 66–80% for the two looping plain-GRPO seeds, and 7.5% for the third seed). At 1,024 tokens, overall exact match also rises from 0.447 to 0.472.

**Explicit edit commands worsen staleness.** Replacing free-text rewriting with deterministic `SET`, `DEL`, and `NOTE` commands raised the validation stale-only share to 0.39–0.41 (mean 0.405 vs. 0.365 for free-text GRPO), above free-text GRPO across all seeds (Table III), with no significant EM gain under Qwen3-4B and lower EM under Phi-3.5. Rather than overwriting or deleting old entries, RL trained the operations manager to issue fewer updates (0.8–1.3 vs. 1.7 per session untrained), almost no deletes (0.02–0.09 vs. 0.33 per session), and many more free-text `NOTE` lines (5.2–7.7 vs. 0.9) that get cut off.

## Opposite update direction check

In our main benchmark, the current value matches real-world knowledge in 44–46% of conflict facts. To check whether world knowledge affects the gap, we also evaluated all trained models on 300 episodes where the real-world value is *always* the earliest, outdated claim. Gains stay the same size (GRPO +0.060, DPO +0.040, iterDPO +0.037 over `fit_terse`; RFT −0.010), so the improvement does not rely on pretrained world knowledge.
