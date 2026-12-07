# Staleness and Conflict Resolution

## Accuracy Training Increases Staleness

We initially hypothesised that optimising downstream QA accuracy would teach the memory manager to discard outdated values. Memory audits refute this (Figure 5, Table III). On both validation and fresh splits, every training method that improves exact match—GRPO, offline DPO, and iterative DPO—also **increases** the share of conflict facts stored in a stale-only state and increases superseded answers, with zero range overlap against the prompted baselines. RFT, the one method with no accuracy gain, stays at the prompt's staleness level.

The budget sweep confirms that staleness is tied to retention rather than to RL itself: when the untrained model is given 1,024 tokens instead of 160, its superseded answers climb from 0.29 to 0.43–0.44 and its stale-only share enters the trained range. Any model that retains more of the stream without resolving dates retains more outdated values along with current ones.

We also measured **late-stale overwrites**: when an older claim arrives *after* the current value while memory holds only the current one, how often does the manager overwrite it? Here seed-to-seed variance dwarfs differences between algorithms (GRPO seeds span 0.12–0.46; Figure 5, right). One seed learned to protect existing values while another learned the opposite, so no training method consistently prevents late-stale overwrites.

## Interventions: Reward Variants and an Operations Interface

If accuracy-only rewards do not penalise stale answers strongly enough, two natural remedies are (i) modifying the training reward and (ii) giving the manager explicit overwrite commands. We evaluated five GRPO reward variants and an operations-based manager, each across three seeds with preregistered decision rules (Figure 6, Tables III–IV).

**Stale-answer penalties and abstention credit buy caution, not resolution.** Penalising a superseded conflict answer by −1 instead of 0 (λ = 1.0) cuts superseded answers in half, but conflict accuracy collapses alongside it while "unknown" responses jump to 60.5% (Table IV). Two of the three seeds fall below the untrained baseline overall, with one seed opening every memory with a verbose preamble that pushes real facts past the truncation boundary. Softer penalties (λ = 0.25 and 0.5) and +0.25 partial credit for answering "unknown" on conflicts move smoothly along the exact same caution trade-off (Figure 6, left): superseded answers fall only as "unknown" rises, and the partial credit costs −0.034 EM, erasing GRPO's lead over the tuned prompt. Crucially, across all six reward settings, **accuracy among committed answers remains flat at 38–40%** (Figure 6, right). Penalising stale answers never taught the model *which* value was current; it only taught it to stop committing.

**A duplicate-line penalty cleanly fixes looping.** Subtracting 0.5 times the episode's duplicate-line share from the reward is the one unambiguous win: it preserves plain GRPO's exact match at 160 tokens (−0.002, n.s.) while cutting duplicate-line share below 4.3% even when evaluated at 1,024 tokens (vs. 7.5–79.5% for plain GRPO), raising descriptive 1,024-token EM from 0.447 to 0.472.

**Explicit edit operations make staleness worse.** Replacing free-text rewriting with deterministic `SET`, `DEL`, and `NOTE` commands failed to reduce staleness: its validation stale-only share (0.39–0.41) sits *above* free-form GRPO across all seeds (Table III), with no significant EM gain under Qwen3-4B and lower EM under Phi-3.5. Rather than overwriting or deleting old entries, RL trained the operations manager to issue *fewer* updates (0.8–1.3 vs. 1.7 per session untrained), almost no deletes (0.02–0.09 vs. 0.33), and far more free-text `NOTE` lines (5.2–7.7 vs. 0.9) that truncation discards.

## Opposite Update Direction Check

In our main benchmark, the current value matches real-world knowledge in 44–46% of conflict facts. As a directional control, we also evaluated all trained models on 300 episodes where the real-world value is *always* the earliest, outdated claim. Gains carry over at the same magnitude (GRPO +0.060, DPO +0.040, iterDPO +0.037 over the length-tuned prompt; RFT −0.010), confirming that the improvements do not rely on pretrained world knowledge.
