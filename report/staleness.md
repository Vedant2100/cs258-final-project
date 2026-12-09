# Staleness and Conflict Resolution

## Accuracy training increases staleness

Our initial expectation was that training on QA accuracy would teach the manager to drop old values. The stored memories show the opposite (Fig. 5, Table III). On both validation and fresh splits, every method that improves exact match (GRPO, offline DPO, and iterative DPO) stores *more* conflict facts in a stale-only state and produces more superseded answers, with no range overlap against the prompted baselines. RFT neither improves accuracy nor changes staleness.

The budget sweep explains why. Giving the untrained model 1,024 tokens instead of 160 pushes its superseded answers from 0.29 up to 0.43–0.44 and moves its stale-only share into the trained range. Staleness is a byproduct of retaining more of the stream without resolving dates, not something specific to RL.

We also tracked late-stale overwrites: how often an older claim arriving *after* the current value overwrites a memory that previously held only the current value. Seed variance dominates everything else here. GRPO seeds alone range from 0.12 to 0.46 (Fig. 5, right). One seed kept existing values intact while another overwrote them, so plain exact-match training gives no consistent overwrite behavior.

## Reward variants and an operations interface

Exact-match reward treats a superseded answer and "unknown" identically (both score 0). We therefore tested five GRPO reward variants and an explicit edit-command interface, three seeds each, with fixed pass/fail rules set beforehand (Fig. 6, Tables III–IV).

Subtracting a penalty when the QA model gives a superseded answer did not improve conflict resolution. At λ = 1.0 (scoring a stale conflict answer −1 instead of 0), superseded answers drop by half, but conflict accuracy falls too and "unknown" answers jump to 60.5% (Table IV). Two of the three seeds score worse than the untrained baseline overall, and one seed starts every memory with a long filler preamble that pushes facts past token 160. Lighter penalties (λ = 0.25 and 0.5) and +0.25 partial credit for saying "unknown" on conflicts trace the same curve (Fig. 6, left): fewer stale answers simply mean more abstentions, and the partial credit costs −0.034 EM, wiping out GRPO's lead over the concise prompt. Across all six reward settings, accuracy on answered conflict questions stays flat at 38–40% (Fig. 6, right). The penalties taught the manager to induce abstention rather than figure out which date was newer.

The repetition penalty was the one reward change that worked as intended. Subtracting 0.5 times the episode's duplicate-line share leaves 160-token EM unchanged (−0.002, not significant) and holds duplicate lines under 4.3% at 1,024 tokens, down from 66–80% on the two looping plain-GRPO seeds (7.5% on seed 3). At 1,024 tokens, exact match also climbs from 0.447 to 0.472.

Replacing free-text rewrites with deterministic `SET`, `DEL`, and `NOTE` commands made staleness worse. Validation stale-only share rose to 0.39–0.41 (mean 0.405 vs. 0.365 for free-text GRPO) across all seeds (Table III), with no significant EM gain under Qwen3-4B and lower EM under Phi-3.5. RL learned to issue fewer updates (0.8–1.3 vs. 1.7 per session untrained), almost never call `DEL` (0.02–0.09 vs. 0.33 per session), and pile up free-text `NOTE` lines (5.2–7.7 vs. 0.9) until truncation cut them off.

## Opposite update direction check

In the main benchmark, the current answer happens to match real-world knowledge on 44–46% of conflict facts. As a sanity check, we evaluated all trained models on 300 episodes where the real-world value is *always* the earliest, outdated claim. The gains stay just as large (GRPO +0.060, DPO +0.040, iterative DPO +0.037 over the concise prompt; RFT −0.010), ruling out pretraining-knowledge shortcuts.
