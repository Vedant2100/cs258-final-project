# Staleness and Conflict Resolution

## Accuracy training increases staleness

Our initial expectation was that training on QA accuracy would teach the manager to drop old values. The stored memories show the opposite (Fig. 4, Table III). On both validation and fresh splits, every method that improves exact match (GRPO, offline DPO, and iterative DPO) stores *more* conflict facts in a stale-only state and produces more superseded answers, with no range overlap against the prompted baselines. RFT neither improves accuracy nor changes staleness. An opposite-direction check where real-world knowledge is always outdated confirms these gains are not pretraining shortcuts (Appendix).

The budget sweep explains why. On fresh episodes, giving the untrained model 1,024 tokens instead of 160 pushes its superseded answers from 0.29 up to 0.43–0.44 and moves its stale-only share into the trained range. Staleness is a byproduct of retaining more of the stream without resolving dates, not something specific to RL.

We also tracked late-stale overwrites: how often an older claim arriving *after* the current value overwrites a memory that previously held only the current value. Seed variance dominates everything else here. GRPO seeds alone range from 0.12 to 0.46 (Fig. 4, right). One seed kept existing values intact while another overwrote them, so plain exact-match training gives no consistent overwrite behavior.

## Reward variants and an operations interface

Exact-match reward treats a superseded answer and "unknown" identically (both score 0). We therefore tested five GRPO reward variants and an explicit edit-command interface, three seeds each, with fixed pass/fail rules set beforehand (Fig. 5, Tables III–IV).

Subtracting a penalty when the QA model gives a superseded answer did not improve conflict resolution. At λ = 1.0 (scoring a stale conflict answer −1 instead of 0), superseded answers drop by half, but conflict accuracy falls too and "unknown" answers jump to 60.5% (Fig. 5, Table IV). Two of the three seeds score worse than the untrained baseline overall, and one seed opens every memory with a long filler preamble that pushes facts past the cutoff (training diagnostics in Fig. 8). Lighter penalties (λ = 0.25 and 0.5) and +0.25 partial credit for saying "unknown" on conflicts trade off one-for-one (Fig. 5, left): fewer stale answers simply mean more abstentions, and the partial credit wipes out GRPO's lead over the concise prompt. Across all six reward settings, accuracy on answered conflict questions stays flat at 38–40% (Fig. 5, right). The penalties taught the manager to induce abstention rather than figure out which date was newer.

The repetition penalty was the one reward change that worked as intended. Subtracting 0.5 times the episode's duplicate-line share leaves 160-token EM unchanged (Table IV) and holds duplicate lines under 4.3% at 1,024 tokens (while lifting 1,024-token exact match from 0.447 to 0.472).

Replacing free-text rewrites with deterministic `SET`, `DEL`, and `NOTE` commands made staleness worse. Validation stale-only share rose across every seed (mean 0.405, range 0.389–0.414 vs. 0.365, range 0.340–0.379 for free-text GRPO; Table III), with no significant EM gain under Qwen3-4B and lower EM under Phi-3.5. Compared with the untrained operations baseline, RL learned to issue fewer slot updates, almost never call `DEL`, and pile up free-text `NOTE` lines until truncation cut them off (exact operation rates in Table VIII).

## Opposite update direction check

In the main benchmark, the current answer happens to match real-world knowledge on 44–46% of conflict facts. As a sanity check, we evaluated all trained models on 300 episodes where the real-world value is *always* the earliest, outdated claim. The gains stay just as large (GRPO +0.060, DPO +0.040, iterative DPO +0.037 over the concise prompt; RFT −0.010), ruling out pretraining-knowledge shortcuts.
