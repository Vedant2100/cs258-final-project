# Main Results

## Overall accuracy and category breakdown

Under the 160-token limit, GRPO, offline DPO, and iterative DPO all beat the brevity prompt (`fit_terse`, 0.383 EM) on the 300 fresh episodes, while RFT stays at 0.372 (Figure 2, Table II). GRPO has the highest mean (0.434, +0.052 over `fit_terse`), though it is not significantly above offline DPO or iterative DPO under the training QA model or under a held-out Llama-3.1-8B QA model (Table V).

Comparing extraction pipelines highlights the role of the 160-token cap (Table II). A 32B pipeline with no between-session limit reaches 0.768 because it stores every extracted claim across sessions and cuts only at the end. When held to the same 160-token memory between sessions, a 1.7B pipeline drops to 0.24–0.33 (well below every trained model), and a 32B pipeline that keeps dates and sources runs out of room and falls to 0.347, below GRPO and even below the prompted 1.7B baselines. Only a 32B pipeline that strips dates and sources to keep plain sentences stays above GRPO (0.502), at the cost of a higher stale-only share (0.43 vs. 0.34–0.38 for GRPO).

Looking at individual question types (Figure 3, Table II), almost all of GRPO's gain comes from **stable facts** (+0.232 over `fit_terse`, reaching 0.917), which is the only category where GRPO separates reliably from DPO and iterative DPO. **Conflict resolution** rises by only +0.041 across all trained methods and stays far below the oracle (0.999). Meanwhile, **abstention** drops for DPO (−0.092) and iterative DPO (−0.106), with GRPO moving in the same direction (−0.066, CI includes zero). That drop happens on facts claimed only by the exposed unreliable source: correct "unknown" replies fall from 0.66–0.69 under `fit_terse` to 0.51–0.53 after training, and 80–86% of the errors repeat that source's claim. On unstated facts, GRPO stays at the prompt's level (0.862).

Why do trained models keep more stable facts? Not by writing shorter notes: GRPO outputs roughly 238 raw tokens per session, almost identical to the untrained model's 240, so the 160-token cutoff still drops about a third of its output. Instead, trained models place useful facts earlier: 89–96% of the correct values they generate appear before the 160-token limit, compared with 88% for `fit_terse` and 80% for the base untrained prompt.

## Effect of the 160-token limit (budget sweep)

To test how much of the gain depends on a tight memory limit, we re-evaluated the 160-token models without retraining when the stored limit is raised to 512 or 1,024 tokens (Figure 4), and across an extended sweep from 80 to 1,280 tokens. With extra room, the untrained model jumps by ~7 points (to 0.438–0.440) and catches up to GRPO: GRPO no longer beats the untrained model by a statistically significant margin at 512 or 1,024 tokens under *either* the Qwen3-4B training QA model or a held-out QA model (Phi-3.5-mini). Against `fit_terse` (which is prompted to stay short), GRPO keeps a smaller positive lead across all budgets under Qwen3-4B (+0.059 at 80 tokens down to +0.028 at 1,280 tokens) and through 512 tokens under Phi-3.5.

Raising the limit also uncovers a bug in plain GRPO: two of its three seeds fall into **repetition loops** once the memory limit grows, with 45–59% of their lines duplicated at 320 tokens and 66–80% at 1,024 tokens (the third seed stays at 7.5%). At 160 tokens those duplicates fell after the cutoff and went unpenalized; at 1,024 tokens they pull GRPO's density down to 0.85 correct values per 100 stored tokens, compared to 2.0–2.1 for DPO.

## Self-answer reward comparison

To test whether a separate 4B QA model is needed during training, we also trained GRPO using the memory manager's own fixed 1.7B base model as the QA model (closer to Supersede [@supersede]). Across three seeds, separate-QA GRPO and self-answer GRPO do not differ significantly under either Qwen3-4B (+0.016 [−0.027, +0.068]) or Qwen3-1.7B (+0.010 [−0.025, +0.050]), mainly because one self-answer seed scored only 0.362. Self-answer GRPO does not beat `fit_terse` under any QA model, and under Qwen3-4B is not significantly above the base untrained model (+0.050 [−0.005, +0.095]).
