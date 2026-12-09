# Main Results

## Overall accuracy and category breakdown

On the 300 fresh episodes, GRPO (0.434, +0.052), offline DPO (0.421, +0.038), and iterative DPO (0.416, +0.033) all beat the concise prompt (0.383), while RFT stays flat at 0.372 (Fig. 2, Table II). Under Qwen3-4B and Llama-3.1-8B, the +0.014 gap between GRPO and offline DPO is not statistically significant (Table V).

The extraction pipelines show how hard the token cap is (Table II). Without a between-session limit, a 32B pipeline reaches 0.768 by storing every extracted claim until the episode ends. Enforcing the same cap between sessions drops a 1.7B pipeline to 0.24–0.33 (well below every trained model) and drops the 32B pipeline to 0.347 whenever it keeps dates and sources, falling behind even prompted 1.7B. Stripping dates and sources down to plain sentences lets the 32B pipeline stay ahead (0.502), at the cost of higher staleness (0.43 vs. 0.34–0.38 for GRPO).

Per-category scores show where the gain actually lives (Fig. 3, Table II). Almost all of GRPO's lift is on stable facts, which jump +0.232 over the concise prompt to 0.917, the only category where it separates reliably from both DPO variants. Conflict accuracy rises by just +0.041 across all trained methods, nowhere near the oracle (0.999). Abstention gets worse for offline DPO (−0.092) and iterative DPO (−0.106), with GRPO trending the same way (−0.066, CI crosses zero). That drop is concentrated on facts claimed only by the unreliable source: correct "unknown" replies fall from 0.66–0.69 under the concise prompt to 0.51–0.53 after training, with 80–86% of errors repeating the discredited claim, while unstated-fact abstention stays unchanged (0.862).

Trained models did not learn to write shorter notes. GRPO emits about 238 raw tokens per session, nearly identical to the untrained model at 240, so the cutoff still chops off a third of its output. What changed is ordering: 89–96% of the correct values GRPO writes appear before token 160, up from 88% for the concise prompt and 80% untrained.

## Effect of the memory limit (budget sweep)

Next, we evaluated the trained models without retraining at 512 and 1,024 tokens (Fig. 4), plus a broader sweep from 80 to 1,280 tokens. Given more room, the base untrained model gains roughly 0.07 EM (reaching 0.438–0.440) and catches up to GRPO. At 512 and 1,024 tokens, GRPO no longer beats the untrained model significantly under either Qwen3-4B or Phi-3.5-mini. Against the concise prompt, GRPO keeps a smaller lead across all budgets under Qwen3-4B (+0.059 at 80 tokens down to +0.028 at 1,280) and up to 512 tokens under Phi-3.5, simply because that prompt asks the model to stay brief.

Wider budgets also exposed a repetition bug in plain GRPO. At 320 tokens, two of its three seeds duplicate 45–59% of their lines; at 1,024 tokens, duplicates hit 66–80% (the third seed stays at 7.5%). Those loops went unnoticed at 160 tokens because the cutoff stripped them off. At 1,024 tokens they drag GRPO's density down to 0.85 correct values per 100 stored tokens, compared to 2.0–2.1 for DPO.

## Self-answer reward comparison

We also tested whether a separate 4B QA model is needed during training by running GRPO with the manager's own fixed 1.7B base model as the QA model, closer to Supersede [@supersede]. Over three seeds, separate-QA GRPO and self-answer GRPO do not differ significantly under Qwen3-4B (+0.016 [−0.027, +0.068]) or Qwen3-1.7B (+0.010 [−0.025, +0.050]), largely because one self-answer seed fell to 0.362. Self-answer GRPO never beats the concise prompt under any QA model, and under Qwen3-4B it is not significantly above the untrained baseline (+0.050 [−0.005, +0.095]).
