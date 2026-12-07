# Main Results

## Overall accuracy and category breakdown

On the 300 fresh episodes at 160 tokens, GRPO reaches 0.434 EM, +0.052 above `fit_terse` at 0.383 (Figure 2, Table II). Offline DPO reaches 0.421 (+0.038) and iterative DPO reaches 0.416 (+0.033). All three beat the brevity prompt. RFT stays at 0.372, slightly below `fit_terse`. GRPO has the top average, but its gap over offline DPO (+0.014) is not significant under Qwen3-4B or under Llama-3.1-8B (Table V).

The extraction pipelines show how hard the 160-token cap is (Table II). Without a between-session limit, a 32B pipeline reaches 0.768 by storing every extracted claim until the episode ends. Once we enforce the same 160-token cap between sessions, a 1.7B pipeline drops to 0.24–0.33, well below every trained model. A 32B pipeline that keeps dates and sources also runs out of room and drops to 0.347, below GRPO and even below prompted 1.7B. Only a 32B pipeline that strips dates and sources down to plain sentences stays ahead of GRPO (0.502), and it pays for that with higher staleness (0.43 vs. 0.34–0.38 for GRPO).

Per-category scores show where the gain actually lives (Figure 3, Table II). Almost all of GRPO's lift is on stable facts, which jump +0.232 over `fit_terse` to 0.917. Stable facts are also the only category where GRPO separates reliably from DPO and iterative DPO. Conflict accuracy rises by just +0.041 across all trained methods, nowhere near the oracle (0.999). Abstention gets worse for DPO (−0.092) and iterative DPO (−0.106), and GRPO trends the same way (−0.066, CI crosses zero). That drop is concentrated on facts claimed only by the unreliable source: correct "unknown" replies fall from 0.66–0.69 under `fit_terse` to 0.51–0.53 after training, with 80–86% of errors repeating the discredited claim. Unstated-fact abstention stays unchanged for GRPO (0.862).

Trained models did not learn to write shorter notes. GRPO emits about 238 raw tokens per session, nearly identical to the untrained model at 240, so the 160-token cutoff still chops off a third of its output. What changed is ordering: 89–96% of the correct values GRPO writes appear before token 160, up from 88% for `fit_terse` and 80% untrained.

## Effect of the 160-token limit (budget sweep)

Next, we evaluated the 160-token models without retraining at 512 and 1,024 tokens (Figure 4), plus a broader sweep from 80 to 1,280 tokens. Given more room, the base untrained model gains roughly 7 points (reaching 0.438–0.440) and catches up to GRPO. At 512 and 1,024 tokens, GRPO no longer beats the untrained model significantly under either Qwen3-4B or Phi-3.5-mini. Against `fit_terse`, GRPO keeps a smaller lead across all budgets under Qwen3-4B (+0.059 at 80 tokens down to +0.028 at 1,280) and up to 512 tokens under Phi-3.5, simply because `fit_terse` was prompted to stay brief.

Wider budgets also exposed a repetition bug in plain GRPO. At 320 tokens, two of its three seeds duplicate 45–59% of their lines; at 1,024 tokens, duplicates hit 66–80% (the third seed stays at 7.5%). Those loops went unnoticed at 160 tokens because the cutoff stripped them off. At 1,024 tokens they drag GRPO's density down to 0.85 correct values per 100 stored tokens, compared to 2.0–2.1 for DPO.

## Self-answer reward comparison

We also tested whether a separate 4B QA model is needed during training by running GRPO with the manager's own fixed 1.7B base model as the QA model, closer to Supersede [@supersede]. Over three seeds, separate-QA GRPO and self-answer GRPO do not differ significantly under Qwen3-4B (+0.016 [−0.027, +0.068]) or Qwen3-1.7B (+0.010 [−0.025, +0.050]), largely because one self-answer seed fell to 0.362. Self-answer GRPO never beats `fit_terse` under any QA model, and under Qwen3-4B it is not significantly above the untrained baseline (+0.050 [−0.005, +0.095]).
