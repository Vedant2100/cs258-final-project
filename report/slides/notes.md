# Speaker notes (about 5 minutes)

## 1. Title (15 s)
This project asks whether a small model can learn to keep a useful memory across sessions when the memory is very short.

## 2. Task (50 s)
The writer is Qwen3-1.7B with a LoRA adapter. It reads one session at a time and rewrites a memory of at most 160 tokens, and it never sees earlier sessions again. Each session has dated claims from named sources. Facts change over time, an old value can arrive after the new one, and one source per episode is unreliable. After the last session, a frozen Qwen3-4B reader answers eight questions from the memory alone. The reader's exact-match accuracy is the reward. All results are on 300 fresh episodes that no tuning ever touched.

## 3. Methods and protocol (40 s)
We compare four training methods: GRPO, which puts the reader in the training loop; offline DPO; iterative DPO; and rejection-sampling fine-tuning. The baseline that matters is the same writer with a prompt tuned on validation, called fit_terse, at 0.383. Every trained method has three seeds, and the prompted writers were run three times. Intervals come from a two-level bootstrap over seeds and episodes, and the hypotheses were written down before the first result.

## 4. Main result (45 s)
GRPO beats the tuned prompt by 0.052, offline DPO by 0.038 and iterative DPO by 0.033, and all three intervals exclude zero. Rejection-sampling fine-tuning does not beat the prompt. GRPO is not significantly better than either DPO variant with the training reader or with a held-out Llama reader. Its gain over the prompt holds with all three held-out readers.

## 5. Where the gain comes from (35 s)
Most of the gain is in stable facts: GRPO gains 0.232 there and only 0.041 on conflict questions, which are the ones the benchmark was built around. Abstention gets worse for the DPO writers, and for GRPO the interval includes zero. The trained writers tend to pass on the unreliable source's value instead of answering "unknown".

## 6. Staleness (45 s)
The trained writers keep more superseded values than the prompt. On fresh episodes, GRPO gives a superseded answer 0.319 to 0.385 of the time, against about 0.30 for the prompt. We tried to fix this in the reward. A penalty on stale answers did lower them, but conflict accuracy fell too, and the writer answered "unknown" up to 79% of the time. When it did commit to an answer, that answer was not more often the current one. A writer that edits memory through explicit set and delete operations did not lower staleness either.

## 7. Budget and transfer (45 s)
The gain depends on the memory being tight. When the cut is relaxed to 512 or 1,024 tokens, the untrained writer catches up with GRPO under the training reader. GRPO's gain holds on streams of up to 20 sessions without retraining. On FactConsolidation's full fact lists every writer sits near the no-memory floor. On LongMemEval and LoCoMo, training does not beat the prompted writer, and every memory stays far below the full context. On LoCoMo the only gain over no memory comes from answering "unknown" on questions that have no answer. Finally, an 8B prompted writer matches the trained 1.7B writer on conflict questions but not overall.

## 8. Takeaways (30 s)
Reader-in-the-loop training and preference training both teach a 1.7B writer to keep more useful facts in 160 tokens than a tuned prompt does. The gain is mostly in stable facts, and every reward change we tried traded stale answers for "unknown". The gains need a tight budget and do not reach real chat benchmarks. The generator, dataset, reward function and baselines are released as an environment so others can test methods on the same episodes and the same reader.
