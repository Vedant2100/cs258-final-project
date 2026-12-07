# Limitations

- **Model size and token budget.** Only Qwen3-1.7B was trained (with LoRA at a 160-token limit). Larger Qwen3 models up to 8B were tested with prompting only, and trained 1.7B models no longer beat the base untrained model once the 160-token limit is raised.
- **Synthetic statements.** Models trained on paraphrased fact statements do not transfer zero-shot to real multi-session dialogue (LongMemEval, LoCoMo) or long fact lists (FactConsolidation).
- **Unequal memory limits on the 32B pipeline.** The 32B pipeline with no between-session limit (0.768) keeps every extracted claim until the episode ends, which makes its 0.768 score an upper-bound comparison rather than a fair 160-token rival. When held to 160 tokens between sessions, whether 32B beats GRPO depends on whether dates and sources stay in memory (0.347 vs. 0.502).
- **Dataset generation and entity overlap.** Each split was generated once using Qwen3-4B paraphrasing (shared across all methods). On FactConsolidation, target subjects were excluded from training, though 81 of the 160 test subjects still appear as intermediate entities in two-step questions, so we report scores on the subset of unseen subjects.
- **Shared learning rate across variants.** The reward variants and the operations manager reused GRPO's free-text learning rate rather than running separate learning-rate sweeps.
- **Growing fact counts on longer streams.** In the 8-, 12-, and 20-session tests, longer episodes add more changing facts as session count grows, rather than holding the number of facts fixed while adding only updates.
