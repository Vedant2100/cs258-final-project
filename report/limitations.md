# Limitations

- **Single trained model size and budget.** All trained models are Qwen3-1.7B with LoRA trained at 160 tokens; larger prompted models up to 8B were evaluated only without training, and the edge over the untrained model vanishes once the 160-token limit is relaxed.
- **Synthetic training format.** Models trained on paraphrased fact statements do not transfer zero-shot to real multi-session dialogue (LongMemEval, LoCoMo) or long fact lists (FactConsolidation).
- **Non-memory-matched ceiling.** The unbounded 32B pipeline (0.768) stores every extracted claim until the episode ends, making the oracle-to-pipeline headroom conservative; when restricted to 160 tokens between sessions, whether 32B beats GRPO depends on whether dates and sources are retained in memory (0.347 vs. 0.502).
- **Single generator seed and partial entity overlap.** Each split uses one generator seed and Qwen3-4B paraphrasing (shared across all methods). FactConsolidation subjects were excluded from target facts, but 81 of 160 still appear as multi-hop bridge entities; we therefore lead with the unseen-subject slice.
- **Un-swept extensions and coupled stream scaling.** Reward variants and the operations manager reused GRPO's free-form learning rate rather than running separate sweeps, and longer streams scale fact count alongside session count.
