# Generalization and Transfer

## Held-out QA models

We re-scored the saved memories with three held-out QA models from three different families: Phi-3.5-mini [@phi3], Qwen3-32B-AWQ (4-bit quantized) [@qwen3], and Llama-3.1-8B-Instruct [@llama3] (Fig. 7 left, Table V). Phi-3.5 outputs an unparseable answer list on 14–19% of episodes, so its column is restricted to episodes parsed across every compared method.

GRPO beats the concise prompt under all four QA models (+0.044 to +0.064). Offline DPO and iterative DPO hold under Qwen3-32B and Llama-3.1-8B, then lose significance under Phi-3.5. Only Qwen3-32B separates GRPO significantly from both DPO variants; on Qwen3-4B and Llama-3.1-8B they remain within noise.

## Larger prompted memory managers

We also ran untrained Qwen3 models at 0.6B, 4B, and 8B parameters (three runs each) using the same concise prompt and memory cap (Fig. 7 right, Table VI). Scaling the untrained model helps on conflicts: prompted 8B reaches 0.307 on conflict questions, matching trained 1.7B GRPO at 0.304 (+0.003, not significant). Overall, trained 1.7B GRPO still stays 0.049 EM ahead of prompted 8B (0.434 vs. 0.385). Larger untrained models show the same retention-staleness tradeoff, with stale-only share rising from 0.19 at 0.6B to 0.36 at 8B.

## Longer multi-session streams

Without retraining, we evaluated the 2-session models on episodes of 8, 12, and 20 sessions. Longer streams also introduce more changing facts, up to 48 in a 20-session episode, all passing through the same memory cap (Table VI). Every method loses accuracy as streams lengthen. Even so, GRPO keeps its lead over the concise prompt at every length under both Qwen3-4B (+0.061, +0.060, +0.065) and Phi-3.5 (+0.056, +0.052, +0.055). DPO keeps a smaller lead at 8 and 12 sessions under Qwen3-4B, then loses significance at 20 sessions and at every length under Phi-3.5. At 20 sessions an oracle list no longer fits inside the cap, so GRPO (0.291) beats the truncated oracle (0.235). Once everything cannot fit, putting useful facts early beats listing facts in order. GRPO's higher staleness holds with no seed overlap at 8 sessions (0.20–0.24 vs. 0.17–0.18), then overlaps at 12 and 20 sessions as more facts drop out altogether.

## Zero-shot transfer to external benchmarks

We tested all trained models without retraining on four external benchmarks covering long fact lists, real multi-session dialogue, and memory poisoning (Fig. 8, Table VI). None of our in-benchmark gains carry over.

On FactConsolidation (MemoryAgentBench) [@memoryagentbench], compressing the 6,000-token (455 facts) and 32,000-token (2,310 facts) lists into our short memory puts every model at the no-memory floor: 0.02–0.06 EM on unseen subjects (entities excluded from our training split), versus 0.300 with the full list in context. On a smaller 42-fact slice, offline DPO (+0.090) and iterative DPO (+0.119) beat the untrained model on unseen subjects, whereas GRPO (+0.076) is not significant once the untrained baseline is run three times. FactConsolidation uses arrival order as recency and does not test date reasoning.

On LongMemEval [@longmemeval], we evaluate all 500 questions in the relevant-sessions-only ("oracle") split using the official judge prompts on Qwen3-32B-AWQ. A blind manual check of 60 judgments agreed on all 60, including all 31 non-empty answers. Every memory manager beats no memory (0.122–0.145 vs. 0.060), stays far behind full context (0.458), and GRPO adds nothing over the concise prompt (+0.003). Target answers appear inside the stored memory on at most 9–24% of short-answer questions, so compressing multi-turn chat into 160 tokens is the main bottleneck.

On LoCoMo [@locomo] (10 long conversations, 1,986 questions, official token-overlap F1), the memory cap is roughly 1% of each conversation. Every manager sits near the no-memory baseline: 0.256–0.264 versus 0.236 with no memory and 0.331 with full context. DPO (+0.026) and iterative DPO (+0.028) show a slight overall bump over no memory under Qwen3-4B (none under Phi-3.5 or macro-averaged across categories). Checking by category shows that bump comes *only* from answering "unknown" on unanswerable trick questions; basic single-fact questions from the chat drop 0.047–0.065 *below* no memory.

On MemPoison [@mempoison] (277 fact cases), we checked whether trained models also adopt injected false facts more often, given their drop on unreliable sources in our benchmark. They do not. Poison adoption rate is 0.512 for GRPO, 0.590 for DPO, and 0.558 for iterative DPO, at or below the concise prompt (0.594; all CIs include zero), with the untrained model highest at 0.686. Adoption tracks overwriting with the latest arrival rather than trusting a source: GRPO seed 1, which rarely overwrote values in our benchmark, also has the lowest poison adoption (0.34). Trained models also retain less on unpoisoned facts here (0.56–0.66 vs. 0.72).
