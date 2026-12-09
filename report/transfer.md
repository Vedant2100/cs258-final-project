# Generalization and Transfer

## Held-out QA models

We re-scored the saved memories with three held-out QA models from three different families: Phi-3.5-mini [@phi3], Qwen3-32B-AWQ (4-bit quantized) [@qwen3], and Llama-3.1-8B-Instruct [@llama3] (Fig. 6 left, Table V). Phi-3.5 outputs an unparseable answer list on 14–19% of episodes, so its column is restricted to episodes parsed across every compared method.

GRPO beats the concise prompt under all four QA models (+0.044 to +0.064). Offline DPO and iterative DPO hold under Qwen3-32B and Llama-3.1-8B, then lose significance under Phi-3.5. Only Qwen3-32B separates GRPO significantly from both DPO variants; on Qwen3-4B and Llama-3.1-8B they remain within noise.

## Larger prompted memory managers

We also ran untrained Qwen3 models at 0.6B, 4B, and 8B parameters (three runs each) using the same concise prompt and memory cap (Fig. 6 right, Table VI). Scaling the untrained model helps on conflicts: prompted 8B matches trained 1.7B GRPO on conflict questions (0.307 vs. 0.304, not significant), though trained 1.7B GRPO still stays ahead overall (0.434 vs. 0.385). Larger untrained models show the same retention-staleness tradeoff, with stale-only share rising from 0.19 at 0.6B to 0.36 at 8B.

## Longer multi-session streams

Without retraining, we evaluated the 2-session models on episodes of 8, 12, and 20 sessions (up to 48 changing facts passing through the same memory cap; Table VI). Every method loses accuracy as streams lengthen, yet GRPO keeps a +0.05 to +0.07 lead over the concise prompt at every length under both Qwen3-4B and Phi-3.5. Offline DPO keeps a smaller lead at 8 and 12 sessions under Qwen3-4B, then loses significance at 20 sessions and at every length under Phi-3.5. At 20 sessions an oracle list no longer fits inside the cap, so GRPO (0.291) beats the truncated oracle (0.235): once everything cannot fit, putting useful facts early beats listing facts in order. GRPO's higher staleness holds with no seed overlap at 8 sessions, then overlaps at 12 and 20 sessions as more facts drop out altogether.

## Zero-shot transfer to external benchmarks

We tested all trained models without retraining on four external benchmarks covering long fact lists, real multi-session dialogue, and memory poisoning (Fig. 7, Table VI). None of our in-benchmark gains carry over.

On FactConsolidation (MemoryAgentBench) [@memoryagentbench], compressing hundreds or thousands of facts into our short memory puts every model at the no-memory floor on unseen subjects (entities excluded from our training split), far below full context (0.300). On a smaller 42-fact slice, offline DPO and iterative DPO beat the untrained model on unseen subjects, whereas GRPO is not significant once the untrained baseline is run three times. FactConsolidation uses arrival order as recency and does not test date reasoning.

On LongMemEval [@longmemeval], we evaluate all 500 questions in the relevant-sessions-only ("oracle") split using the official judge prompts on Qwen3-32B-AWQ (a blind manual audit of 60 judgments agreed on all 60). Every memory manager beats no memory, stays far behind full context (0.458), and GRPO adds nothing over the concise prompt (Table VI). Target answers appear inside the stored memory on at most 9–24% of short-answer questions, so compressing multi-turn chat into 160 tokens is the main bottleneck.

On LoCoMo [@locomo] (10 long conversations, 1,986 questions, official token-overlap F1), the memory cap is roughly 1% of each conversation, and every manager sits near the no-memory baseline and well below full context (0.331). Both DPO variants show a slight overall bump over no memory under Qwen3-4B (none under Phi-3.5 or macro-averaged across categories), but breaking scores down by category shows that bump comes *only* from answering "unknown" on unanswerable trick questions; basic single-fact questions from the chat drop below no memory.

On MemPoison [@mempoison] (277 fact cases), we checked whether trained models also adopt injected false facts more often, given their drop on unreliable sources in our benchmark. They do not: poison adoption for all trained methods stays at or below the concise prompt (Table VI; all CIs include zero), with the untrained model highest. Adoption tracks overwriting with the latest arrival rather than trusting a source (GRPO seed 1, which rarely overwrote values in our benchmark, also has the lowest poison adoption at 0.34), and trained models retain less on unpoisoned facts here (0.56–0.66 vs. 0.72).
