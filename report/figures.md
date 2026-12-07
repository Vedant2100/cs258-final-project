# Figures

**Figure 1** (`figures/main_em.png`). Left: overall exact match on 300 fresh test episodes with the frozen Qwen3-4B QA model (bars show 3-seed means for trained models and 3-run means for prompted baselines and the 32B pipeline with no memory limit; dots show individual seeds or runs; oracle and no memory are single runs). Right: difference from the length-tuned prompt (`fit_terse`, 0.383) with two-level 95% bootstrap confidence intervals.

**Figure 2** (`figures/per_category.png`). Exact match by question category on the 300 fresh episodes (Qwen3-4B QA model; 3-seed means for trained models, 3-run means for prompted baselines). Each episode contains five conflict questions and one each of stable, multi-hop, and abstain.

**Figure 3** (`figures/stale_split.png`). Staleness on the validation split (1,500 conflict facts per method): share of conflict facts stored in a stale-only state, share of answers naming a superseded value, and share of late-arriving stale events that overwrite a stored current value. Dots denote seeds, black ticks 3-seed means, and lines seed ranges.

**Figure 4** (`figures/budget_sweep.png`). Fresh-split exact match (Qwen3-4B QA model) when memory truncation is relaxed from 160 to 512 or 1,024 tokens without retraining the 160-token models. Lines show 3-seed or 3-run means; dots show individual seeds or runs.

**Figure 5** (`figures/grpo_health.png`). Training diagnostics for plain GRPO (solid) and stale-penalised GRPO at λ = 1.0 (dashed), three seeds each (15-step moving average): within-group reward spread, raw output length, truncation rate, discarded token share, zero-advantage group share, and penalised-question rate.
