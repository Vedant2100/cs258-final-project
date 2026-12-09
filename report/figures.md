# Figures

<!-- Note: caps.py reads Figure 1..5 below into \capone..\capfive, which appear as Figs. 2, (unused), 4, 3, and 8 in report/ieee/main.tex. -->

**Figure 1** (`figures/v12/main_em.pdf`). Left: overall exact match on 300 fresh episodes (Qwen3-4B QA model; dots show individual seeds or runs). Right: difference from the concise prompt (0.383) with two-level 95% bootstrap confidence intervals.

**Figure 2** (`figures/per_category.png`). Exact match by question category on the 300 fresh episodes (Qwen3-4B QA model).

**Figure 3** (`figures/v12/stale_split.pdf`). Validation staleness (1,500 conflict facts): stale-only share, outdated-answer share, and late-stale overwrite share. Dots denote seeds (single validation run for prompted baselines), ticks 3-seed means, and lines seed ranges.

**Figure 4** (`figures/v12/budget_sweep.pdf`). Fresh-split exact match (Qwen3-4B QA model) when raising the memory limit from 160 to 512 or 1,024 tokens without retraining.

**Figure 5** (`figures/v12/grpo_health.png`). Training diagnostics for plain GRPO (solid) and stale-penalized GRPO at λ = 1.0 (dashed), three seeds each (15-step moving average): batch reward spread, raw length, truncation rate, discarded share, tied zero-advantage groups, and penalized-question rate.
