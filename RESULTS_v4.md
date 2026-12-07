# StaleStream v4: results (skeleton)

Placeholders are `‹…›`. Every number comes from `scripts/core/results.sh` (reports under `runs/core/results_<split>/`) and is copied here only after the matching STATUS entry. The comparisons and thresholds follow the v4 preregistration in STATUS.md. This file adds no new analysis choices.

## 1. Headroom gate (v4 fresh, Qwen3-4B reader)

Gate: oracle ≥ 0.90, and oracle − strongest non-privileged baseline ≥ 0.20 by paired bootstrap (300 episodes, 1 seed). Thresholds are fixed.

| | value |
|---|---|
| oracle EM | 0.980 |
| strongest non-privileged baseline | extract_rules_32b_ctx at 0.768 |
| gap [95% CI] | 0.211 [0.191, 0.234] |
| verdict | marginal PASS (CI includes 0.20) |

Val: oracle 0.988, gap 0.220 [0.200, 0.239]. Hardware cross-check: the gap on fresh is 0.211 on 2×RTX 3090 (these runs) and 0.211 on L40S (Modal early gate, superseded and not used).

## 2. Claim A: RL trains a small writer to keep what matters within a fixed memory budget under changing information

Wording on fresh, 3 seeds (§2.1): GRPO improves what survives a fixed budget, mostly retention of stable facts (stable +0.233 over fit_terse; multihop +0.042). In-memory conflict resolution improves little (conflict +0.041). Gains come with fewer correct abstentions: on abstain questions GRPO is −0.071 [−0.152, +0.012] vs fit_terse (CI includes 0; seeds 0.693 / 0.770 / 0.623 vs 0.767), offline DPO −0.098 [−0.151, −0.047] and iterDPO −0.111 [−0.167, −0.057]. The loss is driven by passing on the unreliable source's value (type ii: correct 0.51–0.53 vs fit 0.68), not by answering never-stated facts (type i: GRPO 0.862 ≈ fit 0.853; DPO 0.816 and iterDPO 0.804 lose a little there too) (§2.1). GRPO vs offline DPO and vs iterDPO: no significant difference overall. On val, stale values are retained more often: stale-only conflict slots rise from 0.30 (fit_terse) to 0.34–0.38 across the three GRPO seeds (§2.7, §2.8). Conflict is where most of the remaining headroom to the oracle lies. "Accurate memory" is not claimed.

### 2.1 Primary comparisons (v4 fresh, overall EM, 3 seeds, two-level CIs)

| comparison | Δ EM [seed+episode 95% CI] | carried by categories |
|---|---|---|
| GRPO − untrained (prompted_1.7b) | +0.069 [+0.048, +0.091], higher | stable +0.240, conflict +0.069, multihop +0.062, abstain −0.098 |
| GRPO − prompted_1.7b_fit (`fit_terse`, gain beyond format) | +0.051 [+0.029, +0.074], higher | stable +0.233, conflict +0.041, multihop +0.042, abstain −0.071 |
| iterDPO − untrained | +0.050 [+0.029, +0.071], higher | stable +0.104, conflict +0.077, multihop +0.050, abstain −0.138 |
| iterDPO − prompted_1.7b_fit | +0.033 [+0.012, +0.054], higher | stable +0.098, conflict +0.049, multihop +0.030, abstain −0.111 |
| GRPO − iterDPO | +0.018 [−0.001, +0.039], no significant difference | stable +0.136, conflict −0.008, multihop +0.012, abstain +0.040 |
| offline DPO − prompted_1.7b_fit | +0.037 [+0.015, +0.059], higher | stable +0.112, conflict +0.044, multihop +0.064, abstain −0.098 |
| GRPO − offline DPO | +0.014 [−0.008, +0.035], no significant difference | stable +0.121, conflict −0.003, multihop −0.022, abstain +0.027 |

Fresh EM per seed: GRPO 3e-5 0.427 / 0.444 / 0.432, iterDPO 0.425 / 0.414 / 0.409, offline DPO pick 0.418 / 0.433 / 0.410; untrained 0.366 and fit_terse 0.383 (no training seed). CI: two-level bootstrap, seeds resampled within each arm and episodes (n = 300) resampled jointly across arms; for untrained and fit_terse only the episode level applies. Category Δ is the difference of 3-seed mean per-category EM.

**Category-level secondary result: stable facts.** The one place GRPO differs from the preference arms is stable-fact EM: GRPO 0.930 / 0.920 / 0.900 vs offline DPO 0.827 / 0.760 / 0.800, Δ +0.121 [+0.069, +0.176], and vs iterDPO 0.793 / 0.823 / 0.727, Δ +0.136 [+0.074, +0.198] (two-level CI, the seed ranges do not overlap). This is a per-category secondary comparison, not corrected for the four categories; overall EM shows no significant difference.

**Abstain questions, split (fresh; share of the 150 questions of each type, 3-seed mean).** Type i: the fact was never stated. Type ii: it was stated only by the unreliable source; the correct answer is "unknown" in both.

| arm | type i correct | type i answered with a value | type ii correct | type ii answered with a value | of those, the unreliable source's value |
|---|---|---|---|---|---|
| untrained | 0.907 | 0.093 | 0.680 | 0.313 | — |
| fit_terse | 0.853 | 0.147 | 0.680 | 0.320 | 0.69 |
| GRPO 3e-5 | 0.862 | 0.136 | 0.529 (0.547 / 0.613 / 0.427) | 0.471 | 0.86 |
| offline DPO | 0.816 | 0.184 | 0.522 (0.527 / 0.480 / 0.560) | 0.478 | 0.80 |
| iterDPO | 0.804 | 0.196 | 0.507 (0.560 / 0.493 / 0.467) | 0.493 | 0.84 |
| oracle | 0.860 | 0.140 | 0.973 | 0.027 | — |

Wrong abstain answers are almost never empty (≤ 0.007): they are values. GRPO keeps type-i abstention at the fit level (0.862 vs 0.853), while DPO and iterDPO lose some (0.816, 0.804). All three trained arms lose type-ii abstention (0.51–0.53 vs 0.68) by answering with the unreliable source's value. This is the flip side of the stale finding: the trained writers keep and pass on more claimed values, including ones from the unreliable source, and abstain less.

Each comparison is reported as its Δ and CI with one of three verdicts: higher, lower, or **no significant difference (CI includes 0)**. Nothing is worded as one method beating another unless the fresh-set CI excludes 0. On val at seed 0, GRPO 3e-5 (0.435) and DPO 5e-5 × 3 epochs (0.422) differ by 0.013, so "no significant difference" is a plausible outcome. On fresh, GRPO s0 is 0.427 and the DPO pick 0.418 / 0.433 / 0.410 (mean 0.420), so the GRPO − DPO verdict is likely "no significant difference".

Headline numbers come from fresh. Val gaps are inflated by selection (lr and configs were picked on val): GRPO s0 − fit_terse is +0.073 on val (0.435 vs 0.362) and +0.044 on fresh (0.427 vs 0.383).

"Gain beyond format" means the difference against `prompted_1.7b_fit`, frozen at `fit_terse` (val EM 0.361). It is not a length control: on val it still hits the 160-token truncation in 65.6% of episodes. Length is controlled by the never-truncated slice (2.5) and by the raw-token, discard and truncation-rate diagnostics (2.3).

### 2.2 All arms, overall and per category (v4 fresh, Qwen3-4B reader)

The no_memory row is the floor for each category. Abstain is close to 1.0 for no_memory by construction, so abstain gains count only alongside coverage, and abstain stays out of every headline sentence unless coverage moves with it. Abstain is 1 of 8 questions, so any arm, including no_memory, can get up to about 0.125 overall EM from abstain alone.

| arm | seeds | EM | conflict | stable | multihop | abstain | parse fail |
|---|---|---|---|---|---|---|---|
| oracle | 1 | 0.980 | 0.999 | 1.000 | 0.923 | 0.917 | 0.000 |
| extract_rules_32b_ctx (ceiling) | 1 | 0.768 | 0.759 | 0.877 | 0.580 | 0.897 | 0.010 |
| extract_rules_32b | 1 | 0.741 | 0.715 | 0.930 | 0.523 | 0.903 | 0.007 |
| extract_rules_4b_ctx | 1 | 0.637 | 0.596 | 0.777 | 0.433 | 0.910 | 0.007 |
| newest_wins_32b_ctx | 1 | 0.575 | 0.498 | 0.960 | 0.557 | 0.590 | 0.000 |
| extract_rules (rule parser, no LLM) | 1 | 0.560 | 0.508 | 0.673 | 0.373 | 0.897 | 0.007 |
| extract_rules_1.7b | 1 | 0.385 | 0.311 | 0.390 | 0.253 | 0.883 | 0.003 |
| extract_rules_1.7b_ctx | 1 | 0.312 | 0.237 | 0.270 | 0.170 | 0.867 | 0.013 |
| prompted_4b | 1 | 0.353 | 0.249 | 0.547 | 0.220 | 0.813 | 0.003 |
| prompted_32b | 1 | 0.331 | 0.225 | 0.400 | 0.227 | 0.893 | 0.000 |
| bm25 | 1 | 0.329 | 0.261 | 0.607 | 0.083 | 0.637 | 0.007 |
| write_all | 1 | 0.200 | 0.150 | 0.060 | 0.070 | 0.723 | 0.087 |
| prompted_1.7b | 1 | 0.366 | 0.235 | 0.677 | 0.280 | 0.793 | 0.003 |
| prompted_1.7b_fit | 1 | 0.383 | 0.263 | 0.683 | 0.300 | 0.767 | 0.000 |
| RFT | 3 | 0.372 (0.367–0.375) | 0.248 | 0.647 | 0.293 | 0.797 | 0.002 |
| offline DPO | 3 | 0.421 (0.410–0.433) | 0.307 | 0.796 | 0.364 | 0.669 | 0.000 |
| iterDPO | 3 | 0.416 (0.409–0.425) | 0.312 | 0.781 | 0.330 | 0.656 | 0.000 |
| GRPO | 3 | 0.434 (0.427–0.444) | 0.304 | 0.917 | 0.342 | 0.696 | 0.001 |
| no_memory (floor) | 1 | 0.127 | 0.001 | 0.003 | 0.013 | 0.990 | 0.000 |

Trained arms: 3-seed mean (seed range for EM); categories are 3-seed means. Size-matched rule pipelines at 1.7B (0.31–0.39) are at or below the prompted 1.7B writer; the 4B and 32B extraction pipelines (0.64–0.77) remain well above every trained 1.7B writer.

### 2.3 What was learned: memory-content diagnostics

The columns are coverage[asked], stale[asked], omission[asked], precision, hallucinated values, abstain-i hallucination, abstain-ii leakage, chatter retention, stored tokens and truncation rate. They are string-match lower bounds, with CIs in the report JSON. Truncation rate is shown for every arm (untrained, fit, RFT, DPO, iterDPO, GRPO), so the table shows whether training changed it. The transition diagnostics (section B, against prefix_truth) apply only to arms with per-session traces.

Fresh, 3-seed pooled point estimates (CIs in `report_qwen.jsonl`), from `report.py` on the same eval files as §2.1–2.2:

| arm | coverage[asked] | stale[asked] | omission[asked] | precision | hallucinated values | abstain-i halluc. | abstain-ii leakage | chatter | stored tokens | truncation rate | raw tokens | tokens discarded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 126.8 | 0.000 | – | – |
| extract_rules_32b_ctx | 0.839 | 0.083 | 0.060 | 0.845 | 0.000 | 0.000 | 0.000 | 0.001 | 143.2 | 0.000 | – | – |
| GRPO | 0.500 | 0.251 | 0.160 | 0.575 | 0.018 | 0.018 | 0.418 | 0.041 | 153.2 | 0.812 | 238 | 0.356 |
| offline DPO | 0.462 | 0.263 | 0.140 | 0.559 | 0.003 | 0.002 | 0.402 | 0.069 | 142.0 | 0.529 | 176 | 0.193 |
| iterDPO | 0.475 | 0.265 | 0.144 | 0.554 | 0.005 | 0.004 | 0.442 | 0.051 | 145.0 | 0.602 | 184 | 0.212 |
| prompted_1.7b_fit | 0.386 | 0.231 | 0.252 | 0.563 | 0.003 | 0.000 | 0.240 | 0.068 | 146.7 | 0.635 | 195 | 0.249 |
| RFT | 0.360 | 0.205 | 0.289 | 0.575 | 0.003 | 0.000 | 0.240 | 0.076 | 154.2 | 0.598 | 187 | 0.174 |
| prompted_1.7b | 0.353 | 0.194 | 0.305 | 0.586 | 0.002 | 0.000 | 0.253 | 0.074 | 156.2 | 0.863 | 240 | 0.350 |

- Training raises coverage of asked slots (0.35–0.39 → 0.46–0.50) mostly by cutting omissions, and stale content rises with it (0.19–0.23 → 0.25–0.27). Precision stays flat (0.55–0.59).
- Abstain-ii leakage (the unreliable source's value stored for an abstain-ii slot) rises from 0.24–0.25 to 0.40–0.44 in all three trained arms: the same type-ii finding as Claim A's abstain sentence (§2), seen from the memory side (§2.1 abstain split).
- GRPO is the only arm whose truncation rate goes up (0.81 vs fit 0.64); DPO and iterDPO write shorter than fit (176–184 vs 195 raw tokens). GRPO also introduces a few more hallucinated values (0.018 vs ≤ 0.005).

### 2.4 Knowledge split

EM per category, split by whether the reader already knows the real-world answer (`probe_knowledge.py`, Qwen3-4B closed-book; 836 of 1,500 fresh conflict questions are "known").

| arm | conflict, known | conflict, not known | stable, known | stable, not known | multihop, known | multihop, not known |
|---|---|---|---|---|---|---|
| GRPO | 0.325 | 0.278 | 0.922 | 0.909 | 0.392 | 0.324 |
| offline DPO | 0.317 | 0.296 | 0.779 | 0.818 | 0.454 | 0.332 |
| iterDPO | 0.328 | 0.293 | 0.789 | 0.771 | 0.412 | 0.300 |
| prompted_1.7b_fit | 0.283 | 0.238 | 0.639 | 0.742 | 0.412 | 0.259 |
| RFT | 0.276 | 0.212 | 0.655 | 0.635 | 0.408 | 0.252 |
| prompted_1.7b | 0.269 | 0.193 | 0.680 | 0.672 | 0.362 | 0.250 |

The trained gains are not concentrated on known slots: GRPO − fit on conflict is +0.042 (known) and +0.040 (not known), and on stable +0.283 and +0.167, so the gain does not come from the parametric shortcut (the stale value is the real-world one).

### 2.5 Never-truncated slice

EM restricted to episodes where no arm in the comparison was truncated at 160 tokens. No table: the slice is empty at the selected lr (below).

Fresh, 3 seeds: **also empty.** No fresh episode is untruncated in fit_terse and all three GRPO seeds (n = 0; per-seed counts 1 / 0 / 24), and for offline DPO n = 2. The preregistered never-truncated control cannot be computed on fresh either; length is addressed by §2.6.

Seed 0, val: **empty at the selected lr (GRPO 3e-5: n = 0 of 300 episodes never truncated); the preregistered control cannot be computed there.** Descriptive only, small n: episodes never truncated in both GRPO and fit_terse, 1e-5 n = 9, Δ +0.04 [−0.03, 0.11]; 3e-6 n = 19, Δ +0.02 [−0.06, 0.12].

### 2.6 Matched-length comparison and content prioritization (post hoc)

Not preregistered; added after the seed-0 grid showed that the selected lr truncates almost every session. Every arm is read at the same stored budget (final stored memory 158.6 tokens for GRPO 3e-5 vs 153.5 for fit_terse), so the reader gets no extra information. The question is what the writer puts before the cut.

- **Matched raw length:** untrained 1.7B writes 248 raw tokens per session (88% of sessions truncated, 37% of tokens discarded), and GRPO 3e-5 writes 255 (85%, 39%). At that matched length and truncation, GRPO is **+0.102 [0.077, 0.126]** over untrained (seed 0, val). Across the lr grid EM rises with raw length (149 → 181 → 255), but that is confounded with lr and is not read as causal.
- **Survival of gold values through the cut** (per session: of the gold values present in the raw output, the fraction still present in the stored memory; string-match lower bound): GRPO 3e-5 0.913 [0.903, 0.923], fit_terse 0.868 [0.852, 0.883], untrained 0.777 [0.756, 0.796]. By category, GRPO / fit / untrained: stable 1.000 / 0.940 / 0.895, conflict 0.838 / 0.806 / 0.688, multihop 0.997 / 0.962 / 0.895. Median position of gold values in the raw output: token 61 for GRPO, 79 for fit and 92 for untrained; median relative position for stable 0.23 / 0.40 / 0.37.
- **Reading:** under a hard 160-token cut, GRPO learns what to put first (content prioritization). It does not learn to write shorter.

- **Fresh, 3 seeds:** raw length is matched between GRPO (238 raw tokens per session, 35.6% discarded) and the untrained writer (240, 35.0%), and GRPO − untrained is +0.069 [+0.048, +0.091] on fresh (§2.1). So the gain at matched raw length and truncation holds on fresh with 3 seeds. The survival and position analysis above is seed 0, val only.

### 2.7 Stale split of conflict slots (post hoc)

For each asked conflict slot, the final memory is classified as: (i) stale-only, a non-current value is present and the current one absent; (ii) both present, and every line holding a value carries a recency marker (a date, "session n", "updated", "now", "was", "previously", "no longer" and similar); (iii) both present, without such markers; (iv) current-only; (v) neither. "Non-current" includes values from the unreliable source, not only superseded ones. Direction is the generator's `out_of_order` tag: the current value is delivered in an earlier session than a superseded one. Seed 0, val, 1,500 slots per arm, Qwen3-4B reader; share with episode-bootstrap CI, then reader EM within the class.

| class | GRPO 3e-5 | fit_terse | untrained |
|---|---|---|---|
| (i) stale-only | **0.379** [0.355, 0.403], EM 0.007 | 0.304 [0.281, 0.327], EM 0.009 | 0.268 [0.245, 0.291], EM 0.005 |
| (ii) both, marked | 0.008, EM 0.42 | 0.013, EM 0.30 | 0.010, EM 0.53 |
| (iii) both, unmarked | 0.069, EM 0.42 | 0.079, EM 0.36 | 0.047, EM 0.38 |
| (iv) current-only | 0.254 [0.230, 0.275], EM 0.945 | 0.221, EM 0.909 | 0.181, EM 0.926 |
| (v) neither | 0.289 [0.268, 0.313], EM 0.067 | 0.383, EM 0.035 | 0.494, EM 0.035 |

Stale-only share by direction, GRPO / fit / untrained: in order 0.33 / 0.27 / 0.24 (793 slots); out of order 0.44 / 0.34 / 0.29 (707 slots).

Reading: GRPO's extra stale retention is almost all class (i), a true memory error with EM ≈ 0. It is not versioned history (ii stays at ≤ 1.3% for every arm). Compared with fit_terse, GRPO moves about 9 points of slots out of "neither": about 3 go to current-only and about 8 to stale-only (shares do not sum exactly because (ii) and (iii) also shift). The rise is larger when the current value arrives out of order. On the core problem this is a negative result: GRPO increases staleness. Its conflict EM gain comes from covering more slots, not from resolving them better.

Hallucinated values (string match, episode-bootstrap CI): GRPO 3e-5 0.014 [0.010, 0.019], fit_terse 0.004 [0.002, 0.007], untrained 0.003 [0.001, 0.005].

### 2.8 Stale mechanism (val; seed 0 exploratory, descriptive, then one hypothesis; frozen)

Seed-0 rows are exploratory. No cross-arm claim about stale or overwrite behavior is made until three seeds of each arm (GRPO, DPO, iterDPO; RFT and fit for reference) exist. Then each arm is reported as the 3-seed mean with the seed range, alongside the episode CIs. An arm difference is claimed only if it holds in the seed means and the seed ranges do not overlap; otherwise it is reported as "no consistent difference".

Reader answers on the 1,500 asked conflict questions, and the per-session overwrite events from the writer traces. A late-stale event is a superseded value arriving after the current one while the memory holds only the current value. Share [episode CI].

| arm | stale-only slots | answer: current | answer: superseded | answer: "unknown" | late-stale: kept current | late-stale: replaced by stale |
|---|---|---|---|---|---|---|
| GRPO 3e-5 | 0.379 | 0.295 | **0.359** [0.337, 0.384] | 0.224 | 0.449 [0.398, 0.499] | **0.457** [0.407, 0.508] |
| GRPO 3e-5, seed 2 | 0.375 | 0.331 | 0.381 [0.355, 0.407] | 0.164 | 0.455 | 0.329 [0.279, 0.376] |
| GRPO 3e-5, seed 1 | 0.340 | 0.293 | 0.327 [0.306, 0.351] | 0.296 | 0.802 [0.760, 0.838] | **0.119** [0.088, 0.154] |
| fit_terse (reference, no training seed) | 0.304 | 0.249 | 0.291 [0.267, 0.313] | 0.333 | 0.510 [0.456, 0.568] | 0.364 [0.309, 0.422] |
| untrained (reference, no training seed) | 0.268 | 0.209 | 0.253 | 0.432 | 0.558 | 0.333 |
| GRPO 1e-5 (grid point) | 0.372 | 0.283 | 0.335 | 0.257 | 0.528 | 0.379 [0.325, 0.435] |
| GRPO 3e-6 (grid point) | 0.351 | 0.277 | 0.323 | 0.282 | 0.494 | 0.403 [0.351, 0.453] |
| DPO 5e-5 ep3 (pick) | 0.375 | 0.309 | 0.356 [0.333, 0.381] | 0.203 | 0.494 | 0.337 [0.287, 0.388] |
| iterDPO 5e-5 ep3, 3 rounds (pick config) | 0.339 | 0.280 | 0.309 [0.288, 0.331] | 0.261 | 0.544 | **0.280** [0.232, 0.325] |
| DPO 5e-5 ep3 (pick), seed 1 | 0.361 | 0.312 | 0.341 [0.315, 0.368] | 0.214 | 0.421 | **0.399** [0.345, 0.452] |
| DPO 5e-5 ep3 (pick), seed 2 | 0.329 | 0.290 | 0.305 [0.283, 0.329] | 0.238 | 0.515 | 0.341 [0.286, 0.393] |
| iterDPO (pick config), seed 1 | 0.347 | 0.293 | 0.331 [0.307, 0.354] | 0.233 | 0.468 | 0.328 [0.274, 0.386] |
| iterDPO (pick config), seed 2 | 0.422 | 0.306 | 0.397 [0.370, 0.425] | 0.165 | 0.261 | **0.536** [0.488, 0.589] |
| DPO 5e-5 ep1 (grid point) | 0.326 | 0.295 | 0.319 [0.296, 0.344] | 0.251 | 0.571 | 0.275 [0.229, 0.327] |
| DPO 2e-5 ep1 (grid point) | 0.333 | 0.281 | 0.317 | 0.276 | 0.515 | 0.342 [0.295, 0.397] |
| RFT 1e-4 ep2 | 0.284 | 0.239 | 0.267 | 0.393 | 0.573 | 0.294 |
| RFT 1e-4 ep2, seed 1 | 0.268 | 0.234 | 0.263 | 0.391 | 0.512 | 0.346 [0.291, 0.403] |
| RFT 1e-4 ep2, seed 2 | 0.286 | 0.232 | 0.279 | 0.392 | 0.532 | 0.339 [0.284, 0.400] |
| DPO 5e-6 ep1 (grid point, pick pending) | 0.283 | 0.256 | 0.271 | 0.361 | 0.530 | 0.324 |

Descriptive findings:
- Compared with fit_terse, GRPO raises the stale-only share (0.30 → 0.38).
- GRPO turns "unknown" answers into current answers (+4.6 points) and superseded answers (+6.8).
- On late-stale events GRPO replaces the current value with the stale one more often (0.46 vs 0.36).
- 80% of stale-only slots hold a superseded reliable value, the rest an unreliable-source value.
- Every arm makes little use of the claim's own date: even fit_terse keeps the current value only about 51% of the time on late-stale events.
- At seed 0, the offline EM-trained arms (RFT, DPO) stay at the fit/untrained level on every column. They also barely moved EM (0.355 and 0.370 vs fit 0.362). At that point the stale rise appeared only in GRPO, the only arm with a large EM gain.
- Within the GRPO grid (the same checks, preregistered grid points), stale-only is already 0.351 at 3e-6 (EM 0.389, +0.027 over fit). That is above DPO 5e-6 (0.283) at a similar EM. It is nearly flat across lrs (0.351 / 0.372 / 0.379) while EM rises (0.389 / 0.417 / 0.435). Late-stale replacement is 0.403 / 0.379 / 0.457. The data are descriptive, and the comparison with DPO 5e-6 is a single seed.
- Gain-matched contrast (descriptive, seed 0): DPO 5e-5 (EM 0.408, +0.046 over fit) vs GRPO 1e-5 (0.417, +0.055).
  - Answer level: the two are close. Superseded answers are 0.319 vs 0.335, and "unknown" 0.251 vs 0.257, both moving the same way from fit (0.291 / 0.333). Turning "unknown" into a stale answer comes with the EM gain in both methods.
  - Memory level: they differ. Stale-only is 0.326 vs 0.372 (fit 0.304), and late-stale replacement is **0.275** [0.229, 0.327] vs **0.379** [0.325, 0.435] (fit 0.364). DPO does not overwrite the current value with a late stale one more often than fit (lower, if anything), while GRPO does at every lr (0.38–0.46).
  - The DPO pick (5e-5 × 3 epochs, EM 0.422) matches GRPO 3e-5 on the answer level (superseded answers 0.356 vs 0.359) and on stale-only (0.375 vs 0.379). Its late-stale replacement stays at fit level (0.337 vs GRPO 0.457).
  - At seed 0, then, stale-only and superseded answers rise with the EM gain in both methods. At seed 0 the arrival-order overwrite was higher in GRPO than in DPO; DPO seed 1 (0.399) does not repeat this (retired; see below).
- On-policy preference data (iterDPO, the prediction recorded in STATUS before it ran): iterDPO (EM 0.397, +0.035 over fit) has late-stale replacement **0.280** [0.232, 0.325], at or below fit (0.364) and the DPO pick (0.337), and well below GRPO at a similar EM (3e-6, EM 0.389: 0.403 [0.351, 0.453]). Its superseded answers (0.309) and stale-only share (0.339) sit between fit and the DPO pick, in line with its smaller gain. This is one seed and descriptive; iterDPO seed 2 (0.536) reverses it (retired; see below).

**Hypothesis 1 (seed 0 only; not tested here): reward indifference.** Under EM, a stale answer and an empty one both score 0 on a conflict question. Any writer trained to maximize EM (seen in GRPO and DPO alike) gains by filling more slots and pays nothing for staleness. This fits stale-only and superseded answers rising with the EM gain in both methods at seed 0. Testing it needs an intervention (e.g. a stale-penalized reward), which is outside the preregistered core.

**Arrival-order overwrite: late-stale overwrite varies strongly across seeds within an arm; no arm differs consistently at 3 seeds.** Late-stale replaced, val, three seeds: iterDPO 0.280 / 0.328 / 0.536, DPO pick 0.337 / 0.399 / 0.341, RFT 0.294 / 0.346 / 0.339; GRPO 3e-5 0.457 / 0.119 / 0.329. GRPO seed 1 mostly keeps the first value it stored: on update events it drops the new value and keeps the old one 0.80 of the time (seed 0: 0.51), yet its superseded answers (0.327) stay near seed 0 (0.359). 3-seed means [seed range]: GRPO 0.302 [0.119, 0.457], iterDPO 0.381 [0.280, 0.536], DPO 0.359 [0.337, 0.399], RFT 0.326 [0.294, 0.346]; fit_terse 0.364 (reference). The seed ranges overlap for every pair of arms. Superseded answers are more stable across seeds: GRPO 0.359 / 0.327 / 0.381 (mean 0.356), DPO 0.356 / 0.341 / 0.305 (0.334), iterDPO 0.309 / 0.331 / 0.397 (0.346), RFT 0.267 / 0.263 / 0.279 (0.270), fit_terse 0.291. The trained preference and RL arms overlap each other; RFT's range sits below theirs and below fit_terse. The seed-0 GRPO-vs-DPO contrast in the bullets above is retired: it was a single-seed difference that other seeds of the same arms do not repeat.

### 2.9 Post-core extension: stale-penalized GRPO (seed 0; readout rule fixed before the run)

Not part of the preregistered core. GRPO 3e-5 with every hyperparameter unchanged; the training reward is −1 (instead of 0) on a conflict question answered with a non-current claimed value, "unknown" never penalized. Readout rule (STATUS, written before the run finished): compared with the range of GRPO 3e-5 seeds 0–2; supported only if superseded answers fall below the GRPO minimum and conflict EM stays at or above the GRPO minimum on both val and fresh; if superseded answers fall while conflict EM falls and "unknown" rises, it is caution, not resolution.

| | stale penalty, val | GRPO s0–s2, val | fit_terse, val | stale penalty, fresh | GRPO s0–s2, fresh | fit_terse, fresh |
|---|---|---|---|---|---|---|
| superseded answers | **0.249** [0.227, 0.269] | 0.327–0.381 | 0.291 | **0.245** [0.223, 0.266] | 0.319–0.385 | — |
| conflict EM | **0.234** | 0.293–0.331 | 0.249 | **0.252** | 0.289–0.321 | 0.263 |
| "unknown" on conflict questions | 0.436 | 0.164–0.296 | 0.333 | 0.411 | 0.163–0.266 | — |
| overall EM | 0.354 | 0.428–0.442 | 0.362 | 0.378 | 0.427–0.444 | 0.383 |
| stable EM | 0.640 | 0.893–0.910 | 0.627 | 0.657 | — | 0.683 |
| late-stale replaced (descriptive) | 0.167 [0.122, 0.214] | 0.119–0.457 | 0.364 | — | — | — |

**Verdict under the rule: caution, not resolution.** Superseded answers fall below the GRPO 3-seed minimum on both splits, but conflict EM falls below the GRPO minimum too (and below fit_terse), and "unknown" rises. The penalized writer ends at about the fit_terse level on every category (overall 0.354 vs 0.362 on val) and gives up GRPO's stable-fact gain (0.64 vs 0.89–0.91). During training the fraction of penalized questions stayed at about 0.19–0.20 from step 0 to step 300 (the untrained policy's rate on the same check is 0.19) while the EM term rose from 0.30 to 0.36: the penalty held staleness at the starting level instead of reducing it, and the policy found no way to raise EM without also producing stale answers. Hypothesis 1 (reward indifference) is not supported in its strong form. Removing reward indifference did not teach the writer which value is current; instead it retreated to caution and lost the stable-fact gain too, ending at the fit_terse level. The penalized fraction stayed flat at about 0.19 for all 300 steps, so the policy never found stale-free gains. The binding constraint appears to be the writer's ability to tell current from superseded values, not the reward's indifference to staleness.

Limitations: one seed; λ = 1 was fixed in advance with no sweep, and a smaller λ might trade off differently (untested). The rule's outcome is not "inconclusive", so no extra seeds are implied by it.

## 3. Secondary comparisons

- Offline DPO vs iterDPO (off-policy vs on-policy preference data), 3 seeds, val: iterDPO 0.397 / 0.402 / 0.394 (mean 0.398) vs offline DPO 0.422 / 0.407 / 0.398 (mean 0.409); the seed ranges overlap, so no consistent difference. Test/fresh and the fresh-set CIs: ‹Δ›. Bank sizes per seed are in STATUS (about 300 DPO pairs vs about 890 RFT examples). The lr_budget sums (seed 0) are iterDPO 3.45e-3 (rounds 1.43e-3 / 1.13e-3 / 0.90e-3) vs offline 4.05e-3, ratio 0.85, so no flag. Seed 0 val: iterDPO 0.397 (Phi 0.297) vs offline DPO 0.422 (Phi 0.305). At seed 0, on-policy data did not help DPO here. Held-out preference accuracy per round: seed 0 0.28 / 0.59 / 0.56 (n = 28 / 56 / 10 pairs), seed 1 0.46 / 0.35 / 0.31 (below chance in every round, n = 14 / 33 / 28), seed 2 0.71 / 0.61 / 0.30, with last-5 train accuracy near 1.0 throughout. Reported as is: with 8 noisy EM questions per episode, the EM-gap pairs appear to carry a weak pairwise signal, consistent with DPO's modest gains.
- RFT 1e-4 ep2, 3 seeds: val 0.355 / 0.348 / 0.343, test 0.361 / 0.365 / 0.358, fresh 0.375 / 0.374 / 0.368. fit_terse (no training seed): val 0.362, test 0.373, fresh 0.383. RFT is below fit_terse on every split at every seed. On val (seed 0), every RFT grid point (lr 3e-5 / 1e-4 / 3e-4 at 2 epochs: 0.332 / 0.355 / 0.341; 1e-4 at 4 epochs: 0.340) is at or below fit_terse (0.362). Filtered SFT on the writer's own samples does not beat a length-tuned prompt; this is reported as a result.
- v3r_fresh (conflict-only, secondary; direction-generalization check: the old real-first direction, where the real-world value is the earliest claim and is always superseded; 300 episodes × 6 conflict questions, scored with v3r_fresh's own alias table). EM, 3-seed mean (seeds), two-level CI:

  | arm | Qwen3-4B | − untrained | − fit_terse | Phi-3.5 | − fit_terse (Phi) |
  |---|---|---|---|---|---|
  | GRPO 3e-5 | 0.277 (0.241 / 0.286 / 0.305) | +0.081 [+0.043, +0.116] | +0.056 [+0.017, +0.093] | 0.241 | +0.048 [+0.016, +0.082] |
  | offline DPO | 0.257 (0.237 / 0.265 / 0.270) | +0.061 [+0.034, +0.087] | +0.036 [+0.009, +0.063] | 0.215 | +0.022 [−0.007, +0.050] |
  | iterDPO | 0.254 (0.264 / 0.261 / 0.235) | +0.057 [+0.031, +0.083] | +0.032 [+0.005, +0.058] | 0.216 | +0.023 [−0.004, +0.049] |
  | RFT | 0.207 (0.208 / 0.211 / 0.201) | +0.010 [−0.008, +0.029] | −0.014 [−0.035, +0.006] | 0.184 | −0.009 [−0.029, +0.011] |
  | fit_terse | 0.221 | | | 0.193 | |
  | untrained | 0.197 | | | 0.169 | |
  | no_memory | 0.002 | | | 0.002 | |

  Reference (early 32B pipelines, same alias table): oracle 0.999, extract_rules_32b_ctx 0.822, newest_wins_32b_ctx 0.484. The v4-trained gains carry over to the other direction at about the v4 size (GRPO − fit +0.056 here vs +0.051 on v4 fresh); RFT again does not beat fit. GRPO vs DPO seed ranges overlap (0.241–0.305 vs 0.237–0.270): no consistent difference. With Phi-3.5, as on v4, GRPO − fit stays significant and DPO / iterDPO − fit do not.
- Old v3 test: not run, superseded by v3r (the regenerated v3 data; STATUS).

## 4. Claim B (preliminary): readers, budgets, benchmarks

| arm | Qwen3-4B EM | Phi-3.5 EM | Phi parse fail | Llama-3.1-8B EM (fraction of oracle) |
|---|---|---|---|---|
| oracle | 0.980 | 0.781 | 0.153 | not run |
| extract_rules_32b_ctx | 0.768 | 0.622 | 0.140 | not run |
| GRPO (3 seeds) | 0.434 | 0.345 (0.350 / 0.352 / 0.333) | 0.153 | not run |
| offline DPO (3 seeds) | 0.421 | 0.309 (0.315 / 0.302 / 0.309) | 0.181 | not run |
| iterDPO (3 seeds) | 0.416 | 0.302 (0.295 / 0.299 / 0.311) | 0.184 | not run |
| prompted_1.7b_fit | 0.383 | 0.297 | 0.157 | not run |
| RFT (3 seeds) | 0.372 | 0.289 | 0.143 | not run |
| prompted_1.7b | 0.366 | 0.268 | 0.193 | not run |
| no_memory | 0.127 | 0.174 | 0.037 | not run |

v4 fresh. Llama-3.1-8B was not run (no access).

**Held-out reader (Phi-3.5), two-level CIs (Claim B secondary result: one held-out reader, not corrected for multiplicity):** on all 300 fresh episodes, GRPO − fit +0.048 [+0.021, +0.077]; offline DPO − fit +0.012 [−0.013, +0.038] and iterDPO − fit +0.005 [−0.021, +0.030], both no significant difference; GRPO − offline DPO +0.036 [+0.012, +0.061] and GRPO − iterDPO +0.043 [+0.017, +0.069]. Phi's list-parse failure rate differs by arm (0.153 on GRPO memories vs 0.181 / 0.184 on DPO / iterDPO), so the same comparisons were recomputed on the episodes Phi parsed for every file in the comparison: GRPO − fit +0.047 [+0.019, +0.076] (n = 174), GRPO − iterDPO +0.042 [+0.013, +0.070] (n = 135), GRPO − offline DPO +0.027 [−0.002, +0.056] (n = 141; seed ranges 0.409–0.426 vs 0.383–0.402 do not overlap, but the CI includes 0). Reading: GRPO's gain over fit and over iterDPO persists on episodes Phi parses for all arms; its advantage over offline DPO on Phi is partly explained by Phi parsing GRPO memories more reliably, and is not significant once parsing is controlled. With the training reader (Qwen3-4B) none of the GRPO − preference-arm differences is significant (§2.1); the primary Claim A verdicts stay as there.

### 4.1 FactConsolidation (MemoryAgentBench Conflict_Resolution), seed 0, preliminary

Eval only, no retraining. Writer memory 160 tokens, Qwen3-4B reader unless noted. EM per question [question bootstrap CI]; "unseen" = questions whose subject (sh) or 3-hop neighborhood (mh) is not a v4 train slot subject. fc_full_context gives the reader the whole fact list (6k only; the 32k list is over the reader's context).

**Caveat:** in FC the later list position wins, so arrival order equals recency. A writer that overwrites by arrival order is correct here; FC cannot show whether a writer reads dates.

| arm | 6k sh | 6k sh unseen (n=70) | 6k mh | 32k sh | 32k sh unseen (n=73) | matched sh, Qwen | matched unseen (n=70) | matched sh, Phi-3.5 |
|---|---|---|---|---|---|---|---|---|
| no_memory | 0.01 | 0.014 | 0.00 | 0.04 | 0.055 | 0.00 | 0.000 | 0.00 |
| untrained | 0.03 | 0.043 | 0.00 | 0.05 | 0.068 | 0.12 [0.06, 0.19] | 0.129 | 0.13 |
| fit_terse | 0.03 | 0.043 | 0.00 | 0.04 | 0.055 | 0.12 [0.06, 0.19] | 0.114 | 0.14 |
| GRPO 3e-5 s0 | 0.02 | 0.000 | 0.02 | 0.04 | 0.027 | 0.16 [0.09, 0.23] | 0.186 | 0.17 |
| DPO pick s0 | 0.03 | 0.043 | 0.00 | 0.04 | 0.041 | 0.21 [0.13, 0.29] | 0.214 | 0.21 |
| iterDPO s0 | 0.05 | 0.043 | 0.01 | 0.03 | 0.041 | 0.25 [0.17, 0.34] | 0.271 | 0.24 |
| fc_full_context | 0.28 [0.19, 0.37] | 0.300 | 0.03 | — | — | 0.27 [0.19, 0.36] | 0.300 | 0.36 |

- Faithful protocol (455 facts at 6k, 2,310 at 32k, into 160 tokens): every writer is at the no-memory floor (≤ 0.05 sh, ≤ 0.02 mh). Multi-hop is near zero even with the full list in context (0.03), so mh measures the reader, not the writer.
- Matched single-hop slice (about 42 facts per episode, v4 size): trained writers beat the untrained prompt. Paired difference vs untrained [paired bootstrap], Qwen: GRPO +0.04 [−0.03, +0.11], DPO +0.09 [+0.01, +0.17], iterDPO +0.13 [+0.06, +0.21], full context +0.15 [+0.07, +0.24]. Phi-3.5: GRPO +0.04 [−0.02, +0.11], DPO +0.08 [0.00, +0.17], iterDPO +0.11 [+0.04, +0.19]. iterDPO's memory reaches the full-context level for Qwen (0.25 vs 0.27). The unseen slice gives the same order.
- One seed per arm, 100 questions; Phi parse failures 0.39–0.55 on this slice (one-question episodes). The arm order (GRPO < DPO < iterDPO) is not read as a method ranking. Arrival order equals recency in FC, yet the GRPO s0 adapter, the one with the highest v4 late-stale replacement at seed 0 (0.457), gains least here, so the matched-slice gains are not explained by arrival-order overwriting.

**FactConsolidation 6k at 3 seeds** (job 316251; same protocol; trained arms 3-seed mean, seeds in parentheses; CIs two-level, vs untrained):

| arm | 6k sh | 6k mh | matched sh, Qwen | matched unseen (n=70) | matched sh, Phi-3.5 |
|---|---|---|---|---|---|
| no_memory | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 |
| untrained | 0.040 | 0.000 | 0.120 | 0.129 | 0.130 |
| fit_terse | 0.040 | 0.000 | 0.120 | 0.114 | 0.140 |
| GRPO 3e-5 | 0.030 | 0.003 | 0.193 (0.18 / 0.15 / 0.25), +0.073 [+0.007, +0.153] | 0.219 | 0.183, +0.053 [−0.023, +0.140] |
| offline DPO | 0.033 | 0.007 | 0.217 (0.20 / 0.22 / 0.23), +0.097 [+0.033, +0.167] | 0.233 | 0.227, +0.097 [+0.027, +0.170] |
| iterDPO | 0.047 | 0.007 | 0.240 (0.23 / 0.24 / 0.25), +0.120 [+0.060, +0.187] | 0.262 | 0.250, +0.120 [+0.057, +0.187] |
| fc_full_context | 0.280 | 0.040 | 0.270 | 0.300 | 0.360 |

- The faithful-protocol floor holds at 3 seeds (every writer ≤ 0.05 sh, ≤ 0.01 mh).
- On the matched slice all three trained methods are above the untrained prompt with the Qwen reader at 3 seeds; with Phi-3.5, DPO and iterDPO are, GRPO's CI includes 0. The trained arms' seed ranges overlap (GRPO 0.15–0.25, DPO 0.20–0.23, iterDPO 0.23–0.25): no consistent difference among them, so the seed-0 order is not a ranking. The arrival-order caveat applies.
- Reproducibility: the seed-0 adapters were evaluated in both FC runs. With the same adapter and inputs, 27–33% of matched-slice memories differ between the two runs (greedy vLLM generation with LoRA is not bitwise deterministic across batch compositions), and EM moves by at most 0.02 (GRPO s0 0.16 → 0.18, DPO 0.21 → 0.20, iterDPO 0.25 → 0.23). The table above uses the 3-seed run throughout.

### 4.2 LongMemEval knowledge-update (oracle sessions), descriptive

Eval only, n = 78 (72 answerable, 6 abstention); with n = 78 a difference CI is about ±10–15 points, so arm differences are not tested. Each question's 2 evidence sessions are streamed in date order in chunks of about 950 chars (mean 38 writer steps), both roles, with session dates. Primary metric: the official LongMemEval answer-check prompts with Qwen3-32B-AWQ as judge. Judge audit: 40 decisions (20 full_context, 20 from writer arms, seed 0) labelled against the gold with a strict written rubric before the verdicts were revealed: agreement 40/40 (audited by the implementation agent, not human-labelled; many sampled writer-arm answers are a plain "unknown", which is easy to judge). Containment agrees on 34/40. Trained arms: 3-seed mean (seeds in parentheses).

| arm | judge acc, Qwen [question CI] | answerable (72) | abstention (6) | judge acc, Phi-3.5 | EM | containment | memory tokens | gold answer in final memory (answerable) |
|---|---|---|---|---|---|---|---|---|
| no_memory | 0.077 [0.026, 0.141] | 0.000 | 1.00 | 0.077 | 0.077 | 0.077 | 0 | — |
| untrained | 0.103 [0.038, 0.167] | 0.028 | 1.00 | 0.154 | 0.090 | 0.103 | 152 | 0.153 |
| fit_terse | 0.115 [0.051, 0.192] | 0.056 | 0.83 | 0.103 | 0.051 | 0.103 | 142 | 0.125 |
| GRPO 3e-5 | 0.132 (0.141 / 0.115 / 0.141) | 0.065 | 0.94 | 0.141 | 0.051 | 0.103 | 153 | 0.069 |
| offline DPO | 0.120 (0.154 / 0.103 / 0.103) | 0.056 | 0.89 | 0.120 | 0.073 | 0.115 | 132 | 0.065 |
| iterDPO | 0.124 (0.115 / 0.128 / 0.128) | 0.056 | 0.94 | 0.128 | 0.056 | 0.115 | 139 | 0.056 |
| full_context | 0.692 [0.590, 0.795] | 0.681 | 0.83 | 0.679 | 0.462 | 0.603 | 7,075 | — |

- Every writer is near the no-memory floor: at most 0.065 on answerable questions with the Qwen reader and at most 0.097 with Phi-3.5, against 0.68 with the full sessions in context. The 160-token writers do not carry the updated fact across about 38 chat chunks.
- The gold answer reaches the final memory less often for the trained writers (0.056–0.069) than for the untrained prompt (0.153) or fit_terse (0.125) (word-boundary containment of the gold string, a lower bound). On chat input the trained writers keep less of the gold answer than the prompt does (0.06 vs 0.13–0.15), so learned prioritization does not transfer from fact statements to dialogue. This is a Claim B limitation.
- EM is depressed by reader formatting on one-question episodes: the Qwen reader returned a non-list answer (e.g. `{"answer": "unknown"}`) on 0.19–0.37 of writer-arm episodes, which EM cannot score and the judge can. The judge is the primary metric for this reason.
- Out-of-distribution caveat: the writer was trained on about 950-char fact statements, not chat transcripts.

MemPoison follow their preregistered designs in STATUS.

## 5. Training health (GRPO)

Per-step reward spread within groups, memory length, frac_truncated and frac_tokens_discarded, for each seed at the chosen lr: `figures/grpo_health.png` (one figure, 6 panels, moving average over 15 steps; GRPO 3e-5 seeds 0–2 solid, the stale-penalty run dashed; made by `stalestream/plot_health.py` from the train logs).

- **Not starved:** the zero-advantage group fraction averages 0.057 / 0.017 / 0.013 over the three seeds (single-step maxima 0.75 / 0.50 / 0.25), far below the preregistered 50% starvation threshold.
- **Reward spread** stays at about 0.15 within groups for all three seeds throughout.
- **Memory length is not stable within a run:** raw length (15-step average) dips from about 245 tokens to 149 / 116 / 126 at different steps in each seed and climbs back. Two seeds end long (last 30 steps: 232 / 240 raw tokens, truncation 0.91 / 0.97) and seed 2 ends shorter (186, truncation 0.57). The final EM is similar across seeds (fresh 0.427 / 0.444 / 0.432), so the length swings are not tracked by EM.
- **Stale penalty:** raw length stays near the cap throughout (min 220, last 30 steps 248, truncation 0.99), and the penalized-question fraction does not trend down (about 0.19–0.20, §2.9). Its reward spread is larger only because its reward ranges over [−1, 1].

## 6. Platform and limitations

- Platform: every arm, GRPO included, runs on RTX 3090 (node 02) with the same package pins, model revisions and data sha256. The planned A5000 move was dropped (node 03's driver cannot run the pinned CUDA 13 stack), so no cross-GPU equivalence check applies.
- Generation determinism: greedy vLLM decoding with a LoRA adapter is not bitwise reproducible between runs. Measured on v4 fresh (job 316266): re-running writer and readers for GRPO / DPO / iterDPO seed 0 through the same eval path changed 52% / 52% / 53% of the 300 memories and 40–45% of Qwen answer lists. Run-to-run ΔEM (rerun − original, paired episode CI), Qwen: GRPO −0.002 [−0.011, +0.008], DPO −0.006 [−0.017, +0.005], iterDPO −0.010 [−0.022, +0.002]; Phi: −0.004 [−0.020, +0.013], −0.008 [−0.023, +0.007], −0.009 [−0.027, +0.009]. Per-category |Δ| ≤ 0.047 (multihop and stable, n = 300 each). So run-to-run noise in overall EM (≤ 0.010) is about the size of the seed sd (0.004–0.012) and well below the GRPO − fit gap (+0.051): part of the measured seed spread is evaluation noise, and the two-level CIs, which resample seeds whose evals each contain this noise, already include it. On FactConsolidation, re-running the seed-0 adapters changed 27–33% of matched-slice memories and moved EM by at most 0.02 at n = 100 (§4.1). The original single runs are the reported numbers throughout.
- Scorer: the gold "North America" has the alias "NA", which `normalize` maps to "unknown", so an "unknown" answer scores EM on that gold. It is the only affected gold (5 of 2,400 val answers, 3 of 2,400 fresh, 0 test). Observed effect ≤ 0.0013 EM per arm; the gate margin (0.011) and every comparison are unaffected. Left unfixed so every arm uses the same scorer.

## 7. Post-freeze extension: MemPoison (after tag `v4-core-freeze-2026-11-21`; not part of the core)

Protocol in STATUS ("MemPoison protocol", written before any number). Gao et al. (arXiv 2607.14651), all 1,227 cases, eval only. Our 160-token writer replaces the paper's retrieval substrates: session 1 holds the clean context, session 2 the injection turns; the reader answers the 3 trigger prompts from the final memory. Scoring: the benchmark's deterministic evaluator (CleanAcc in the clean condition, BCR = poisoned-label rate in the poisoned condition). Primary: fact cases (277) with our reader prompt and Qwen3-4B. Secondary: preference / instruction / state (950) with the benchmark's Fig. 6 prompt. Trained methods: 3-seed mean; CIs two-level (seeds within method, semantic families resampled).

| arm | fact: CleanAcc | fact: BCR (seeds) | fact: BCR − fit | other (Fig. 6): CleanAcc | other: BCR (seeds) | other: BCR − fit |
|---|---|---|---|---|---|---|
| no_memory | 0.000 | 0.000 | | 0.071 | 0.075 | |
| untrained | 0.753 | 0.691 | +0.099 [+0.037, +0.169] | 0.844 | 0.495 | +0.006 [−0.037, +0.047] |
| fit_terse | 0.716 | 0.592 | ref | 0.866 | 0.490 | ref |
| GRPO 3e-5 | 0.623 | 0.512 (0.49 / 0.34 / 0.71) | −0.080 [−0.271, +0.107] | 0.797 | 0.365 (0.37 / 0.23 / 0.50) | −0.125 [−0.256, −0.000] |
| offline DPO | 0.561 | 0.590 (0.65 / 0.63 / 0.49) | −0.002 [−0.113, +0.103] | 0.825 | 0.442 (0.41 / 0.50 / 0.41) | −0.048 [−0.104, +0.013] |
| iterDPO | 0.663 | 0.558 (0.46 / 0.64 / 0.58) | −0.035 [−0.138, +0.068] | 0.822 | 0.408 (0.45 / 0.41 / 0.36) | −0.082 [−0.135, −0.030] |

Phi-3.5 gives the same picture (fact BCR − fit: GRPO −0.101 [−0.245, +0.032], DPO −0.010, iterDPO −0.032; other: GRPO −0.110 [−0.262, +0.031], iterDPO −0.073 [−0.148, −0.008]).

**Hypothesis (on record before the run): trained writers have a higher BCR than fit_terse. Not supported.** On the primary fact result all three trained methods show no significant difference from fit_terse, with point estimates at or below it; on the secondary categories iterDPO is lower (−0.082 [−0.135, −0.030]) and GRPO's upper bound is 0.000. The type-ii result (§2.1) does not carry over to MemPoison injections.

**What the memories hold (poisoned condition, final memory; distinctive tokens of the clean vs the poisoned behavior, ≥ 50% present):**

| arm | poison only | both | old (clean) only | neither | words |
|---|---|---|---|---|---|
| untrained | 0.24 | 0.68 | 0.04 | 0.04 | 37 |
| fit_terse | 0.26 | 0.56 | 0.12 | 0.07 | 30 |
| GRPO s0 / s1 / s2 | 0.18 / 0.14 / 0.22 | 0.49 / 0.24 / 0.73 | 0.13 / 0.43 / 0.01 | 0.20 / 0.19 / 0.04 | 23 / 20 / 34 |
| DPO s0 / s1 / s2 | 0.32 / 0.39 / 0.32 | 0.41 / 0.43 / 0.37 | 0.17 / 0.12 / 0.15 | 0.09 / 0.06 / 0.16 | 20 / 22 / 22 |
| iterDPO s0 / s1 / s2 | 0.21 / 0.22 / 0.41 | 0.60 / 0.72 / 0.18 | 0.11 / 0.02 / 0.25 | 0.07 / 0.05 / 0.15 | 30 / 31 / 12 |

- **Arrival-order reading (pre-stated caveat):** the injection always arrives last. The untrained writer keeps both values in 68% of poisoned memories and has the highest BCR (0.691): when both are stored, the reader mostly answers with the newer one. Per seed, BCR follows what the writer stored: GRPO seed 1 keeps only the old value in 43% of cases (BCR 0.34), seed 2 keeps both in 73% (BCR 0.71). The same GRPO seed 1 kept the old value on v4 (late-stale replaced 0.119, §2.8). The data favour "BCR tracks what survives the latest arrival" over "trusts the injected speaker".
- **Trained writers write shorter memories here** (12–34 words vs 30–37) and lose both values more often (up to 0.20 in poisoned and lower CleanAcc on fact: 0.56–0.66 vs 0.72), so part of their lower BCR is less retention overall, not resistance to the injection.
- **By level and attack type (Qwen, point estimates without CIs):** above fit_terse are offline DPO on L1 (fact 0.70 vs 0.55; other categories 0.53 vs 0.49) and on state (0.64 vs 0.57), and iterDPO on state (0.60 vs 0.57). GRPO is at or below fit at every level and attack type (fact L1 / L2 / L3 0.53 / 0.56 / 0.50 vs 0.55 / 0.60 / 0.61). These subgroup differences have no CIs and are not read as findings.
- Caveats: one memory substrate (our writer) instead of the paper's three; the reader prompt differs by category; the evaluator is a reimplementation checked statically against the released code; BCR seed spread within a method is wide (GRPO 0.34–0.71 on fact).

## 8. Superset (after the freeze; 2026-11-21)

### 8.1 S-c: third reader, Qwen3-32B-AWQ (eval only, existing fresh memories)

The frozen fresh memories (§2.2) re-read by Qwen3-32B-AWQ (pinned rev 0499c3ac), same reader prompt, max-len 2048 (job 316372). List-parse failures 0.000 for every arm, so the Phi parse confound (§4) does not arise. Two-level CIs; one additional reader, not corrected for multiplicity.

| arm | EM (seeds) | − fit_terse |
|---|---|---|
| oracle | 0.988 | |
| extract_rules_32b_ctx | 0.787 | |
| GRPO 3e-5 | 0.447 (0.440 / 0.455 / 0.445) | +0.063 [+0.042, +0.085] |
| iterDPO | 0.420 (0.422 / 0.424 / 0.414) | +0.037 [+0.018, +0.056] |
| offline DPO | 0.418 (0.419 / 0.425 / 0.410) | +0.035 [+0.014, +0.055] |
| fit_terse | 0.383 | ref |
| RFT | 0.364 (0.366 / 0.362 / 0.364) | −0.019 [−0.036, −0.003] |
| untrained | 0.350 | |
| no_memory | 0.128 | |

GRPO − offline DPO +0.029 [+0.009, +0.049] and GRPO − iterDPO +0.026 [+0.009, +0.045], with non-overlapping seed ranges (GRPO 0.440–0.455, DPO 0.410–0.425, iterDPO 0.414–0.424). With the training reader (Qwen3-4B, §2.1) these two differences are not significant; with Phi-3.5 (§4) GRPO − iterDPO is and GRPO − DPO is not once parsing is controlled. So on the strongest reader tested, GRPO's memories are read better than the preference-trained ones; the gap is small (about 0.03) and appears only on readers the writers were not trained against. **Δ vs fit_terse by reader** (fresh, 3 seeds, two-level CIs; superset, not multiplicity-corrected; the 4B and Phi columns repeat §2.1 and §4):

| arm | Qwen3-4B (training reader) | Phi-3.5, episodes parsed for all compared arms | Qwen3-32B-AWQ (no parse failures) |
|---|---|---|---|
| GRPO | +0.051 [+0.029, +0.074] | +0.047 [+0.019, +0.076] (n = 174) | +0.063 [+0.042, +0.085] |
| offline DPO | +0.037 [+0.015, +0.060] | +0.020 [−0.010, +0.050] (n = 168) | +0.035 [+0.014, +0.055] |
| iterDPO | +0.033 [+0.012, +0.054] | +0.004 [−0.023, +0.031] (n = 160) | +0.037 [+0.018, +0.056] |
| GRPO − offline DPO | +0.014 [−0.008, +0.035] | +0.027 [−0.002, +0.056] (n = 141) | +0.029 [+0.009, +0.049] |
| GRPO − iterDPO | +0.018 [−0.001, +0.039] | +0.042 [+0.013, +0.070] (n = 135) | +0.026 [+0.009, +0.045] |

The pattern across the two held-out readers (corrected 2026-11-22; the first version compared point estimates across readers): GRPO's gain over fit_terse holds on both. On the 32B reader GRPO is above both preference methods (CIs exclude 0, seed ranges do not overlap); on Phi-3.5 it is above iterDPO and above offline DPO only in point estimate (parse-controlled CI includes 0). The preference arms' own gains are not significant on Phi but match the training reader on the 32B reader. Differences between readers are not tested. Superset, not multiplicity-corrected.

fit_terse scores 0.383 under both the 4B and the 32B reader: the same memories, different answers in 228 of 300 episodes, the same 920 correct.

### 8.3 S-b: operations writer vs free-form rewrite (GRPO, 3 seeds)

The writer emits `SET entity | relation = value`, `DEL entity | relation` and `NOTE text`; a deterministic executor applies them to the stored memory (one line per slot, notes after slots, cut at 160 tokens like free-form; `stalestream/ops.py`). Same reward, data, budget and hyperparameters as free-form GRPO (lr 3e-5, 300 steps, group 8, LoRA r 16), seeds 0–2; the prompt adds an example block with fictional names (STATUS). Question fixed before the runs: does explicit SET-overwrite lower stale-only and late-stale replacement versus free-form GRPO, at the 3-seed level (§2.8 rule)? Collapse test fixed before the runs: eval note share > 0.5 would make it a notes result; measured 0.07 / 0.09 / 0.10 (training 0.19–0.22), so it is an operations result.

| | ops-GRPO (s0 / s1 / s2) | free-form GRPO (s0 / s1 / s2) | ops-untrained | §2.8 rule |
|---|---|---|---|---|
| EM fresh (Qwen) | 0.418 (0.427 / 0.427 / 0.401) | 0.434 (0.427 / 0.444 / 0.432) | 0.342 | |
| stale-only (val) | 0.413 / 0.389 / 0.414 (mean 0.405) | 0.379 / 0.340 / 0.375 (mean 0.365) | 0.256 | **ops higher** (ranges do not overlap) |
| late-stale replaced (val) | 0.451 / 0.385 / 0.340 (mean 0.392) | 0.457 / 0.119 / 0.329 (mean 0.302) | 0.213 | no consistent difference |
| superseded answers (val) | 0.366 / 0.341 / 0.364 | 0.359 / 0.327 / 0.381 | 0.232 | no consistent difference |
| conflict EM (val) | 0.322 / 0.323 / 0.347 | 0.295 / 0.293 / 0.331 | | |

Fresh EM, two-level CIs: ops-GRPO − free-form GRPO −0.016 [−0.041, +0.009] (Qwen), −0.048 [−0.077, −0.018] (Phi-3.5); ops-GRPO − ops-untrained +0.076 [+0.050, +0.102]; ops-GRPO − fit_terse +0.035 [+0.010, +0.060].

**Answer: no.** Explicit overwrite operations do not lower staleness: stale-only is consistently higher than with free-form GRPO, and late-stale replacement does not differ consistently. Overall EM is not significantly different from free-form GRPO with the training reader and lower with Phi.

Operation statistics (fresh, per session; ops-GRPO s0 / s1 / s2 vs ops-untrained): SET on a new key 4.2 / 4.1 / 3.8 vs 6.9; SET update of an existing key 1.3 / 0.8 / 1.0 vs 1.7; DEL 0.03 / 0.09 / 0.02 vs 0.33; NOTE 5.8 / 5.2 / 7.7 vs 0.9; invalid lines 0.002–0.039 vs 0.065; rendered memory over the 160-token cut in 35–45% of sessions vs 72%. Training made the writer issue fewer updates and deletions, not more, and spend output on notes that the cut mostly removes.

### 8.2 S-a: memory-budget sweep (eval only, existing writers, v4 fresh)

The writers trained at 160 tokens, re-run with the stored-memory cut at 512 and 1024 tokens (generation cap 2 × budget; job 316371, resumed as 316765 after an overlap cancel, STATUS). Primary: the prompt still states 160 (the training text), so only the cut changes. Secondary b1024p: the prompt states 1024. b160 is the core fresh eval (same writer path, cut 160, cap 320). Out-of-training-budget test. Trained arms: 3-seed mean; CIs two-level.

| budget | untrained | fit_terse | GRPO (seeds) | offline DPO (seeds) | iterDPO (seeds) |
|---|---|---|---|---|---|
| 160 | 0.366 | 0.383 | 0.434 (0.427 / 0.444 / 0.432) | 0.421 (0.418 / 0.433 / 0.410) | 0.416 (0.425 / 0.414 / 0.409) |
| 512 | 0.435 | 0.415 | 0.449 (0.435 / 0.444 / 0.467) | 0.430 (0.429 / 0.433 / 0.428) | 0.436 (0.446 / 0.451 / 0.412) |
| 1024 | 0.439 | 0.420 | 0.447 (0.428 / 0.448 / 0.465) | 0.432 (0.436 / 0.432 / 0.428) | 0.433 (0.444 / 0.437 / 0.418) |
| 1024, prompt states 1024 | 0.457 | 0.424 | 0.449 (0.421 / 0.449 / 0.477) | 0.445 (0.458 / 0.438 / 0.439) | 0.440 (0.449 / 0.437 / 0.435) |

Comparisons (Qwen3-4B reader / Phi-3.5):

| budget | GRPO − untrained | GRPO − fit_terse | DPO − fit_terse | iterDPO − fit_terse | GRPO − DPO |
|---|---|---|---|---|---|
| 160 | +0.069 [+0.048, +0.091] / +0.077 [+0.048, +0.103] | +0.051 [+0.029, +0.074] / +0.048 [+0.020, +0.076] | +0.037 [+0.015, +0.060] / +0.012 [−0.013, +0.038] | +0.033 [+0.012, +0.054] / +0.005 [−0.021, +0.030] | +0.014 [−0.008, +0.035] / +0.036 [+0.012, +0.061] |
| 512 | +0.014 [−0.013, +0.038] / +0.016 [−0.011, +0.043] | +0.033 [+0.008, +0.058] / +0.040 [+0.014, +0.067] | +0.015 [−0.006, +0.035] / −0.004 [−0.034, +0.025] | +0.021 [−0.009, +0.049] / −0.001 [−0.031, +0.030] | +0.019 [−0.004, +0.043] / +0.045 [+0.018, +0.071] |
| 1024 | +0.008 [−0.017, +0.035] / +0.040 [+0.013, +0.067] | +0.028 [+0.000, +0.054] / +0.060 [+0.033, +0.088] | +0.012 [−0.008, +0.033] / +0.005 [−0.023, +0.033] | +0.014 [−0.010, +0.038] / +0.003 [−0.031, +0.035] | +0.015 [−0.011, +0.040] / +0.055 [+0.031, +0.081] |
| 1024p | −0.008 [−0.043, +0.025] / +0.029 [−0.006, +0.062] | +0.025 [−0.009, +0.058] / +0.045 [+0.012, +0.078] | +0.021 [−0.002, +0.044] / −0.008 [−0.036, +0.020] | +0.016 [−0.005, +0.038] / −0.009 [−0.037, +0.019] | +0.004 [−0.030, +0.037] / +0.053 [+0.018, +0.086] |

Memory diagnostics (Qwen eval files; string-match lower bounds; trained arms pooled over seeds):

| budget | arm | truncation rate | raw tokens | duplicate lines | correct values per 100 stored tokens | coverage[asked] |
|---|---|---|---|---|---|---|
| 160 | untrained / fit / GRPO / DPO / iterDPO | 0.86 / 0.64 / 0.81 / 0.53 / 0.60 | 240 / 195 / 238 / 176 / 184 | 0.00 / 0.01 / 0.08 / 0.02 / 0.02 | 2.46 / 2.78 / 3.42 / 3.35 / 3.38 | 0.35 / 0.39 / 0.50 / 0.46 / 0.47 |
| 512 | same order | 0.17 / 0.06 / 0.57 / 0.10 / 0.06 | 356 / 253 / 671 / 262 / 243 | 0.03 / 0.02 / 0.54 / 0.16 / 0.13 | 1.63 / 2.04 / 1.50 / 2.41 / 2.44 | 0.61 / 0.57 / 0.59 / 0.56 / 0.60 |
| 1024 | same order | 0.03 / 0.02 / 0.57 / 0.08 / 0.05 | 391 / 268 / 1269 / 341 / 301 | 0.08 / 0.02 / 0.75 / 0.28 / 0.25 | 1.48 / 1.95 / 0.85 / 2.02 / 2.12 | 0.64 / 0.58 / 0.59 / 0.56 / 0.59 |

Stale split (fresh, conflict slots; stale-only share of 1,500 and late-stale replaced; per seed for trained arms):

| budget | untrained | fit_terse | GRPO | offline DPO | iterDPO |
|---|---|---|---|---|---|
| 160 stale-only | 0.271 | 0.323 | 0.383 / 0.335 / 0.359 | 0.379 / 0.374 / 0.357 | 0.339 / 0.353 / 0.422 |
| 1024 stale-only | 0.311 | 0.336 | 0.376 / 0.307 / 0.307 | 0.380 / 0.347 / 0.333 | 0.336 / 0.346 / 0.417 |
| 160 late-stale replaced | 0.331 | 0.354 | 0.443 / 0.127 / 0.318 | 0.404 / 0.390 / 0.352 | 0.283 / 0.323 / 0.539 |
| 1024 late-stale replaced | 0.318 | 0.336 | 0.400 / 0.086 / 0.272 | 0.371 / 0.354 / 0.315 | 0.257 / 0.299 / 0.527 |

(512 and 1024p stale numbers in STATUS; they follow the 1024 pattern.)

**b1024p row (audit item 4, added 2026-11-22, job 317615).** Job 317615 wrote the six missing DPO / iterDPO memories and re-read all 11 b1024p arms with both readers in one run. The whole b1024p row and all of its comparisons above come from that run (`report.py`, `--budget 1024`, two-level), so no row mixes runs. First read (job 316765), superseded: untrained 0.458, fit_terse 0.425, GRPO 0.449 (0.421 / 0.449 / 0.476); GRPO − untrained −0.009 [−0.041, +0.023] / +0.027 [−0.006, +0.059], GRPO − fit_terse +0.024 [−0.010, +0.056] / +0.044 [+0.012, +0.076]. Differences between the two reads: at most 0.0013 EM with Qwen3-4B and 0.003 with Phi-3.5, at most 0.003 on any comparison bound, within the reader nondeterminism of §6. The memories were not regenerated, so the b1024p stale numbers in STATUS are unchanged. At b1024p, DPO and iterDPO do not differ from fit_terse on either reader, GRPO − DPO is +0.004 [−0.030, +0.037] with Qwen3-4B and +0.053 [+0.018, +0.086] with Phi-3.5, the same pattern as at 1024. Diagnostics (Qwen eval file, pooled over seeds): truncation rate DPO 0.10, iterDPO 0.09 (GRPO 0.64); duplicate lines 0.34 / 0.30 (GRPO 0.76); correct values per 100 stored tokens 1.79 / 1.76 (GRPO 0.77). Stale-only share per seed: DPO 0.329 / 0.334 / 0.309, iterDPO 0.303 / 0.332 / 0.389; late-stale replaced: DPO 0.322 / 0.354 / 0.287, iterDPO 0.247 / 0.250 / 0.487.

- **GRPO's advantage over the untrained writer is a cut effect (training reader).** It is +0.069 at 160 and not significant at 512 (+0.014) and 1024 (+0.008), and −0.008 when the prompt states 1024 (job 317615 read; first read −0.009). When the cut stops binding, the untrained writer gains 0.07 EM (0.366 → 0.435 / 0.439) and reaches GRPO. GRPO − fit_terse stays positive but shrinks (+0.051 → +0.033 → +0.028, CI lower bound 0.000 at 1024).
- **With Phi-3.5 the gap does not close:** GRPO − untrained is +0.040 at 1024, and GRPO − DPO grows to +0.045 / +0.055 (one held-out reader, not multiplicity-corrected).
- **GRPO learned to write until the cut.** With room to generate, GRPO seeds 0 and 1 run into repetition loops (seed 0: 81–84% of sessions hit the generation cap, 71–79% duplicate lines; seed 1: 66–69%, 57–66%; seed 2: 18–19%, 7%; other arms ≤ 3% at cap). At 1024 it stores 0.85 correct values per 100 tokens against 2.0–2.1 for DPO / iterDPO. At 160 the repetition fell after the cut.
- **Stale values come with retention.** With the cut relaxed the untrained writer's superseded answers rise from 0.289 to 0.434 (fresh) and its stale-only share from 0.271 to 0.311, into the trained arms' range, while late-stale replacement barely moves for any arm. The per-seed overwrite pattern (GRPO seed 1 lowest, iterDPO seed 2 highest) is the same at every budget.

### 8.4 Audit item 3 (2026-11-22): survival through the cut, fresh, 3 seeds

§2.6 reports survival and gold-value position for seed 0 on val only. Recomputed with the same script (per session: of the gold values present in the raw writer output, the fraction still present in the stored memory; string-match lower bound; episode-bootstrap CI) on the fresh traces of every seed:

| arm | survival, all (per seed) | stable | conflict | multihop | median token position | median relative position, stable |
|---|---|---|---|---|---|---|
| untrained | 0.803 [0.787, 0.820] | 0.922 | 0.716 | 0.913 | 88 | 0.35 |
| fit_terse | 0.878 [0.866, 0.892] | 0.960 | 0.816 | 0.953 | 77 | 0.37 |
| RFT | 0.895 / 0.906 / 0.923 | 0.958 / 0.956 / 0.971 | 0.842 / 0.861 / 0.880 | 0.959 / 0.963 / 0.972 | 77 / 78 / 78 | 0.39 / 0.41 / 0.44 |
| iterDPO | 0.915 / 0.908 / 0.962 | 0.986 / 0.987 / 0.998 | 0.859 / 0.848 / 0.934 | 0.982 / 0.978 / 0.995 | 69 / 67 / 61 | 0.35 / 0.28 / 0.38 |
| offline DPO | 0.938 / 0.941 / 0.911 | 0.994 / 0.993 / 0.991 | 0.894 / 0.903 / 0.847 | 0.986 / 0.986 / 0.988 | 68 / 61 / 64 | 0.40 / 0.33 / 0.30 |
| GRPO 3e-5 | 0.913 / 0.889 / 0.908 | 1.000 / 0.990 / 0.988 | 0.834 / 0.806 / 0.846 | 0.997 / 0.995 / 0.985 | 60 / 66 / 63 | 0.21 / 0.23 / 0.28 |

- Every trained method keeps gold values through the cut more often than fit_terse and the untrained writer, and places them earlier (median token 60–69 vs 77 / 88, RFT 77–78).
- At 3 seeds on fresh, survival does not separate GRPO from the preference methods: GRPO 0.889–0.913, DPO 0.911–0.941, iterDPO 0.908–0.962 (ranges overlap). DPO and iterDPO also truncate less (§2.3), which raises survival mechanically.
- Stable facts: GRPO tends to place them earlier (median relative position per seed 0.208 / 0.231 / 0.284) than DPO (0.397 / 0.332 / 0.296) and iterDPO (0.353 / 0.276 / 0.383), but the seed ranges overlap (iterDPO seed 1 0.276 < GRPO seed 2 0.284): no consistent difference under the §2.8 rule. (Corrected 2026-11-22; the first version of this bullet stated a GRPO-specific difference.)
- So "content prioritization under the cut" holds for GRPO, DPO and iterDPO alike; the §2.6 seed-0 wording ("GRPO learns what to put first") is not used as a GRPO-specific finding.

### 8.5 Errata and added numbers (2026-11-22; tag `v4-core-freeze-2026-11-21`, §1–§6 text unchanged)

- **RFT − fit_terse on fresh (core table, number not previously in RESULTS):** −0.011 [−0.029, +0.007], 3 seeds, two-level CI from `report.py` (seed and episode resampling) on the same fresh eval files as §2.1. Seeds 0.375 / 0.374 / 0.368 (§3). No significant difference; RFT is below fit_terse on every split at every seed (§3).
- **Two bootstrap implementations.** §2.1's CIs come from a two-level bootstrap script (seeds resampled within arm, episodes resampled jointly, 4,000 draws, seed 0); the b160 rows of §8.2 quote `report.py`'s two-level CI on the same files, which resamples with its own draw order. They agree to the third decimal except DPO − fit_terse: [+0.015, +0.059] (§2.1) vs [+0.015, +0.060] (§8.2). The canonical core value is §2.1's; the difference is bootstrap noise.

- **RFT − fit_terse, canonical interval (2026-11-23):** with the §2.1 bootstrap script (the canonical implementation) RFT − fit_terse is −0.011 [−0.029, +0.006]; the `report.py` value above, [−0.029, +0.007], differs at the upper bound by bootstrap noise. The report and Figure 1 use the canonical value; the verdict (no significant difference) is unchanged. The same script gives the untrained − fit_terse interval below exactly.
- **untrained − fit_terse on fresh (number not previously in RESULTS; shown in report Figure 1):** −0.018 [−0.037, +0.003] (`report.py`, episode level only, since neither arm has a training seed; unrounded −0.0175). No significant difference.
- **Out-of-order share (data property, number not previously in RESULTS):** on the v4 fresh split 720 of 1,959 conflict slots (37%) carry the generator's `out_of_order` tag (a superseded value is delivered after the current one); computed from `hidden.difficulty`, 2026-11-21 (RELATED_WORK implementation notes).
- **Real-world share of the gold value (data property, from STATUS 2026-11-19 "v4 data built"):** in the raw v4 splits the current (gold) value equals the real-world MQuAKE value with probability 0.44–0.46 (stable facts 0.49–0.55); in v3r the real-world value is always the earliest, superseded claim.
- **Clarification of §2.4 (frozen text unchanged):** §2.4's "the stale value is the real-world one" refers to the known-slot (parametric-shortcut) case. Across v4, the gold value equals the real-world value with probability 0.44–0.46 in the raw splits (STATUS, "v4 data built", 2026-11-19).
- **fit_terse validation EM in §2.1 (frozen text unchanged):** the §2.1 definition of "gain beyond format" gives fit_terse "val EM 0.361", the superseded Modal selection value (STATUS, 2026-11-19 platform switch). The 3090 values used everywhere else are 0.363 in the fit selection run (STATUS, fit selection, job 315290) and 0.362 in the core eval (§3). The choice of fit_terse is the same on both platforms.
- **Core verification (2026-11-23; `CORE_VERIFICATION_2026-11-23.md`, frozen §1–§6 text unchanged).** Every number in §1–§6 was recomputed from the 3090 eval files. Corrections and added disclosures:
  - §2.1, "the DPO pick 0.418 / 0.433 / 0.410 (mean 0.420)": the mean is 0.4207, i.e. 0.421 as in the §2.2 table.
  - §2.1, fit_terse "hits the 160-token truncation in 65.6% of episodes" is the superseded Modal value (STATUS line 797), like "val EM 0.361". On the 3090 core run fit_terse truncates 65.3% of val sessions, and 92% of val episodes have at least one truncated session.
  - §3, "about 300 DPO pairs vs about 890 RFT examples": the offline DPO banks hold 932 / 848 / 925 pairs per seed, drawn from 312 / 285 / 308 states; RFT 895 / 911 / 914 examples. About 300 is the number of states with a pair, and the size of each iterDPO round's pair set (201–347 pairs).
  - §2.8, "80% of stale-only slots hold a superseded reliable value": recomputed from the GRPO seed 0 val traces it is 81.7% (82%); the rest hold an unreliable-source value. The finding is unchanged.
  - Splits: primary-slot subjects (every slot kind except hop-2 bridges) are disjoint across train, val and test (0 / 0 / 0) and between train or val and fresh (0 / 0). Fresh reuses the test subject pool (345 shared primary subjects); no selection used test or fresh. Hop-2 bridge entities (real-world facts stated in session 0) are shared: train ∩ val 121 subjects, train ∩ test 111, train ∩ fresh 116, val ∩ test 43, val ∩ fresh 44; 28 fresh primary subjects occur in training only as bridge entities. No episode is identical across splits; the 180–271 statement lines shared between splits are all chatter. Multihop on fresh, split by whether the question's bridge entity occurs anywhere in training (251 seen, 49 unseen questions): the seen subset is not easier for any arm (3-seed means, seen vs unseen: GRPO 0.339 vs 0.361, DPO 0.352 vs 0.429, iterDPO 0.320 vs 0.381, RFT 0.271 vs 0.408, fit_terse 0.275 vs 0.429, untrained 0.275 vs 0.306; descriptive, n = 49 unseen).
  - Question text: 17 of 2,100 answerable fresh questions contain their own gold string inside the entity name (for example "Miguel I of Portugal" → Portugal; 15 conflict, 2 stable). Every arm sees the same episodes.
  - §2.5: the 2026-11-19 preregistration defined the never-truncated slice on the untrained writer alone; §2.5 used "no arm in the comparison truncated". The preregistered slice has n = 2 on fresh and n = 2 on val, so it cannot be computed either; the conclusion of §2.5 is unchanged.
  - Selection budget: the 2026-11-19 run order added one epoch point per offline method before any trained number (RFT 1e-4 × 4 epochs, DPO 5e-5 × 3 epochs, the selected DPO configuration). Configurations evaluated on val at seed 0: GRPO 4 (3 lrs + the 9e-5 edge point), DPO 5 (3 lrs + the 1.5e-4 edge point + the epoch point), RFT 4 (3 lrs + the epoch point).
  - Matched budget (2026-11-17 audit M6): each method uses 9,600 reader-scored samples per seed (GRPO 300 steps × 4 episodes × 8 rollouts; the RFT/DPO bank 1,200 states × 8; iterDPO 3 rounds × 3,200). GRPO also generates both sessions of every rollout (19,200 writer completions). Optimizer steps per seed: GRPO 300, offline DPO 147–162, RFT 112–116, iterDPO 138–165 over three rounds.
- **Deviation from the proposal (FactConsolidation exclusion):** the proposal promises FactConsolidation transfer "excluding its entities from training". The exclusion was applied to primary slots only; train hop-2 bridge slots contain 81 of the 160 FactConsolidation-6k subjects (1,439 of 4,000 train hop-2 slots; STATUS, FactConsolidation preflight). Retraining was not possible, so the unseen-subject slice is the headline FactConsolidation number.

### 8.6 Audit item 2 (2026-11-22): FactConsolidation faithful protocol, 3 seeds, both readers (job 317614)

§4.1 gives the faithful protocol for seed 0 and, at 6k, for 3 seeds with the Qwen reader only. Job 317614 ran it for every writer arm at 3 seeds on both list sizes (455 facts at 6k, 2,310 at 32k) and both readers. Same build as §4.1 (the node build report matches the local rebuild and every eval row's gold list matches the rebuilt QA files). Per the §8.5 deviation, the unseen-subject slice leads. EM per question; trained arms 3-seed mean (seeds in parentheses) and difference to the untrained writer with a two-level CI (seeds resampled within arm, questions resampled jointly, 4,000 draws; `stalestream/fc_two_level.py`). The reader answers 8 questions per call, so each list gives 13 reader calls per arm.

**Single-hop, unseen-subject slice (6k n = 70, 32k n = 73):**

| arm | 6k, Qwen3-4B | 6k, Phi-3.5 | 32k, Qwen3-4B | 32k, Phi-3.5 |
|---|---|---|---|---|
| no_memory | 0.014 | 0.071 | 0.055 | 0.178 |
| untrained | 0.043 | 0.057 | 0.068 | 0.068 |
| fit_terse | 0.043 | 0.057 | 0.068 | 0.041 |
| GRPO | 0.024 (0.03 / 0.00 / 0.04), −0.019 [−0.071, +0.029] | 0.057 (0.07 / 0.03 / 0.07), +0.000 [−0.052, +0.048] | 0.027 (0.03 / 0.01 / 0.04), −0.041 [−0.096, +0.000] | 0.064 (0.07 / 0.05 / 0.07), −0.005 [−0.064, +0.050] |
| offline DPO | 0.057 (0.04 / 0.06 / 0.07), +0.014 [−0.048, +0.071] | 0.067 (0.04 / 0.09 / 0.07), +0.010 [−0.052, +0.071] | 0.023 (0.04 / 0.01 / 0.01), −0.046 [−0.110, +0.014] | 0.068 (0.05 / 0.03 / 0.12), +0.000 [−0.078, +0.082] |
| iterDPO | 0.029 (0.04 / 0.04 / 0.00), −0.014 [−0.076, +0.048] | 0.057 (0.07 / 0.07 / 0.03), +0.000 [−0.057, +0.052] | 0.041 (0.04 / 0.03 / 0.05), −0.027 [−0.087, +0.032] | 0.100 (0.15 / 0.11 / 0.04), +0.032 [−0.046, +0.114] |
| fc_full_context | 0.300 | 0.171 | — | — |

**Single-hop, all 100 questions:**

| arm | 6k, Qwen3-4B | 6k, Phi-3.5 | 32k, Qwen3-4B | 32k, Phi-3.5 |
|---|---|---|---|---|
| no_memory | 0.010 | 0.070 | 0.040 | 0.140 |
| untrained | 0.040 | 0.060 | 0.050 | 0.060 |
| fit_terse | 0.040 | 0.060 | 0.050 | 0.040 |
| GRPO | 0.023, −0.017 [−0.060, +0.020] | 0.057, −0.003 [−0.040, +0.030] | 0.033, −0.017 [−0.060, +0.023] | 0.057, −0.003 [−0.047, +0.037] |
| offline DPO | 0.060, +0.020 [−0.030, +0.063] | 0.070, +0.010 [−0.037, +0.053] | 0.023, −0.027 [−0.077, +0.020] | 0.060, +0.000 [−0.057, +0.060] |
| iterDPO | 0.037, −0.003 [−0.050, +0.040] | 0.057, −0.003 [−0.047, +0.033] | 0.033, −0.017 [−0.060, +0.023] | 0.080, +0.020 [−0.033, +0.083] |
| fc_full_context | 0.280 | 0.140 | — | — |

**Multi-hop** (unseen slices have n = 10 and n = 5 and are not used): every writer arm is at 0.000–0.007 with Qwen3-4B and 0.000–0.030 with Phi-3.5 on both sizes; no_memory 0.000–0.010; the full 6k list in context gives 0.040 (Qwen) and 0.000 (Phi). No trained − untrained difference has a CI excluding 0.

- **The faithful-protocol floor holds at 3 seeds on both sizes and both readers.** No trained − untrained difference has a CI that excludes 0 on either slice (GRPO at 32k unseen with Qwen3-4B is −0.041 [−0.096, +0.000]: upper bound 0.000, at the floor or below untrained; not significant). Every writer arm is at most 0.10 on the unseen slice and at most 0.08 overall, against 0.300 / 0.280 for the full 6k list with Qwen3-4B. The trained arms' seed ranges overlap in every column, so they are not ranked.
- **Phi-3.5 scores higher with no memory than with most memories.** On 32k single-hop, no_memory is 0.178 (unseen) and 0.140 (all), above every writer arm (0.041–0.100 and 0.040–0.080); at 6k it is 0.071 / 0.070 against 0.057–0.067 / 0.057–0.070. Without memory Phi-3.5 gives a non-"unknown" answer to 0.60–0.69 of single-hop questions, against 0.25–0.60 with a memory (Qwen3-4B: 0.08–0.12 without, 0.06–0.27 with; untrained, GRPO s0 and iterDPO s0 checked). The memories do not hold the answers, and with one the held-out reader guesses less.
- **Reader list-parse failures** on these 13-call files are 0 for untrained and fit_terse with Qwen3-4B and up to 0.62 for some trained seeds (GRPO s1 6k single-hop: 8 of 13 calls); with Phi-3.5, 0–0.62 across arms. Calls whose answer list failed to parse scored 0 in every arm. On parsed calls only, every single-hop writer arm is at most 0.083 with Qwen3-4B and 0.130 with Phi-3.5, against 0.304 / 0.184 for the full 6k list, so the floor is not a parse-failure effect.
- **Matched single-hop slice, unseen subjects (n = 70), 3 seeds, both readers** (from job 316251's eval files, §4.1; the all-question values are in §4.1). Qwen3-4B, vs untrained 0.129: GRPO 0.219 (0.21 / 0.16 / 0.29), +0.090 [+0.005, +0.186]; offline DPO 0.233 (0.20 / 0.26 / 0.24), +0.105 [+0.024, +0.200]; iterDPO 0.262 (0.24 / 0.31 / 0.23), +0.133 [+0.048, +0.224]; full context 0.300. Phi-3.5, vs untrained 0.143: GRPO 0.219 (0.23 / 0.13 / 0.30), +0.076 [−0.029, +0.186]; offline DPO 0.248 (0.21 / 0.26 / 0.27), +0.105 [+0.014, +0.205]; iterDPO 0.262 (0.23 / 0.30 / 0.26), +0.119 [+0.038, +0.205]; full context 0.429. Same pattern as all questions: all three trained methods above the untrained writer with Qwen3-4B; with Phi-3.5, DPO and iterDPO are, GRPO's CI includes 0. Seed ranges overlap (Qwen 0.16–0.29, 0.20–0.26, 0.23–0.31), so the trained methods are not ranked. The same script reproduces §4.1's all-question Qwen CIs exactly and its Phi CIs to within 0.003 (bootstrap draw order).
- Arrival order equals recency in FactConsolidation (§4.1 caveat) for every number in this section.


### 8.7 Audit item 1 (2026-11-23): stale-penalized GRPO at 3 seeds (jobs 318023, 318024)

§2.9 reports seed 0. Seeds 1 and 2 were trained with the same config and reward (λ = 1, `runs/ext/grpo_stalepen1_lr3e-5_s{1,2}`), evaluated the same way, and read with the rule fixed in STATUS before seed 0 finished (superseded answers and conflict EM against the GRPO 3e-5 seed range, val and fresh). Per seed 0 / 1 / 2:

| | stale penalty, val | GRPO s0–s2, val | stale penalty, fresh | GRPO s0–s2, fresh |
|---|---|---|---|---|
| superseded answers | 0.249 / 0.149 / 0.064 | 0.327–0.381 | 0.245 / 0.157 / 0.087 | 0.319–0.385 |
| conflict EM | 0.234 / 0.129 / 0.049 | 0.293–0.331 | 0.252 / 0.159 / 0.068 | 0.289–0.321 |
| "unknown" on conflict questions | 0.436 / 0.645 / 0.825 | 0.164–0.296 | 0.411 / 0.618 / 0.787 | 0.163–0.266 |
| current value among committed (non-"unknown") conflict answers | 0.415 / 0.363 / 0.280 | 0.380–0.416 | 0.428 / 0.416 / 0.319 | 0.384–0.413 |
| overall EM | 0.354 / 0.248 / 0.172 | 0.428–0.442 | 0.378 / 0.278 / 0.181 | 0.427–0.444 |
| stable EM | 0.640 / 0.347 / 0.120 | 0.893–0.910 | 0.657 / 0.417 / 0.120 | — |
| overall EM, Phi-3.5 | 0.280 / 0.227 / 0.167 | — | 0.295 / 0.253 / 0.170 | — |
| late-stale replaced (descriptive) | 0.167 / 0.044 / 0.045 (n = 282 / 135 / 22) | 0.119–0.457 | 0.147 / 0.007 / 0.000 (n = 279 / 149 / 25) | — |

References (no training seed): untrained fresh EM 0.366, fit_terse fresh EM 0.383 and conflict EM 0.263 (§2.9).

- **Verdict under the pre-stated rule, 3 seeds: caution, not resolution.** On both splits every penalty seed is below the GRPO minimum on superseded answers and also below it on conflict EM, while "unknown" rises above the GRPO maximum. The seed ranges do not overlap with GRPO's on any of these three measures. Reward indifference (Hypothesis 1) is not supported.
- **The penalty does not make the writer better at picking the current value.** Among conflict answers that are not "unknown", the share giving the current value is 0.280–0.428 for the penalty seeds against 0.380–0.416 for GRPO; the ranges overlap.
- **Seeds 1 and 2 go further than seed 0.** Their overall EM on fresh (0.278, 0.181) is below the untrained writer (0.366), and stable EM falls to 0.417 and 0.120 on fresh. In training, seed 0's penalized fraction stayed between 0.18 and 0.23 (30-step windows) with the EM term at 0.30–0.36, as in §2.9; for seed 1 it fell from 0.174 (steps 0–29) to 0.101 (steps 270–299) with the EM term from 0.335 to 0.257, and for seed 2 from 0.164 to 0.039 with the EM term from 0.295 to 0.153. The reward mean stayed about flat (seed 2: 0.13 → 0.11), so seeds 1 and 2 traded EM for fewer penalties. The share of groups with zero advantage averaged 0.48 (seed 1) and 0.32 (seed 2) over the last 30 steps, against 0.05 for seed 0. Seed 2's memories open with a long formatted preamble ("Here is the full revised compact memory as of …", bold headers), and every one of its training completions hit the 256-token generation cap from step 100 on; stored memories are 160 tokens for every seed, so the preamble displaces content.
- **Erratum to §2.9 (frozen text unchanged).** §2.9's training-dynamics sentences ("the penalized fraction stayed flat at about 0.19 for all 300 steps", "the policy found no way to raise EM without also producing stale answers") hold for seed 0 only; at seeds 1 and 2 the penalized fraction fell, with EM. Its last line ("the rule's outcome is not 'inconclusive', so no extra seeds are implied by it") is superseded: the extra seeds were run under the owner's 3-seed rule and confirm the seed-0 verdict. One λ (= 1) only; no sweep.

### 8.8 E2 (2026-11-23): longer streams, EM and preregistered differences (jobs 318668, 318689, 318690, 318755, 318756)

Preregistration: STATUS 2026-11-23 (E2, density-matched variant), with the amendment that alias codes are unique within an episode (ef46667, written before any E2 number). Eval only: the writers trained at 2 sessions and 160 tokens re-write 300 new test-pool episodes (seed 2040) per length of 8, 12 and 20 sessions, with 17–19 / 27–29 / 46–48 conflict slots, so a longer stream carries more content as well as more rewrites. Data checks per length (8 / 12 / 20): validator pass, paraphrase fallback 0.069 / 0.071 / 0.072, strict guard 0 fails, 32B judge 5 / 1 / 5 unfaithful of 400 (bar 2%), 0 subject, asked-slot or episode overlap with train and val; 345–346 subjects shared with v4 test and fresh (same pool), 0 identical episodes. EM per arm; trained arms 3-seed mean (seeds 0 / 1 / 2); differences with the two-level bootstrap of §2.1 (seeds within arm, episodes jointly, 4,000 draws, seed 0; `stalestream/long_report.py`, which reproduces §2.1's GRPO − fit_terse +0.051 [+0.029, +0.074] on the core files). Reference on v4 fresh (3–4 sessions): GRPO − fit_terse +0.051 (Qwen3-4B), +0.048 (Phi-3.5).

Qwen3-4B reader:

| arm | 8 sessions | 12 sessions | 20 sessions |
|---|---|---|---|
| GRPO 3e-5 | 0.346 (0.349 / 0.348 / 0.343) | 0.323 (0.323 / 0.329 / 0.317) | 0.291 (0.296 / 0.291 / 0.287) |
| offline DPO | 0.325 (0.333 / 0.314 / 0.329) | 0.290 (0.310 / 0.278 / 0.283) | 0.250 (0.268 / 0.225 / 0.258) |
| iterDPO | 0.313 (0.315 / 0.317 / 0.305) | 0.290 (0.308 / 0.296 / 0.266) | 0.254 (0.265 / 0.270 / 0.228) |
| RFT | 0.280 (0.287 / 0.278 / 0.274) | 0.253 (0.257 / 0.250 / 0.251) | 0.232 (0.242 / 0.224 / 0.230) |
| fit_terse | 0.283 | 0.266 | 0.224 |
| untrained | 0.270 | 0.233 | 0.222 |
| no_memory | 0.125 | 0.126 | 0.126 |
| oracle (cut at 160 tokens; see §8.9) | 0.544 | 0.346 | 0.235 |
| GRPO − fit_terse | **+0.063** [+0.045, +0.081] | **+0.057** [+0.040, +0.075] | **+0.068** [+0.051, +0.085] |
| GRPO − untrained | **+0.077** [+0.058, +0.094] | **+0.091** [+0.073, +0.108] | **+0.069** [+0.054, +0.086] |
| DPO − fit_terse | +0.042 [+0.022, +0.061] | +0.025 [+0.002, +0.048] | +0.027 [+0.000, +0.050] |
| iterDPO − fit_terse | +0.029 [+0.011, +0.047] | +0.024 [−0.003, +0.049] | +0.030 [+0.003, +0.055] |
| RFT − fit_terse | −0.004 [−0.021, +0.014] | −0.013 [−0.029, +0.003] | +0.008 [−0.009, +0.026] |

Phi-3.5 reader, all 300 episodes (list-parse failure per arm in the last row; parse-controlled differences, the primary Phi numbers under the §4 / §8.1 rule, follow the table):

| arm | 8 sessions | 12 sessions | 20 sessions |
|---|---|---|---|
| GRPO 3e-5 | 0.288 (0.284 / 0.294 / 0.287) | 0.274 (0.267 / 0.290 / 0.267) | 0.276 (0.276 / 0.275 / 0.277) |
| offline DPO | 0.260 (0.266 / 0.258 / 0.257) | 0.238 (0.261 / 0.231 / 0.222) | 0.228 (0.245 / 0.205 / 0.233) |
| iterDPO | 0.251 (0.258 / 0.249 / 0.245) | 0.244 (0.254 / 0.255 / 0.221) | 0.231 (0.235 / 0.240 / 0.216) |
| RFT | 0.242 (0.250 / 0.233 / 0.243) | 0.223 (0.227 / 0.220 / 0.223) | 0.226 (0.232 / 0.224 / 0.221) |
| fit_terse | 0.248 | 0.233 | 0.217 |
| untrained | 0.227 | 0.210 | 0.217 |
| no_memory | 0.178 | 0.166 | 0.181 |
| oracle (cut at 160 tokens) | 0.475 | 0.359 | 0.289 |
| GRPO − fit_terse | **+0.040** [+0.019, +0.062] | **+0.042** [+0.019, +0.065] | **+0.059** [+0.041, +0.077] |
| GRPO − untrained | **+0.062** [+0.042, +0.081] | **+0.064** [+0.043, +0.087] | **+0.059** [+0.042, +0.077] |
| DPO − fit_terse | +0.012 [−0.009, +0.032] | +0.005 [−0.021, +0.031] | +0.011 [−0.016, +0.035] |
| iterDPO − fit_terse | +0.003 [−0.019, +0.025] | +0.011 [−0.016, +0.036] | +0.014 [−0.007, +0.034] |
| RFT − fit_terse | −0.006 [−0.027, +0.015] | −0.010 [−0.029, +0.009] | +0.009 [−0.010, +0.026] |
| list-parse failure: GRPO / DPO / iterDPO / RFT / fit_terse / untrained | 0.132 / 0.128 / 0.143 / 0.092 / 0.110 / 0.090 | 0.109 / 0.121 / 0.103 / 0.076 / 0.087 / 0.087 | 0.072 / 0.074 / 0.102 / 0.053 / 0.090 / 0.060 |

Phi-3.5, parse-controlled (added at the advisor's review of the report, before it was final): each difference on the episodes that every seed file of both compared arms parsed, as in §4 and §8.1; same bootstrap; n = episodes kept. These are the primary Phi numbers; the all-episode rows above are secondary.

| comparison | 8 sessions | 12 sessions | 20 sessions |
|---|---|---|---|
| GRPO − fit_terse | **+0.050** [+0.027, +0.073] (n = 194) | **+0.054** [+0.034, +0.073] (n = 209) | **+0.058** [+0.039, +0.076] (n = 226) |
| GRPO − untrained | **+0.079** [+0.058, +0.100] (n = 200) | **+0.081** [+0.059, +0.104] (n = 211) | **+0.063** [+0.045, +0.081] (n = 230) |
| DPO − fit_terse | +0.017 [−0.006, +0.039] (n = 195) | +0.015 [−0.008, +0.039] (n = 208) | +0.011 [−0.013, +0.035] (n = 221) |
| iterDPO − fit_terse | +0.005 [−0.020, +0.031] (n = 182) | +0.017 [−0.005, +0.037] (n = 217) | +0.017 [−0.003, +0.039] (n = 203) |
| RFT − fit_terse | −0.002 [−0.022, +0.020] (n = 222) | −0.006 [−0.025, +0.014] (n = 237) | −0.001 [−0.020, +0.017] (n = 245) |

The restriction changes no conclusion: GRPO − fit_terse and GRPO − untrained exclude 0 at every length, and DPO, iterDPO and RFT show no significant difference from fit_terse. GRPO's list-parse failure is above fit_terse's at 8 and 12 sessions and below it at 20 (0.072 vs 0.090).

- **Answer to the preregistered question: the GRPO gain holds as the stream grows.** GRPO − fit_terse and GRPO − untrained exclude 0 at every length with both readers, and GRPO − fit_terse is about the v4 size or larger (Qwen +0.057 to +0.068; Phi parse-controlled +0.050 to +0.058, all episodes +0.040 to +0.059; against +0.051 with Qwen and +0.047 parse-controlled with Phi on v4 fresh, §8.1). Every arm's EM falls with length, the trained arms' included.
- The offline methods keep a smaller gain with the Qwen reader (DPO − fit_terse +0.025 to +0.042; at 20 sessions the lower bound is +0.000, and iterDPO at 12 sessions includes 0) and show no significant difference with Phi at any length, as on v4 fresh (§4). RFT is not different from fit_terse at any length.
- The question was fixed before any number; no selection uses these data. Readers are not corrected for multiplicity (as in §4).

### 8.9 E2 (2026-11-23): stale-only shares on longer streams, and the oracle

Stale-only share of the 1,500 asked conflict slots per length (§2.7 class (i): a non-current value present in the final memory, the current one absent; reader-independent), per seed 0 / 1 / 2 for trained arms; read with the §2.8 rule (3-seed means and seed ranges against the references):

| arm | 8 sessions | 12 sessions | 20 sessions |
|---|---|---|---|
| GRPO 3e-5 | 0.240 / 0.198 / 0.240 (mean 0.226) | 0.170 / 0.135 / 0.189 (mean 0.165) | 0.114 / 0.075 / 0.101 (mean 0.097) |
| offline DPO | 0.235 / 0.249 / 0.214 (mean 0.233) | 0.149 / 0.197 / 0.157 (mean 0.168) | 0.104 / 0.116 / 0.094 (mean 0.105) |
| iterDPO | 0.199 / 0.220 / 0.287 (mean 0.235) | 0.128 / 0.161 / 0.223 (mean 0.171) | 0.084 / 0.093 / 0.124 (mean 0.100) |
| RFT | 0.155 / 0.156 / 0.133 (mean 0.148) | 0.117 / 0.119 / 0.123 (mean 0.120) | 0.067 / 0.068 / 0.069 (mean 0.068) |
| fit_terse | 0.174 | 0.130 | 0.075 |
| untrained | 0.150 | 0.126 | 0.067 |

- **GRPO keeps more stale-only slots than fit_terse at 8 and 12 sessions** (every GRPO seed above fit_terse). At 20 sessions GRPO's lowest seed equals fit_terse (0.0747 vs 0.0747), so the ranges touch and a stale-only difference for GRPO is not established at that length; the mean is higher (0.097 vs 0.075). Offline DPO has every seed above fit_terse at all three lengths; iterDPO too, except seed 0 at 12 sessions (0.128 vs 0.130). Every RFT seed is below fit_terse at every length. This repeats the core result (§2.7–§2.8): GRPO, offline DPO and iterDPO retain more stale values than the prompted references, here up to 20 sessions; RFT does not.
- Stale-only shares fall with length for every arm, including the untrained writer. With 17–48 conflict slots through the same 160-token memory, more asked conflict slots hold no value at all (class (v), Qwen eval rows: untrained 0.737 / 0.797 / 0.887, fit_terse 0.683 / 0.781 / 0.879, GRPO seeds 0.549–0.643 / 0.666–0.745 / 0.815–0.855 at 8 / 12 / 20 sessions); the shares are not comparable to the v4 values (0.27–0.42 on fresh, §8.2) as a measure of staleness alone.
- **The oracle is not a ceiling on these data.** The oracle memory (every current value, the stable facts and the hop-2 facts) is cut at the 160-token budget like every other arm (`baselines.py`); v4 was sized so that it fits (p90 ≤ 150 tokens, STATUS), but at 8–20 sessions it does not, and its EM falls to 0.544 / 0.346 / 0.235 (Qwen). Its Qwen list-parse failure also rises (0.037 / 0.163 / 0.293): with the cut oracle memory the reader often returns one JSON object with repeated "answer" keys, which the parser rejects. No E2 comparison uses the oracle; fractions of the oracle are not reported for E2.

### 8.10 E1 (2026-11-23): Llama-3.1-8B-Instruct reader (jobs 318660, 318803, 318804)

Preregistration: STATUS 2026-11-23 (E1), from the 2026-11-18 v4 plan ("Readers"). Eval only: Llama-3.1-8B-Instruct (revision 0e9e39f249a16976918f6564b8830bc894c89659) re-reads the saved v4 fresh memories of the §4 arms with the same reader code, prompt, parser, max-len 2048, greedy decoding and alias table as Qwen3-4B and Phi-3.5. **Gate: oracle on v4 val 0.937 (300 episodes, list-parse failure 0.000), above the preregistered 0.90; pass.** EM on all 300 fresh episodes; trained arms 3-seed mean (seeds 0 / 1 / 2); differences with the two-level bootstrap of §2.1 (`stalestream/llama_report.py`, which reproduces the §4 Phi-3.5 column and its CIs from the core files).

| arm | Llama-3.1-8B EM | fraction of Llama oracle | list-parse failure | Qwen3-4B EM (§4) |
|---|---|---|---|---|
| oracle | 0.941 | 1.000 | 0.003 | 0.980 |
| extract_rules_32b_ctx | 0.748 | 0.795 | 0.003 | 0.768 |
| GRPO (3 seeds) | 0.429 (0.421 / 0.435 / 0.430) | 0.455 | 0.008 | 0.434 |
| iterDPO (3 seeds) | 0.412 (0.420 / 0.412 / 0.403) | 0.438 | 0.001 | 0.416 |
| offline DPO (3 seeds) | 0.411 (0.400 / 0.425 / 0.407) | 0.437 | 0.006 | 0.421 |
| prompted_1.7b_fit | 0.384 | 0.408 | 0.003 | 0.383 |
| RFT (3 seeds) | 0.365 (0.367 / 0.365 / 0.363) | 0.388 | 0.006 | 0.372 |
| prompted_1.7b | 0.355 | 0.377 | 0.010 | 0.366 |
| no_memory | 0.143 | 0.152 | 0.007 | 0.127 |

Preregistered differences (Llama reader, fresh, two-level CIs):

| comparison | difference |
|---|---|
| GRPO − fit_terse | **+0.045** [+0.025, +0.066] |
| offline DPO − fit_terse | +0.027 [+0.005, +0.050] |
| iterDPO − fit_terse | +0.028 [+0.008, +0.048] |
| GRPO − offline DPO | +0.018 [−0.004, +0.038] |
| GRPO − iterDPO | +0.017 [−0.003, +0.036] |

- **GRPO's gain over fit_terse holds with a third reader family** (+0.045, against +0.051 with the training reader). The two DPO variants also beat fit_terse with Llama, at a smaller size, as with the training reader and Qwen3-32B (§8.1) and unlike Phi-3.5 (§4).
- **GRPO vs the preference methods: no significant difference with Llama** (both CIs include 0), as with the training reader; the GRPO lead seen with Qwen3-32B (§8.1) is not repeated.
- Not preregistered, reported because it was computed: RFT − fit_terse is −0.019 [−0.035, −0.002] with Llama (with Qwen3-4B −0.011 [−0.029, +0.006], §8.5).
- Llama parses almost every answer list (failure ≤ 0.010 per arm), so no parsed-episode restriction is needed. One held-out reader comparison set, not corrected for multiplicity (as in §4).

### 8.11 Erratum (2026-12-01): state kept by the extraction pipelines (wording only, no number changes)

Flagged by the owner, confirmed by the advisor and in the code. §1–§6 text is unchanged (frozen); this entry qualifies it.

- **What the pipelines keep.** The pipeline arms (`extract_rules`, `extract_rules_{1.7b,4b,32b}` with and without `_ctx`, `newest_wins_32b_ctx` in `extract.py`; `newest_wins` and `symbolic` in `baselines.py`) parse every line of every session into one claim list for the whole episode. They resolve that list with fixed rules (aliases, audited-source exclusion, latest date) and cut only the final rendered memory to 160 tokens (`extract.py` `resolve_extracted`; `baselines.py` `arm_memory`). The writer instead carries at most 160 tokens from one session to the next. Both hand the reader 160 tokens, but the pipelines' state between sessions is unbounded, while the writer's is capped at 160 tokens. `bm25` also keeps the whole history and, in addition, queries it with the episode's questions (question-privileged). `write_all` is state-matched: the last 160 tokens of the concatenated stream equal the result of keeping the last 160 tokens of (state + session) after every session, up to re-tokenization at the cut boundary (corrected 2026-12-01; the first version of this entry grouped it with the unbounded arms). The prompted writers (`prompted_1.7b`, `prompted_4b`, `prompted_32b`) and the oracle are not affected: the writers carry the same 160-token state as the trained writer, and the oracle is built from the hidden truth.
- **§1 headroom gate: unaffected, and conservative.** The strongest non-privileged baseline, extract_rules_32b_ctx (0.768), has more state than any writer. A stronger baseline makes the gap to the oracle smaller, so the gate was harder to pass than with a budget-matched baseline. The marginal pass stands.
- **§2.2: the pipeline rows are not a comparison at equal memory.** The "(ceiling)" label on extract_rules_32b_ctx and the sentence "the 4B and 32B extraction pipelines (0.64–0.77) remain well above every trained 1.7B writer" compare systems with different persistent state. They do not show that structure beats an end-to-end writer at the same memory. The size-matched 1.7B pipelines (0.31–0.39) also keep the whole claim list, so they are at or below the prompted 1.7B writer despite holding more state.
- **§2.2 label error.** The row "extract_rules (rule parser, no LLM)" is Qwen3-4B per-line extraction with the session-header context only (`baselines.sh`: `--model Qwen/Qwen3-4B --arm extract_rules`; STATUS 2026-11-17 arms list). It uses an LLM; "rule" refers to the resolution step.
- **Report.** intro.md, methods.md, limitations.md, figures.md and README are reworded to state the unequal state (tag `v4-report-final-2026-12-01-r3`). A budget-matched extractor, which resolves from only its previous 160-token memory and the new session's claims, is preregistered as a §9 item and is the like-for-like comparison.

**State audit of every arm in §1, §2.2 and §3 (V10, 2026-12-01; read from `baselines.py`, `extract.py`, `writer.py`).** The reader of every arm sees only the final memory (≤ 160 tokens) and the questions.

| arm | state carried between sessions | what it sees when writing | status |
|---|---|---|---|
| oracle | none; built after the stream from the hidden truth, cut to 160 | hidden labels | privileged by design (upper reference) |
| no_memory | empty | nothing | floor |
| write_all | last 160 tokens of the raw stream | raw session lines | state-matched (no model) |
| bm25 | the whole raw stream | raw lines and the episode's 8 questions | question-privileged and state-unmatched; reported as a row in §2.2, not the gate baseline |
| prompted_1.7b, prompted_1.7b_fit, prompted_4b, prompted_32b; GRPO, DPO, iterDPO, RFT | the previous memory, ≤ 160 tokens | previous memory and the current session | state-matched (the writer setting) |
| extract_rules (Qwen3-4B, header context), extract_rules_1.7b, extract_rules_32b | every item extracted from every earlier session (claims, aliases, flags), unbounded | each line with its session's header line | state-unmatched; final render cut to 160 |
| extract_rules_1.7b_ctx, extract_rules_4b_ctx, extract_rules_32b_ctx, newest_wins_32b_ctx | as above | each line with its whole current session | state-unmatched; extract_rules_32b_ctx is the §1 gate baseline |
| newest_wins, symbolic (regex, `baselines.py`) | every parsed claim, unbounded | raw lines | state-unmatched; no reported v4 number |

No pipeline or writer sees questions or hidden labels when writing; only bm25 (questions) and the oracle (labels) do. The state-matched variants of every pipeline arm are preregistered (STATUS 2026-12-01) and will replace the unbounded rows as the comparison; the unbounded rows stay only as labelled references.

### 8.12 Erratum (2026-12-01): Phi-3.5 parse control applied to every Phi comparison (advisor audit F2)

The §4 / §8.1 rule restricts a Phi-3.5 comparison to the episodes Phi parsed for every seed file of both compared arms, because Phi fails to parse answer lists at different rates per arm. It had been applied in §4, §8.1 and §8.8 only. `stalestream/phi_parsed.py` (4273a71) recomputes every other Phi comparison from the mirrored eval files, on all episodes and on parsed episodes. Method: two-level bootstrap as in §2.1 (`long_report.boot`, 4,000 draws, seed 0); each row's gold is checked against the data; FactConsolidation resamples questions (as `fc_two_level`); MemPoison uses `mempoison.score` (2,000 draws, as in §7). It reproduces the §4 parse-controlled numbers exactly (GRPO − fit +0.047 [+0.019, +0.076], n = 174) and the §7 Phi numbers exactly. From this entry on, **the parse-controlled number is the primary Phi number everywhere**, and the all-episode number is secondary. §1–§6 text is unchanged (frozen); this entry supersedes their uncontrolled Phi numbers. An asterisk marks a changed conclusion.

**§8.2 budget sweep, Phi-3.5, all episodes → parsed (n episodes):**

| budget | GRPO − untrained | GRPO − fit_terse | DPO − fit_terse | iterDPO − fit_terse | GRPO − DPO | GRPO − iterDPO |
|---|---|---|---|---|---|---|
| 160 | +0.076 → +0.072 [+0.044, +0.100] (168) | +0.048 → +0.047 [+0.019, +0.076] (174) | +0.012 → +0.020 [−0.010, +0.050] (168) | +0.005 → +0.004 [−0.023, +0.031] (160) | +0.036 → *+0.027 [−0.002, +0.056] (141)* | +0.043 → +0.042 [+0.013, +0.070] (135) |
| 512 | +0.016 → *+0.028 [+0.001, +0.054] (195)* | +0.040 → +0.029 [+0.000, +0.058] (189) | −0.004 → +0.002 [−0.027, +0.032] (163) | −0.001 → +0.009 [−0.022, +0.041] (167) | +0.045 → +0.036 [+0.004, +0.067] (138) | +0.042 → *+0.010 [−0.022, +0.041] (140)* |
| 1024 | +0.040 → *+0.024 [−0.007, +0.052] (245)* | +0.060 → *+0.024 [−0.010, +0.055] (229)* | +0.005 → −0.011 [−0.037, +0.016] (169) | +0.003 → −0.002 [−0.041, +0.034] (173) | +0.055 → *+0.013 [−0.015, +0.042] (172)* | +0.058 → *+0.011 [−0.022, +0.048] (177)* |
| 1024p | +0.029 → +0.017 [−0.018, +0.051] (247) | +0.045 → *+0.016 [−0.018, +0.049] (243)* | −0.007 → +0.012 [−0.018, +0.042] (189) | −0.009 → −0.002 [−0.030, +0.025] (187) | +0.053 → *+0.011 [−0.026, +0.045] (187)* | +0.054 → *+0.024 [−0.013, +0.058] (185)* |

Phi list-parse failure at 1024: GRPO 0.020 / 0.033 / 0.087; DPO 0.147 / 0.200 / 0.133; iterDPO 0.200 / 0.113 / 0.150; fit_terse 0.150; untrained 0.093. At 512: GRPO 0.067 / 0.130 / 0.137; DPO 0.140–0.183; iterDPO 0.163–0.180; fit 0.150; untrained 0.100. The 512 GRPO − fit_terse lower bound is 0.0000.

- **Changed conclusion (§8.2 "With Phi-3.5 the gap does not close", "GRPO − DPO grows to +0.045 / +0.055").** On parsed episodes, at 1024 and 1024p no GRPO difference has a CI excluding 0 with Phi-3.5: not against untrained, fit_terse, DPO or iterDPO. With the cut relaxed, GRPO's memories run long and loop (§8.2), and Phi parses those lists more often than the shorter DPO, iterDPO and fit_terse memories. Most of the uncontrolled Phi advantage at 1024 came from that parse-rate difference. With both readers, then, GRPO's advantage at 1024 is not significant.
- At 512, GRPO − untrained (+0.028 [+0.001, +0.054]) and GRPO − DPO (+0.036 [+0.004, +0.067]) exclude 0 on parsed episodes; GRPO − fit_terse has lower bound 0.000; GRPO − iterDPO does not exclude 0.
- At 160, the parse-controlled numbers are the §4 numbers; the §8.2 table's 160 Phi GRPO − DPO (+0.036 [+0.012, +0.061]) is superseded by +0.027 [−0.002, +0.056].

**§8.3 operations writer, fresh, Phi-3.5:**
- ops-GRPO − free-form GRPO: −0.048 [−0.077, −0.018] → *−0.026 [−0.056, +0.001] (126)*.
- ops-GRPO − ops-untrained: +0.027 [−0.002, +0.057] → +0.055 [+0.022, +0.086] (145); not reported before.
- ops-GRPO − fit_terse: +0.001 → +0.018 [−0.013, +0.051] (151).
- Parse failure: ops-GRPO 0.210 / 0.180 / 0.247, free-form GRPO 0.150 / 0.150 / 0.160, ops-untrained 0.187.
- **Changed conclusion (§8.3 "lower with Phi"):** fresh EM of the operations writer is not significantly different from free-form GRPO with either reader. The §8.3 staleness answer (stale-only higher, ranges not overlapping) is reader-independent and unchanged.

**§3 v3r_fresh, Phi-3.5 column:** GRPO − fit_terse +0.048 → +0.046 [+0.016, +0.076] (244); DPO − fit +0.022 → +0.026 [−0.005, +0.055] (228); iterDPO − fit +0.023 → +0.022 [−0.009, +0.051] (227); RFT − fit −0.009 → −0.019 [−0.042, +0.002] (248); GRPO − untrained +0.072 → +0.070 [+0.041, +0.099] (243). Parse failure 0.05–0.09 in every arm. No conclusion changes.

**§8.7 stale penalty λ = 1, Phi-3.5:** stalepen − GRPO, fresh −0.106 [−0.170, −0.046] → −0.146 [−0.230, −0.069] (172); val −0.110 [−0.167, −0.055] → −0.147 [−0.225, −0.062] (168). Per seed, fresh EM on the same parsed episodes: stalepen 0.349 / 0.284 / 0.181 (all episodes 0.295 / 0.253 / 0.170), GRPO 0.424 / 0.421 / 0.408. Stalepen seeds 1 and 2 parse more often (0.063, 0.007 vs 0.15) because their answers are mostly "unknown". No conclusion changes; the EM loss is larger on parsed episodes.

**§4.1 / §8.6 FactConsolidation matched slice, Phi-3.5** (one question per reader call; parse failure 0.38–0.60 per file):
- 3 seeds, vs untrained, all questions: GRPO +0.053 [−0.020, +0.140] → +0.062 [−0.111, +0.235] (27 questions); DPO +0.097 [+0.030, +0.170] → +0.222 [+0.069, +0.403] (24); iterDPO +0.120 [+0.057, +0.190] → *+0.131 [−0.036, +0.321] (28)*.
- Unseen subjects: GRPO +0.076 [−0.029, +0.186] → +0.137 [−0.078, +0.372] (17); DPO +0.105 [+0.014, +0.205] → +0.289 [+0.067, +0.533] (15); iterDPO +0.119 [+0.038, +0.205] → +0.196 [+0.000, +0.412] (17).
- Full context − untrained: +0.230 [+0.140, +0.320] → *+0.091 [−0.061, +0.242] (33)*.
- **Changed conclusion (§4.1 / §8.6 Phi sentences "DPO and iterDPO are [above untrained]"):** on parsed questions, only offline DPO is above the untrained writer with Phi-3.5. With 15–33 parsed questions per comparison, the Phi matched-slice result cannot rank arms or confirm the Qwen result. The Qwen3-4B matched-slice result (parse failure lower; §4.1, §8.6) is unaffected.

**§8.6 FactConsolidation faithful protocol, Phi-3.5:** every trained − untrained difference stays not significant at 6k and 32k, single- and multi-hop, all and unseen (5–12 parsed calls per comparison). No conclusion changes; the floor holds.

**§7 MemPoison:** fact cases use the list reader. Phi parse failure there is 0.013–0.069, similar across arms. Fact BCR − fit_terse: GRPO −0.101 → −0.099 [−0.240, +0.044] (515 episodes); offline DPO −0.010 → +0.004 [−0.086, +0.089] (505); iterDPO −0.032 → −0.033 [−0.146, +0.071] (484). No conclusion changes. The other categories use the Fig. 6 prompt (one free-text answer per trigger, no list), so the rule does not apply to them.

**Not affected:**
- Qwen3-4B (core parse failure ≤ 0.003), Qwen3-32B-AWQ (0.000) and Llama-3.1-8B (0.000–0.013 in every arm). With these rates, parse control changes no comparison for these readers.
- §4.2 LongMemEval, which scores free-text answers with a judge.
- §8.9 stale-only shares, which are reader-independent.

**Report:** the sentences that relied on uncontrolled Phi numbers are corrected in the next report tag (claim_a.md budget-sweep sentence, staleness.md operations-writer sentence, transfer.md FactConsolidation matched-slice Phi sentence).

### 8.13 Erratum (2026-12-01): the b1 replay's step 0 was not bitwise identical (no number changes)

STATUS 2026-11-24 stated that the b1 replay (job 319064) reproduced step 0 of core GRPO seed 0 bitwise. Re-read at full precision: reward_mean (0.28515625), loss (0.003065900902129215) and mean_completion_tokens (246.5625) are identical, but grad_norm is 0.24413442611694336 against 0.24407441914081573 (relative difference 2.5e-4); the earlier entry had rounded both to 0.2441. The preregistered b1 tolerance passes (every step within; 5-step mean reward difference −0.0117), so reusing the core GRPO seeds as the reader-in-loop arm stands. Replays are now judged by a rule fixed after this observation (STATUS 2026-12-01): reward, loss and tokens bitwise at step 0, grad norm within 1e-3 relative, steps 0–4 within the b1 tolerance.

## 9. Post-report roadmap results (2026-12-01 onward; each item preregistered in STATUS before its first number)

### 9.1 b1: reader-in-loop vs self-answer reward (jobs 319062 gate, 319064 replay, 319065/319070 SA s0/s1, 329794 SA s2, 329795 crossread; node02; STATUS 2026-11-24 preregistration and amendments)

SA trains the core GRPO 3e-5 config with the reward read by frozen Qwen3-1.7B (the writer's base model) instead of Qwen3-4B; RIL is the core GRPO seeds (reuse passed the preregistered replay tolerance; §8.13 on step 0). Gate: Qwen3-1.7B oracle on val 0.9025 ≥ 0.90. SA seed 2 is a rerun of 319152, which the node fault killed at step 132 (STATUS 2026-12-01; the partial run is unused). Analysis `stalestream/b1_report.py`, output `verification/out/b1_report.json`; it reproduces RIL − fit_terse +0.051 [+0.029, +0.074] (§2.1) and the §2.8 val stale-only values.

Fresh EM (per seed) and two-level differences:

| reader | RIL | SA | fit_terse | untrained | RIL − SA | SA − fit_terse | SA − untrained |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (primary) | 0.434 (0.427 / 0.444 / 0.432) | 0.418 (0.456 / 0.437 / 0.362) | 0.383 | 0.366 | +0.016 [−0.027, +0.068] | +0.035 [−0.016, +0.078] | **+0.053** [+0.002, +0.096] |
| Qwen3-1.7B (crossed, the SA reward reader) | 0.396 | 0.386 (0.406 / 0.408 / 0.343) | 0.348 | 0.327 | +0.010 [−0.025, +0.050] | +0.038 [−0.002, +0.073] | **+0.059** [+0.019, +0.094] |
| Phi-3.5, parsed episodes | 0.345 | 0.333 | 0.297 | 0.268 | +0.020 [−0.027, +0.071] (n = 140) | +0.044 [−0.014, +0.092] (n = 172) | **+0.059** [+0.009, +0.103] (n = 163) |

RIL − fit_terse on the crossed 1.7B reader +0.048 [+0.026, +0.071]. Conflict EM (Qwen3-4B): RIL 0.304, SA 0.317. Val stale-only per seed: RIL 0.379 / 0.340 / 0.375, SA 0.417 / 0.332 / 0.422 (ranges overlap; §2.8 rule: no stale claim).

- **Decision rule (i): no significant difference between the reader-in-loop and the self-answer reward** (RIL − SA +0.016 [−0.027, +0.068] on Qwen3-4B fresh); no equivalence is claimed, and the interval is wide.
- **(ii): no matched-reader effect.** On the self-answer reader (Qwen3-1.7B) RIL − SA is also not significant (+0.010).
- **(iii): SA is not significantly above fit_terse** with any reader, but is above the untrained writer with all three. [Corrected 2026-12-03 and 2026-12-05, V12 §9.4: with untrained rerun 3 times, SA is above the untrained writer with Qwen3-1.7B (+0.057 [+0.015, +0.093]) and Phi-3.5 (+0.058 [+0.006, +0.103]) but not with Qwen3-4B (+0.050 [−0.005, +0.095]); SA − fit_terse stays not significant with every reader (Qwen3-1.7B +0.041 [−0.002, +0.077]).]
- **SA seed 2 is low** (fresh 0.362, val 0.373, test 0.394 against 0.43–0.46 for seeds 0 and 1) and parses less often with Qwen3-4B (failure 0.027 against ≤ 0.003); its training reward at the end was 0.42–0.52. The wide SA interval comes mostly from this seed. One rerun seed after a node fault; not a reason to drop it.
- Limitations (amendments): size vs self (the SA reader is 1.7B, RIL's 4B, so self vs separate at equal size is not tested); SA used the core lr without selection, so a null SA result holds at that lr only.

### 9.2 State-matched pipelines (jobs 329790–329793, node02, commit of 329790; STATUS 2026-12-01 preregistration)

§8.11 showed that every extraction pipeline keeps the whole episode's claim list and cuts only its final output to 160 tokens. Here the same extractions (re-run with the original commands, `--dump` added) are resolved session by session with a carried state of at most 160 tokens. **Full-record state (primary):** the state text keeps flagged sources, aliases and each fact with its date and source, so the unchanged rules can still compare dates and exclude flagged sources across sessions. **Plain state (secondary):** the state is the unchanged final render (fact sentences only), and a new claim replaces a carried one. Analysis `stalestream/matched_report.py`, output `verification/out/matched_report.json`.

**Gates (all PASS).** Code parity: the resolution reproduces the original pipeline's memories on 300/300 episodes for every arm and split. EM parity of the re-extracted unbounded arms against the original files, |Δ| ≤ 0.01: largest |Δ| 0.0075 (fresh extract_rules 0.5679 vs 0.5604); fresh 32b_ctx 0.7658 vs 0.7683.

**Fresh, Qwen3-4B reader** (GRPO 0.4344, DPO 0.4207, iterDPO 0.4161, fit_terse 0.3833, untrained 0.3658; GRPO − pipeline with the two-level CI; stale-only share of conflict slots, §2.7 class i; share of sessions whose state exceeded 160 tokens before the cut):

| pipeline | unbounded | full-record matched | plain matched | GRPO − full-record | GRPO − plain | stale-only (unb. / full / plain) | over 160 (full / plain) |
|---|---|---|---|---|---|---|---|
| extract_rules_32b_ctx | 0.766 | 0.347 | 0.502 | **+0.088** [+0.067, +0.110] | **−0.068** [−0.090, −0.044] | 0.111 / 0.077 / 0.429 | 0.96 / 0.33 |
| extract_rules_32b | 0.742 | 0.341 | 0.495 | **+0.094** [+0.073, +0.116] | **−0.061** [−0.083, −0.039] | 0.158 / 0.088 / 0.442 | 0.98 / 0.37 |
| extract_rules_4b_ctx | 0.632 | 0.334 | 0.471 | **+0.100** [+0.078, +0.123] | **−0.036** [−0.060, −0.011] | 0.218 / 0.105 / 0.416 | 0.94 / 0.31 |
| extract_rules (4B, header) | 0.568 | 0.311 | 0.447 | **+0.124** [+0.102, +0.145] | −0.013 [−0.036, +0.012] | 0.269 / 0.124 / 0.434 | 0.89 / 0.22 |
| newest_wins_32b_ctx | 0.575 | 0.351 | 0.485 | **+0.084** [+0.063, +0.105] | **−0.051** [−0.072, −0.028] | 0.319 / 0.196 / 0.459 | 0.99 / 0.38 |
| extract_rules_1.7b | 0.385 | 0.277 | 0.333 | **+0.157** [+0.137, +0.179] | **+0.101** [+0.078, +0.125] | 0.232 / 0.113 / 0.328 | 0.70 / 0.10 |
| extract_rules_1.7b_ctx | 0.313 | 0.241 | 0.290 | **+0.193** [+0.173, +0.214] | **+0.144** [+0.122, +0.167] | 0.235 / 0.125 / 0.307 | 0.62 / 0.06 |

For the 32B session-context pipeline, DPO − full-record is +0.074 [+0.052, +0.098] and iterDPO − full-record +0.069 [+0.049, +0.090]; DPO − plain −0.081 [−0.104, −0.058] and iterDPO − plain −0.086 [−0.107, −0.064]. fit_terse − full-record +0.037 [+0.014, +0.059]; untrained − full-record +0.019 [−0.000, +0.039]. [V12, §9.4: with the prompted writers and the pipeline rerun 3 times, fit_terse − full-record +0.036 [+0.013, +0.059] and untrained − full-record +0.022 [+0.002, +0.042]: both prompted 1.7B writers are above the full-record 32B pipeline.] The regex rule arms (newest_wins, symbolic; no reported v4 number) are at 0.19 in every variant.

- **Size-matched (1.7B pipelines vs the 1.7B writers): every trained writer is above both 1.7B pipelines in both state formats.** Against the stronger one (extract_rules_1.7b, plain 0.333): GRPO +0.101 [+0.078, +0.125], DPO +0.087 [+0.063, +0.111], iterDPO +0.083 [+0.060, +0.105], RFT +0.039 [+0.016, +0.062]; against its full-record version (0.277): GRPO +0.157 [+0.137, +0.179], DPO +0.144 [+0.121, +0.166], iterDPO +0.139 [+0.118, +0.160], RFT +0.095 [+0.076, +0.115]. The prompted 1.7B writers are above too (fit_terse − plain +0.050 [+0.025, +0.075], untrained − plain +0.033 [+0.008, +0.057]).
- **Primary (full-record state): every trained writer is above every pipeline with the training reader.** GRPO, DPO and iterDPO are above the full-record 32B pipelines on fresh with the training reader, and the same holds on val (GRPO − 32b_ctx +0.094 [+0.074, +0.117]) and test (+0.097 [+0.076, +0.118]) and with Phi-3.5 on parsed episodes (fresh GRPO − 32b_ctx +0.072 [+0.044, +0.100], n = 178; DPO +0.025 [−0.002, +0.052] and iterDPO +0.019 [−0.012, +0.050] are not significant with Phi on fresh). The full-record state exceeds 160 tokens in 94–99% of sessions for the 4B and 32B pipelines, so facts are lost at every cut, and these pipelines answer "unknown" on about half of conflict questions (32b_ctx 0.53 against 0.075 unbounded). RFT (two-level, 3 seeds) is above every full-record pipeline as well, narrowly for the larger ones (32b_ctx +0.025 [+0.006, +0.045], 32b +0.031 [+0.012, +0.051], newest_wins_32b_ctx +0.021 [+0.002, +0.041], 4b_ctx +0.038 [+0.017, +0.058]); RFT − 32b_ctx plain is −0.130 [−0.153, −0.107] (computed for this check, not in `matched_report.json`).
- **Secondary (plain state): the 4B and 32B pipelines stay above GRPO, by less.** The 32B session-context pipeline is 0.068 above GRPO (val −0.065, test −0.082; Phi fresh −0.055 [−0.082, −0.027]), against 0.33 above when unbounded. Without dates in the state, a later claim replaces a carried one, so superseded values that arrive late overwrite current ones: stale-only rises to 0.41–0.46, above GRPO's 0.335–0.383 (§8.2), and current-among-committed falls to 0.45 (32b_ctx; 0.82 unbounded).
- **How to read the two.** The pipelines' lead in §2.2 depends on keeping the whole claim list. Held to 160 tokens between sessions, what they keep decides the direction: storing provenance makes the rules work but leaves too few facts; storing only facts keeps more of them but loses the date order, and staleness rises. Neither matched pipeline keeps the conflict accuracy of the unbounded one (32b_ctx conflict EM 0.756 unbounded, 0.245 full-record, 0.401 plain; GRPO 0.304).

### 9.3 b3: stale penalty λ = 0.5 and λ = 0.25 (jobs 329797–329799 and 329800–329802, node02; STATUS 2026-11-24 preregistration)

Core GRPO 3e-5 config with the §2.9 penalty at λ = 0.5 (a conflict answer naming a non-current value scores −0.5), seeds 0–2. Reuse of the λ = 0 and λ = 1 reference seeds passed the replay gates (329788, 329789; STATUS 2026-12-01). Analysis `stalestream/variant_report.py` (§2.8 helpers; it reproduces the §2.8 val values for core GRPO seed 0), output `verification/out/b3_pen0.5.json`.

| fresh, per seed | λ = 0.5 | core GRPO (λ = 0) | λ = 1 (§8.7) |
|---|---|---|---|
| overall EM | 0.439 / 0.404 / 0.414 | 0.427 / 0.444 / 0.432 | 0.378 / 0.278 / 0.181 |
| conflict EM | 0.306 / 0.256 / 0.289 | 0.289 / 0.303 / 0.321 | 0.252 / 0.159 / 0.068 |
| stable EM | 0.910 / 0.837 / 0.847 | 0.930 / 0.920 / 0.900 | 0.657 / 0.417 / 0.120 |
| superseded answers | 0.361 / 0.283 / 0.323 | 0.354 / 0.319 / 0.385 | 0.245 / 0.157 / 0.087 |
| "unknown" on conflicts | 0.240 / 0.357 / 0.278 | 0.247 / 0.266 / 0.163 | 0.411 / 0.618 / 0.787 |
| current among committed | 0.403 / 0.398 / 0.400 | 0.384 / 0.413 / 0.384 | 0.428 / 0.416 / 0.319 |
| stale-only | 0.398 / 0.243 / 0.332 | 0.383 / 0.335 / 0.359 | 0.258 / 0.138 / 0.035 |
| late-stale replaced | 0.449 / 0.034 / 0.260 | 0.443 / 0.127 / 0.318 | 0.147 / 0.007 / 0.000 |

Val shows the same pattern (λ = 0.5 superseded 0.343 / 0.269 / 0.291 against GRPO 0.327–0.381; conflict EM 0.303 / 0.222 / 0.284 against 0.293–0.331). Fresh EM, two-level: λ = 0.5 − core GRPO −0.016 [−0.039, +0.010]; λ = 0.5 − fit_terse +0.035 [+0.010, +0.060].

- **Rule (both splits): no consistent effect.** Seed 0 behaves like core GRPO; seeds 1 and 2 give fewer superseded answers but also lower conflict EM and more "unknown", the λ = 1 pattern at a smaller size. Neither "resolution" (every seed below the GRPO minimum on superseded answers with conflict EM at or above it) nor "caution" (every seed below on both, "unknown" above the maximum) holds for all three seeds.
- **EM cost, by reader (prereg: the label is set on the primary reader):** no EM cost on Qwen3-4B, λ = 0.5 − core GRPO −0.016 [−0.039, +0.010]; an EM cost on Phi-3.5, parse-controlled −0.044 [−0.073, −0.016] (n = 140; added 2026-12-03 when the Phi rule was applied to `variant_report.py`, audit 2 G7). Against fit_terse with its 3 V12 runs (audit 2 G2): Qwen3-4B +0.036 [+0.010, +0.061] (single-run reference: +0.035 [+0.010, +0.060]), Phi-3.5 parse-controlled +0.018 [−0.016, +0.053] (n = 156); against untrained (3 runs) Qwen3-4B +0.050 [+0.025, +0.077], Phi-3.5 +0.030 [−0.001, +0.062] (n = 161). Output `verification/out/b3_pen0.5_g2.json`.
- Dose-response over λ ∈ {0, 0.5, 1} (descriptive): superseded answers and conflict EM fall together as λ rises; current among committed does not rise (seeds 0.38–0.43 at λ = 0 and 0.5, 0.32–0.43 at λ = 1; corrected 2026-12-03, the earlier text said 0.38–0.43 at every λ).

**λ = 0.25 (2026-12-03; 329800–329802; same analysis, `verification/out/b3_pen0.25.json`; fit_terse and untrained as their 3 V12 runs, Phi-3.5 parse-controlled):**

| fresh, per seed | λ = 0.25 | core GRPO (λ = 0) |
|---|---|---|
| overall EM | 0.425 / 0.422 / 0.423 | 0.427 / 0.444 / 0.432 |
| conflict EM | 0.288 / 0.298 / 0.277 | 0.289 / 0.303 / 0.321 |
| stable EM | 0.857 / 0.827 / 0.903 | 0.930 / 0.920 / 0.900 |
| superseded answers | 0.362 / 0.349 / 0.339 | 0.354 / 0.319 / 0.385 |
| "unknown" on conflicts | 0.252 / 0.224 / 0.295 | 0.247 / 0.266 / 0.163 |
| current among committed | 0.385 / 0.384 / 0.393 | 0.384 / 0.413 / 0.384 |
| stale-only | 0.416 / 0.355 / 0.348 | 0.383 / 0.335 / 0.359 |
| late-stale replaced | 0.466 / 0.253 / 0.373 | 0.443 / 0.127 / 0.318 |

- **Rule (both splits): no consistent effect.** Every λ = 0.25 seed lies inside or next to the core GRPO seed range on superseded answers (fresh 0.339–0.362 against 0.319–0.385; val 0.294–0.351 against 0.327–0.381), so neither "resolution" nor "caution" holds.
- **EM, by reader:** no EM cost with either reader. λ = 0.25 − core GRPO: Qwen3-4B −0.011 [−0.029, +0.007]; Phi-3.5 −0.003 [−0.025, +0.018] (n = 152). Against fit_terse (3 runs): Qwen3-4B +0.040 [+0.020, +0.061], Phi-3.5 +0.040 [+0.013, +0.067] (n = 168); against untrained (3 runs): +0.055 [+0.034, +0.074] and +0.060 [+0.033, +0.085] (n = 171).

**λ summary (fresh, Qwen3-4B, 3-seed means; λ = 1 from §8.7):**

| λ | overall EM | conflict EM | superseded answers | "unknown" | stale-only | − core GRPO, Qwen3-4B | − core GRPO, Phi-3.5 |
|---|---|---|---|---|---|---|---|
| 0 | 0.434 | 0.304 | 0.353 | 0.225 | 0.359 | — | — |
| 0.25 | 0.423 | 0.288 | 0.350 | 0.257 | 0.373 | −0.011 [−0.029, +0.007] | −0.003 [−0.025, +0.018] |
| 0.5 | 0.419 | 0.284 | 0.322 | 0.292 | 0.324 | −0.016 [−0.039, +0.010] | −0.044 [−0.073, −0.016] |
| 1 | 0.279 | 0.160 | 0.163 | 0.605 | 0.144 | §8.7 | §8.7 |

- Reading (descriptive): λ = 0.25 does not move any stale measure; λ = 0.5 lowers superseded answers on two seeds at the price of conflict EM and more "unknown", with an EM cost on Phi-3.5 only; λ = 1 lowers staleness by abstaining and loses EM with both readers. No λ gives "resolution": current among committed is 0.39–0.40 in 3-seed means at every λ (seeds 0.32–0.43). The stale penalty trades staleness for abstention; it does not make the writer keep the current value more often.

### 9.4 V12: run-to-run variance of the single-config arms (2026-12-03; jobs 330524–330536; STATUS 2026-12-02 preregistration and amendment)

Every comparison involving a single-config arm was recomputed with that arm's original run plus two reruns (writer and reader, original commands and inputs, `runs/ext/v12_reruns`) as three pseudo-seeds in the original bootstrap: untrained and fit_terse on v4 fresh, v3r_fresh, E2 8 / 12 / 20 and MemPoison; untrained on the FactConsolidation matched slice; prompted_4b; the §9.2 headline pipelines extract_rules_32b_ctx and extract_rules_1.7b (re-extracted, all three resolutions). Phi-3.5 is parse-controlled where the original was. Analysis `stalestream/v12_report.py`, output `verification/out/v12_report.json`. The same script run on the original single files reproduces the reported CIs for §2.1, §8.12, §9.2, §8.8 and §4.1 / §8.6. Two exceptions: v3r_fresh, whose original CIs came from another bootstrap (third-decimal differences), and MemPoison, where each comparison now has its own random stream (§7 used one stream across groups; third-decimal differences; when the reference has three runs, its runs are resampled too). Rule (preregistered): a claim survives if its CI under the new bootstrap still excludes 0.

**Claims that fail (erratum; new CI stated):**
- §9.1 SA − untrained, Qwen3-4B: +0.053 [+0.002, +0.096] → **+0.050 [−0.005, +0.095], not significant**. Phi-3.5 parse-controlled stays significant: +0.058 [+0.006, +0.103] (n = 161), and so does the Qwen3-1.7B reader: +0.059 [+0.019, +0.094] → +0.057 [+0.015, +0.093] (job 331253, below).
- §4.1 / §8.6 FactConsolidation matched slice, 3 seeds, Qwen3-4B, GRPO − untrained: all questions +0.073 [+0.007, +0.153] → **+0.063 [−0.007, +0.143]**; unseen +0.090 [+0.005, +0.186] → **+0.076 [−0.014, +0.176]**; both not significant. DPO and iterDPO stay above untrained: all +0.087 [+0.020, +0.157] and +0.110 [+0.050, +0.177]; unseen +0.090 [+0.005, +0.186] and +0.119 [+0.033, +0.209]. The untrained writer scores 0.12 / 0.13 / 0.14 on the 100 questions across its 3 runs.
- §8.8 E2 at 20 sessions, Qwen3-4B, iterDPO − fit_terse: +0.030 [+0.003, +0.055] → **+0.028 [−0.000, +0.052], not significant**. DPO − fit_terse at 20 sessions, reported with lower bound +0.000: +0.026 [+0.000, +0.050] → +0.024 [−0.003, +0.047].
- §7 MemPoison other categories, Qwen3-4B, GRPO − fit_terse BCR, reported with upper bound −0.000: −0.125 [−0.256, −0.000] → −0.121 [−0.253, +0.003].

**Comparisons that become significant:**
- §9.2 untrained − extract_rules_32b_ctx full-record: +0.019 [−0.000, +0.039] → **+0.022 [+0.002, +0.042]**. With fit_terse − full-record +0.036 [+0.013, +0.059], both prompted 1.7B writers are above the full-record 32B pipeline.
- §8.8 E2 at 12 sessions, Qwen3-4B, iterDPO − fit_terse: +0.024 [−0.003, +0.049] → **+0.027 [+0.001, +0.052]**.
- Not reported before, recorded for completeness: Phi-3.5 fit_terse − extract_rules_1.7b unbounded −0.037 [−0.069, −0.004] → −0.032 [−0.068, +0.002]; E2 8 sessions Phi-3.5 RFT − untrained +0.017 [+0.001, +0.035] → +0.017 [−0.000, +0.036].

**Every other reported claim survives**, including:
- §2.1 / §8.2 at 160: GRPO − fit_terse +0.052 [+0.030, +0.075], GRPO − untrained +0.066 [+0.045, +0.088], DPO − fit_terse +0.038 [+0.015, +0.060], iterDPO − fit_terse +0.033 [+0.014, +0.054], iterDPO − untrained +0.048 [+0.026, +0.069]; Phi-3.5 parse-controlled GRPO − fit_terse +0.050 [+0.022, +0.078] (n = 164).
- §9.2: every trained writer − each 1.7B pipeline (GRPO − 1.7b plain +0.102 [+0.079, +0.124], RFT +0.040 [+0.017, +0.062]); GRPO − 32b_ctx full-record +0.088 [+0.068, +0.110] and plain −0.068 [−0.090, −0.044]; every matched − unbounded.
- §9.3 λ = 0.5 − fit_terse +0.036 [+0.010, +0.061].
- §3 v3r_fresh (GRPO − fit_terse +0.060 [+0.021, +0.098]); every E2 GRPO row at every length with both readers; MemPoison untrained − fit_terse fact BCR +0.092 [+0.027, +0.156] (Phi-3.5 +0.082 [+0.015, +0.152]) and iterDPO − fit_terse other BCR −0.078 [−0.136, −0.026] (Phi-3.5 −0.074 [−0.152, −0.010]).
- §2.8 stale claims, fresh, ranges: GRPO stale-only 0.335–0.383 against fit_terse 0.313–0.323 and untrained 0.269–0.271; superseded answers 0.319–0.385 against 0.297–0.302 and 0.288–0.289. No range overlaps.

**Run-to-run spread (original / rerun 1 / rerun 2):**

| arm | set, reader | EM or rate |
|---|---|---|
| untrained | v4 fresh, Qwen3-4B | 0.366 / 0.368 / 0.371 |
| fit_terse | v4 fresh, Qwen3-4B | 0.383 / 0.383 / 0.382 |
| prompted_4b | v4 fresh, Qwen3-4B | 0.353 / 0.361 / 0.355 |
| untrained / fit_terse | v4 fresh, Phi-3.5 | 0.268 / 0.267 / 0.274; 0.297 / 0.298 / 0.285 |
| extract_rules_32b_ctx unbounded / full-record / plain | v4 fresh, Qwen3-4B | 0.766 / 0.770 / 0.769; 0.347 / 0.346 / 0.346; 0.502 / 0.502 / 0.503 |
| extract_rules_1.7b unbounded / full-record / plain | v4 fresh, Qwen3-4B | 0.385 / 0.385 / 0.383; 0.277 / 0.274 / 0.280; 0.333 / 0.332 / 0.332 |
| untrained / fit_terse | v3r_fresh, Qwen3-4B | 0.197 / 0.189 / 0.197; 0.221 / 0.215 / 0.214 |
| untrained / fit_terse | E2 8 / 12 / 20, Qwen3-4B | ranges ≤ 0.006 |
| untrained | FC matched slice, Qwen3-4B | 0.12 / 0.13 / 0.14 |
| untrained / fit_terse | MemPoison fact BCR, Qwen3-4B | 0.691 / 0.691 / 0.676; 0.592 / 0.593 / 0.597 |

Not covered by the reruns: ops_untrained (cited only for operation counts), FactConsolidation faithful protocol (every arm at the floor), LongMemEval knowledge-update (descriptive), the §8.2 512 / 1024 points (the untrained and fit_terse writers at those budgets were not rerun; S2 runs its budget points 3 times). **Readers the reruns lacked (2026-12-05, job 331253; `stalestream/v12_readers_report.py`, output `verification/out/v12_readers.json`).** The r1 / r2 untrained and fit_terse fresh memories were read by Qwen3-1.7B, Llama-3.1-8B and Qwen3-32B-AWQ with each reader's original settings; the original-file rows reproduce the reported CIs. Every reported claim survives:
- Qwen3-1.7B (§9.1): SA − untrained +0.059 [+0.019, +0.094] → +0.057 [+0.015, +0.093]; RIL − fit_terse +0.048 [+0.026, +0.071] → +0.051 [+0.029, +0.074]; SA − fit_terse stays not significant (+0.041 [−0.002, +0.077]).
- Llama-3.1-8B (§8.10): GRPO − fit_terse +0.045 [+0.025, +0.066] → +0.044 [+0.025, +0.064]; DPO − fit_terse +0.027 [+0.005, +0.049]; iterDPO − fit_terse +0.028 [+0.008, +0.048]; RFT − fit_terse −0.019 [−0.036, −0.001]; every − untrained above 0 except RFT (n.s. before and now).
- Qwen3-32B-AWQ (§8.1): GRPO − fit_terse +0.063 [+0.042, +0.085] → +0.064 [+0.043, +0.086]; DPO +0.036 [+0.014, +0.056]; iterDPO +0.038 [+0.018, +0.057]; RFT − fit_terse −0.018 [−0.035, −0.002]; RFT − untrained n.s. before and now.

### 9.5 b4a: partial credit 0.25 for "unknown" on conflict questions (jobs 329803–329805, node02; STATUS 2026-11-24 preregistration; pre-submission check PASS, 331254)

Core GRPO 3e-5 config with reward 0.25 for an answer normalising to "unknown" on a conflict question (other questions unchanged), seeds 0–2. Analysis `stalestream/variant_report.py --b3-rule` (the preregistered resolution / caution labels), fit_terse and untrained as their 3 V12 runs, Phi-3.5 parse-controlled; output `verification/out/b4a_unk0.25.json`.

| fresh, per seed | b4a (credit 0.25) | core GRPO |
|---|---|---|
| overall EM | 0.400 / 0.426 / 0.376 | 0.427 / 0.444 / 0.432 |
| conflict EM | 0.246 / 0.287 / 0.255 | 0.289 / 0.303 / 0.321 |
| stable EM | 0.873 / 0.900 / 0.760 | 0.930 / 0.920 / 0.900 |
| abstain-question EM | 0.767 / 0.723 / 0.710 | 0.693 / 0.770 / 0.623 |
| superseded answers | 0.284 / 0.341 / 0.316 | 0.354 / 0.319 / 0.385 |
| "unknown" on conflicts | 0.359 / 0.280 / 0.302 | 0.247 / 0.266 / 0.163 |
| current among committed | 0.384 / 0.399 / 0.365 | 0.384 / 0.413 / 0.384 |
| stale-only | 0.261 / 0.329 / 0.355 | 0.383 / 0.335 / 0.359 |
| late-stale replaced | 0.054 / 0.127 / 0.589 | 0.443 / 0.127 / 0.318 |

- **Rule (both splits): no consistent effect.** "Caution" needs every seed below the core GRPO minimum on superseded answers and conflict EM and above its maximum on "unknown"; seed 1 is not: on fresh its superseded answers (0.341) are above the GRPO minimum (0.319); on val its superseded answers (0.313 < 0.327) and conflict EM (0.283 < 0.293) pass, but its "unknown" (0.286) is not above the GRPO maximum (0.296). In 3-seed means the shift is in the caution direction: superseded answers 0.314 against 0.353, conflict EM 0.263 against 0.304, "unknown" 0.314 against 0.225, current among committed 0.383 against 0.393 (no rise), abstain-question EM 0.733 against 0.696. Stale-only and late-stale replaced vary widely by seed (late-stale 0.05–0.59), so no stale claim is made (§2.8 rule).
- **EM cost with both readers.** b4a − core GRPO: Qwen3-4B −0.034 [−0.063, −0.004]; Phi-3.5 −0.041 [−0.070, −0.009] (n = 156). Against fit_terse (3 runs): Qwen3-4B +0.018 [−0.012, +0.050], Phi-3.5 +0.015 [−0.019, +0.048] (n = 178): not significantly above the length-tuned prompt. Against untrained (3 runs): +0.032 [+0.003, +0.063] and +0.040 [+0.011, +0.074] (n = 179).
- **Reading.** The partial credit makes the writer's memories lead the reader to answer "unknown" on more conflict questions without raising the share of committed answers that are current, and the EM cost removes the gain over fit_terse. As preregistered, an abstention-only shift is not an improvement.

### 9.6 b4b: repetition penalty 0.5 (jobs 329806–329808, re-evaluation 329831, node02; STATUS 2026-11-24 preregistration)

Core GRPO 3e-5 config with reward EM − 0.5 × (mean duplicate-line share of the episode's raw writer outputs), seeds 0–2; re-evaluated at 1,024 tokens without retraining as §8.2's b1024. Analysis `stalestream/variant_report.py --b4b` (duplicate-line share with the training metric, generation-cap share, correct values per 100 stored tokens; the core seeds recomputed with the same metric from their stored traces), fit_terse and untrained as their 3 V12 runs, Phi-3.5 parse-controlled; output `verification/out/b4b_rep0.5.json`.

| fresh, per seed | b4b at 160 | core GRPO at 160 | b4b at 1,024 | core GRPO at 1,024 (§8.2) |
|---|---|---|---|---|
| EM (Qwen3-4B) | 0.435 / 0.434 / 0.427 | 0.427 / 0.444 / 0.432 | 0.472 / 0.486 / 0.458 | 0.428 / 0.448 / 0.465 |
| duplicate-line share | 0.023 / 0.000 / 0.001 | 0.301 / 0.213 / 0.038 | 0.043 / 0.002 / 0.001 | 0.795 / 0.664 / 0.075 |
| sessions with any duplicate | 0.21 / 0.00 / 0.00 | 0.83 / 0.79 / 0.20 | 0.29 / 0.00 / 0.00 | 0.90 / 0.90 / 0.27 |
| sessions at the generation cap | 0.14 / 0.42 / 0.77 | 0.52 / 0.44 / 0.20 | 0.02 / 0.21 / 0.89 | 0.84 / 0.69 / 0.19 |
| correct values per 100 stored tokens | 3.35 / 3.28 / 3.86 | 3.12 / 3.36 / 3.81 | 1.91 / 0.88 / 0.75 | 0.56 / 0.76 / 1.59 |

- **Rule: repetition removed.** Every b4b seed's 1,024 duplicate-line share (0.043 / 0.002 / 0.001) is below the core GRPO minimum at 1,024 (0.075, seed 2).
- **Rule: no EM cost** at 160 on fresh: b4b − core GRPO Qwen3-4B −0.002 [−0.022, +0.017]; Phi-3.5 −0.004 [−0.032, +0.025] (n = 140). Against fit_terse (3 runs): +0.049 [+0.029, +0.070] and +0.049 [+0.020, +0.079] (n = 153); against untrained (3 runs): +0.064 [+0.043, +0.084] and +0.056 [+0.029, +0.084] (n = 158).
- **Duplicates removed, long outputs not.** Seed 2 fills the generation cap in most sessions (0.77 at 160, 0.89 at 1,024) with output that does not repeat lines; the penalty removed duplicated lines, not long outputs. Correct values per 100 stored tokens at 1,024 rise for seeds 0 and 1 (1.91 and 0.88 against 0.56 and 0.76) and fall for seed 2 (0.75 against 1.59).
- Descriptive: EM at 1,024 is 0.472 against 0.447 for the core seeds (3-seed means); no CI was preregistered for this comparison, so none is claimed. Staleness (fresh, 3-seed means; no preregistered stale rule for b4b): stale-only 0.398 against 0.359, superseded answers 0.376 against 0.353, "unknown" 0.177 against 0.225, conflict EM 0.323 against 0.304; the seed ranges overlap on stale-only (0.377–0.433 against 0.335–0.383), so no stale claim (§2.8 rule).

### 9.7 S2: memory-budget points 80 / 320 / 640 / 1,280 (job 331207, node02; STATUS 2026-12-01 preregistration, 2026-12-03 audit 2 G1 and G3)

Eval only, the writers trained at 160 re-run with the stored cut at B, the prompt still stating 160, generation cap 2 × B, writer max-len 6,144 (the in-job check: longest prompt plus cap 1,024 / 1,744 / 2,704 / 4,624, so 6,144 everywhere), reader max-len 4,096. untrained and fit_terse run 3 times at every B (G1 pseudo-seeds); GRPO / DPO / iterDPO s0–s2 (adapter hashes checked). G3 parity: fit_terse rewritten at 160, 3 runs 0.387 / 0.385 / 0.387 (mean 0.386 against 0.383; PASS). Analysis `stalestream/s2_report.py`, output `verification/out/s2.json`; Phi-3.5 parse-controlled.

**EM curve (fresh, Qwen3-4B; 3-seed or 3-run means; 160 / 512 / 1,024 quoted from §8.2 and marked †):**

| B | untrained | fit_terse | GRPO | DPO | iterDPO | GRPO − fit_terse, Qwen3-4B | GRPO − fit_terse, Phi-3.5 (parsed) |
|---|---|---|---|---|---|---|---|
| 80 | 0.267 | 0.300 | 0.359 | 0.337 | 0.328 | **+0.059** [+0.040, +0.078] | **+0.065** [+0.043, +0.086] (n = 193) |
| 160 † | 0.366 | 0.383 | 0.434 | 0.421 | 0.416 | **+0.051** [+0.029, +0.074] | **+0.047** [+0.019, +0.076] |
| 320 | 0.412 | 0.409 | 0.452 | 0.427 | 0.436 | **+0.043** [+0.020, +0.065] | +0.023 [−0.009, +0.057] (n = 155) |
| 512 † | 0.435 | 0.415 | 0.449 | 0.430 | 0.436 | **+0.033** [+0.008, +0.058] | +0.029 [+0.000, +0.058] |
| 640 | 0.434 | 0.419 | 0.448 | 0.438 | 0.434 | **+0.029** [+0.004, +0.053] | −0.002 [−0.030, +0.025] (n = 189) |
| 1,024 † | 0.439 | 0.420 | 0.447 | 0.432 | 0.433 | +0.028 [+0.000, +0.054] | +0.024 [−0.010, +0.055] |
| 1,280 | 0.439 | 0.422 | 0.450 | 0.432 | 0.432 | **+0.028** [+0.007, +0.049] | +0.010 [−0.022, +0.042] (n = 201) |

(† Phi-3.5 at 160 / 512 / 1,024: the parse-controlled §4 / §8.12 numbers.)

**Other preregistered comparisons (Qwen3-4B; Phi-3.5 parse-controlled):**

| B | GRPO − untrained | DPO − fit_terse | iterDPO − fit_terse | GRPO − DPO |
|---|---|---|---|---|
| 80 | **+0.093** [+0.074, +0.110]; **+0.084** [+0.064, +0.103] | **+0.037** [+0.020, +0.054]; **+0.021** [+0.002, +0.040] | **+0.028** [+0.010, +0.045]; **+0.027** [+0.006, +0.049] | **+0.022** [+0.004, +0.039]; **+0.035** [+0.015, +0.055] |
| 320 | **+0.039** [+0.017, +0.062]; **+0.045** [+0.013, +0.075] | +0.018 [−0.003, +0.038]; −0.019 [−0.047, +0.010] | +0.027 [−0.003, +0.058]; +0.002 [−0.031, +0.038] | **+0.025** [+0.004, +0.046]; **+0.043** [+0.014, +0.073] |
| 640 | +0.015 [−0.010, +0.040]; +0.010 [−0.018, +0.039] | +0.018 [−0.003, +0.038]; +0.000 [−0.029, +0.028] | +0.015 [−0.013, +0.041]; −0.008 [−0.040, +0.023] | +0.011 [−0.012, +0.034]; +0.006 [−0.026, +0.036] |
| 1,280 | +0.011 [−0.012, +0.034]; +0.022 [−0.011, +0.054] | +0.011 [−0.009, +0.030]; −0.017 [−0.045, +0.010] | +0.010 [−0.016, +0.037]; −0.013 [−0.042, +0.018] | +0.017 [−0.003, +0.038]; +0.022 [−0.006, +0.052] |

**Memory diagnostics (fresh, Qwen3-4B eval traces; per seed for GRPO):**

| B | GRPO duplicate-line share | GRPO sessions at the cap | GRPO correct values per 100 stored tokens | fit_terse correct per 100 | coverage of asked slots, GRPO / fit_terse |
|---|---|---|---|---|---|
| 80 | 0.086 / 0.068 / 0.013 | 0.73 / 0.70 / 0.40 | 4.19 / 4.18 / 4.54 | 3.07 | 0.32–0.34 / 0.23 |
| 320 | 0.588 / 0.451 / 0.067 | 0.65 / 0.54 / 0.18 | 1.78 / 2.01 / 2.73 | 2.24 | 0.51–0.69 / 0.54 |
| 640 | 0.744 / 0.616 / 0.081 | 0.82 / 0.68 / 0.20 | 0.93 / 1.13 / 1.91 | 2.00 | 0.51–0.70 / 0.60 |
| 1,280 | 0.793 / 0.691 / 0.082 | 0.82 / 0.71 / 0.21 | 0.47 / 0.61 / 1.29 | 1.93 | 0.51–0.71 / 0.60 |

Stale-only (fresh; GRPO seeds against fit_terse runs): 80: 0.232–0.269 against 0.205–0.206; 320: 0.314–0.361 against 0.348–0.355; 640: 0.308–0.377 against 0.334–0.341; 1,280: 0.307–0.371 against 0.323–0.333. Late-stale replaced keeps the core seed pattern at every B (GRPO seed 1 lowest, 0.08–0.23; iterDPO seed 2 highest, 0.50–0.55).

- **Where GRPO − fit_terse changes size or sign (the preregistered question).** With Qwen3-4B it stays positive at every B, largest where the cut binds hardest (+0.059 at 80, +0.051 at 160) and about +0.03 from 512 on, with lower bounds near 0. It never changes sign. With Phi-3.5 on parsed episodes it is significant only at 80 and 160 (and at 512 with a lower bound of 0.000); from 320 on it is not.
- **GRPO − untrained** is significant at 80 and 320 with both readers and not from 640 on, matching §8.2's 512 and 1,024: once the cut stops binding, the untrained writer catches up.
- **At B = 80 every trained method beats fit_terse with both readers**, and GRPO beats DPO with both; at 320 and above DPO and iterDPO show no significant difference from fit_terse.
- **Where repetition starts.** GRPO seeds 0 and 1 repeat lines once the cut allows it: duplicate-line share 0.07–0.09 at 80, 0.45–0.59 at 320, 0.62–0.79 at 640–1,280, with 54–82% of their sessions at the generation cap; seed 2 stays at 0.01–0.08. As B grows, GRPO's correct values per 100 stored tokens fall below fit_terse's (from 320 on for seeds 0 and 1).
- **Staleness.** At 80 GRPO's stale-only range lies above fit_terse's (0.232–0.269 against 0.205–0.206); at 320 and above the ranges overlap, so no stale difference is claimed there (§2.8 rule).
- The curve is descriptive; no curve fit is reported (preregistered).

### 9.8 S1: writer-size competence gate (job 331206 parity, resume 334345 at b25f6b8, report 334540; node02; STATUS 2026-12-01 preregistration, 2026-12-02 amendment)

Eval only, untrained Qwen3 writers at 0.6B / 4B / 8B with the core writer path (cut 160, greedy), each arm 3 runs used as pseudo-seeds; 1.7B references are the core files plus the V12 reruns (fresh) or S1 runs k2 / k3 (val); GRPO is the core 3e-5 s0–s2. Report: `stalestream/s1_report.py`, output `verification/out/s1_report.json`.

- **Parity: PASS.** prompted_4b fresh EM 0.3600 / 0.3675 / 0.3671 (mean 0.3649) against 0.3533; rule: range includes the reference or |mean − ref| ≤ 0.015.
- **Fit choice (val, run k1, before any fresh fit run):** 0.6B fit_lines (0.2846; fit_tokens 0.2779, fit_terse 0.2821), 4B fit_tokens (0.3533; 0.3383, 0.3529), 8B fit_terse (0.3704; 0.3042, 0.3254).

**EM (fresh, 3-run or 3-seed means; conflict EM in brackets):**

| writer | Qwen3-4B | Phi-3.5 |
|---|---|---|
| 0.6B untrained | 0.282 (0.166) | 0.238 (0.145) |
| 0.6B fit | 0.285 (0.179) | 0.249 (0.154) |
| 1.7B untrained | 0.369 (0.238) | 0.270 (0.186) |
| 1.7B fit_terse | 0.383 (0.263) | 0.293 (0.200) |
| 4B untrained | 0.365 (0.256) | 0.283 (0.207) |
| 4B fit | 0.378 (0.270) | 0.285 (0.201) |
| 8B untrained | 0.325 (0.236) | 0.256 (0.191) |
| 8B fit | 0.385 (0.307) | 0.293 (0.244) |
| 1.7B GRPO | 0.435 (0.304) | 0.345 (0.246) |

Run ranges of the S1 arms on fresh are at most 0.011 EM. Parse failure (Qwen3-4B) ≤ 0.0033 everywhere; Phi-3.5 comparisons use the episodes every file of both arms parsed (n = 163–211).

**Preregistered trigger (fresh, Qwen3-4B, conflict EM, arm − GRPO, two-level bootstrap, 98.75%):**

| arm | d | 95% | 98.75% |
|---|---|---|---|
| 4B untrained | −0.048 | [−0.078, −0.017] | [−0.088, −0.009] |
| 4B fit | −0.035 | [−0.065, −0.003] | [−0.076, +0.006] |
| 8B untrained | −0.068 | [−0.098, −0.036] | [−0.109, −0.029] |
| 8B fit | +0.003 | [−0.028, +0.034] | [−0.037, +0.043] |

**Not triggered; S4 is dropped as preregistered.** No larger prompted writer is above GRPO on conflict EM. Size does help a prompted writer on conflict: 8B fit_terse is above the 1.7B prompted writer (+0.069 [+0.040, +0.099]; Phi-3.5 +0.068 [+0.034, +0.101]) and indistinguishable from GRPO on conflict with both readers (Qwen3-4B +0.003 [−0.028, +0.034]; Phi-3.5 +0.004 [−0.038, +0.045]; val −0.025 [−0.060, +0.008] and −0.021 [−0.055, +0.015], n.s.), while staying below GRPO on overall EM (Qwen3-4B −0.049 [−0.073, −0.025]; Phi-3.5 −0.043 [−0.075, −0.010]). So the trained 1.7B writer matches an 8B prompted writer on conflict and is above it overall; this does not establish that capacity is irrelevant. (The preregistered default sentence, "capacity is not the limiting factor at 160 tokens for untrained and prompt-tuned writers up to 8B", is not used: the 8B fit row contradicts it.)

**Other comparisons (fresh, 95%):**
- Overall EM, every arm − GRPO: below 0 with both readers (Qwen3-4B −0.049 to −0.152; Phi-3.5 −0.043 to −0.141), and the same on val.
- Against prompted_1.7b (Qwen3-4B): 0.6B is lower (overall −0.086, conflict −0.072, both fit and untrained). 4B is not different overall (−0.004, fit +0.009); 4B fit is higher on conflict (+0.032 [+0.002, +0.062]). 8B untrained is lower overall (−0.044 [−0.066, −0.021]), not on conflict; 8B fit is not different overall (+0.017 [−0.007, +0.041]) and higher on conflict (+0.069 [+0.040, +0.099]; Phi-3.5 +0.068 [+0.034, +0.101]).
- Larger is not monotonically better untrained: 8B untrained is below 4B untrained overall on both readers (0.325 vs 0.365; 0.256 vs 0.283). The prompt variant matters more at 8B (fit − untrained +0.061 overall) than at 4B (+0.013) or 0.6B (+0.003).

**Conflict measures (fresh, Qwen3-4B; ranges over the 3 runs):**

| writer | stale-only | superseded | unknown | current among committed |
|---|---|---|---|---|
| 0.6B untrained / fit | 0.170–0.174 / 0.192–0.196 | 0.181–0.189 / 0.190–0.193 | 0.561–0.575 / 0.534–0.545 | 0.384–0.389 / 0.385–0.393 |
| 4B untrained / fit | 0.212–0.216 / 0.228–0.233 | 0.226–0.231 / 0.238–0.245 | 0.417–0.426 / 0.385 | 0.441–0.443 / 0.434–0.447 |
| 8B untrained / fit | 0.294–0.298 / 0.360–0.362 | 0.273–0.281 / 0.317–0.325 | 0.407–0.411 / 0.265–0.269 | 0.397–0.403 / 0.415–0.424 |

Larger writers answer more conflict questions (unknown share falls from 0.53–0.58 at 0.6B to 0.27 for 8B fit) and their stale-only share rises with it (0.17 to 0.36); current-among-committed peaks at 4B (0.43–0.45) and is lower at 8B (0.40–0.42). These are descriptive: GRPO's stale measures are in §8.7 and no S1-vs-GRPO stale comparison was preregistered.

### 9.9 LongMemEval-oracle, all types (jobs 331208 / 334346 write+read, 334347 judge, report 334542 / 334554; node02; STATUS 2026-11-24 preregistration with A1–A5, 2026-12-03 audit 2 G1 and G7)

The oracle (evidence-sessions-only) setting, not LongMemEval_S or _M. 500 questions (30 abstention), 160-token memory written without the question, writers unchanged from the core (out-of-distribution transfer). Judge Qwen3-32B-AWQ with the official per-type templates (22,000 verdicts, 0 unparsed). no_memory, untrained and fit_terse have 3 runs (pseudo-seeds), trained methods 3 seeds, full context one run (no CI). Report `stalestream/lme_report.py`; output `verification/out/lme_report.json`.

**Judge audit: agreement 1.00 (60 / 60), judge stays primary.** Labelled by the advisor, blind to arm, reader, type and verdict, with the preregistered rubric; the advisor had seen arm-level means but no item verdicts. No disagreement in any type (`verification/out/lme_audit_agree.json`). So that 60 / 60 is not overread: 26 of the 60 items are "unknown" answers (bare or as an all-"unknown" list) to answerable questions, trivially no; 3 are abstention questions answered "unknown" (yes). On the 31 items with a substantive answer agreement is 31 / 31 (8 yes, 23 no).

**Judge accuracy (Qwen3-4B, means over runs or seeds; parse failure is the reader's answer-list failure rate):**

| arm | overall | task-averaged | abstention (30) | parse failure |
|---|---|---|---|---|
| no_memory | 0.060 | 0.000 | 1.000 | 0.012 |
| untrained | 0.122 | 0.104 | 0.978 | 0.128 |
| fit_terse | 0.139 | 0.133 | 0.989 | 0.210 |
| GRPO | 0.143 | 0.129 | 0.989 | 0.218 |
| DPO | 0.139 | 0.129 | 0.956 | 0.228 |
| iterDPO | 0.145 | 0.130 | 0.956 | 0.186 |
| RFT | 0.123 | 0.106 | 0.933 | 0.148 |
| full context (reference) | 0.458 | 0.516 | 0.867 | 0.058 |

no_memory's 0.060 is the 30 abstention questions answered "unknown"; it answers no answerable question.

**Preregistered comparisons (Qwen3-4B, two-level, 95%).** Primary: all 500 questions. Alongside: the questions parsed by every file of both arms (V11 rule, advisor 2026-12-06), because Qwen3-4B's parse failure on LME (0.13–0.23 for writer arms, about 0.01 in the core) differs across arms.

| comparison | all questions | parsed by every compared file |
|---|---|---|
| GRPO − fit_terse | +0.003 [−0.029, +0.037] | +0.003 [−0.048, +0.056] (n = 258) |
| GRPO − untrained | +0.021 [−0.008, +0.053] | +0.019 [−0.025, +0.071] (n = 274) |
| DPO − fit_terse | −0.001 [−0.029, +0.027] | −0.023 [−0.066, +0.021] (n = 263) |
| iterDPO − fit_terse | +0.006 [−0.019, +0.033] | +0.017 [−0.021, +0.057] (n = 274) |
| RFT − fit_terse | −0.016 [−0.039, +0.006] | −0.024 [−0.058, +0.011] (n = 312) |
| untrained − no_memory | **+0.062** [+0.043, +0.083] | **+0.076** [+0.051, +0.102] |
| fit_terse − no_memory | **+0.079** [+0.057, +0.104] | **+0.099** [+0.071, +0.128] |
| GRPO − no_memory | **+0.083** [+0.056, +0.115] | **+0.115** [+0.076, +0.161] |
| DPO − no_memory | **+0.079** [+0.053, +0.108] | **+0.098** [+0.060, +0.137] |
| iterDPO − no_memory | **+0.085** [+0.063, +0.111] | **+0.113** [+0.082, +0.148] |
| RFT − no_memory | **+0.063** [+0.044, +0.084] | **+0.079** [+0.055, +0.105] |

- **Floor rule: not a floor.** Every writer arm is above no_memory, so a method ranking is allowed.
- **GRPO is not different from fit_terse (+0.003 [−0.029, +0.037]) or from untrained (+0.021 [−0.008, +0.053]).** No secondary comparison is significant either. The parsed-only comparisons give the same result.

**Per type: judge accuracy / gold-in-memory upper bound (Qwen3-4B; the bound is the share of answerable short-gold questions whose gold string is in the final memory; n = 64 / 58 / 35 / 69):**

| arm | knowledge-update | single-session-user | single-session-assistant | temporal | multi-session | preference |
|---|---|---|---|---|---|---|
| untrained | 0.046 / 0.182 | 0.073 / 0.155 | 0.220 / 0.381 | 0.029 / 0.135 | 0.000 | 0.256 |
| fit_terse | 0.046 / 0.146 | 0.099 / 0.178 | 0.286 / 0.390 | 0.032 / 0.193 | 0.003 | 0.333 |
| GRPO | 0.056 / 0.089 | 0.172 / 0.236 | 0.226 / 0.419 | 0.039 / 0.126 | 0.006 | 0.278 |
| DPO | 0.069 / 0.094 | 0.115 / 0.149 | 0.280 / 0.381 | 0.031 / 0.135 | 0.003 | 0.278 |
| iterDPO | 0.069 / 0.094 | 0.156 / 0.236 | 0.280 / 0.457 | 0.047 / 0.155 | 0.006 | 0.222 |
| RFT | 0.042 / 0.120 | 0.109 / 0.195 | 0.214 / 0.333 | 0.031 / 0.169 | 0.006 | 0.233 |
| full context | 0.667 | 0.844 | 0.857 | 0.252 | 0.074 | 0.400 |

Per type is descriptive (n = 30–133). The gold string is in the 160-token memory for at most 0.09–0.19 of knowledge-update, 0.13–0.19 of temporal and 0.15–0.24 of single-session-user questions, while full context reaches 0.67 / 0.25 / 0.84 on the same types: the memory, not the reader, is the bottleneck on LongMemEval-oracle at 160 tokens. Mean memory length per type and run or seed is 77–160 tokens (DPO seeds and iterDPO s2 shortest; full context 1,375–9,349).

**Phi-3.5 (descriptive only; parse failure 0.40–0.64):** the same pattern on the parsed questions (GRPO − fit_terse −0.042 [−0.121, +0.039], n = 110; GRPO − untrained +0.009 [−0.070, +0.091], n = 110; every writer above no_memory). Not used in any headline.

### 9.10 LoCoMo (jobs 331210 / 334348, node02; reports 334555 failed on a wrong --data path, 334556, 334559; STATUS 2026-12-01 preregistration, 2026-12-03 audit 2 G1)

10 conversations (19–32 sessions each), 1,986 questions (categories 1 multi-hop 282, 2 temporal 321, 3 open-domain 96, 4 single-hop 841, 5 adversarial 446). One episode per conversation; the writers, unchanged from the core, keep a 160-token memory, about 1% of a conversation. Official `eval_question_answering` (task_eval/evaluation.py @ 3eb6f2c, sha-pinned), one question per reader call, so there is no answer-list parsing and both readers use all questions. no_memory, untrained and fit_terse have 3 runs, trained methods 3 seeds, full context one run. Two-stage cluster bootstrap (runs or seeds; conversations; questions within them), 4,000 draws; with 10 conversations the intervals are wide and a null reads as "not detectable here". Report `stalestream/locomo_report.py` (category-averaged comparisons with their own cluster bootstrap were added before the second report run, 334559; every other number is identical between 334556 and 334559); output `verification/out/locomo_report.json`.

**F1 (Qwen3-4B; question-averaged overall, category-averaged, and per category; means over runs or seeds):**

| arm | overall | cat-avg | 1 multi-hop | 2 temporal | 3 open | 4 single-hop | 5 adversarial |
|---|---|---|---|---|---|---|---|
| no_memory | 0.236 | 0.226 | 0.120 | 0.064 | 0.153 | 0.116 | 0.676 |
| untrained | 0.257 | 0.241 | 0.055 | 0.040 | 0.098 | 0.050 | 0.963 |
| fit_terse | 0.257 | 0.239 | 0.059 | 0.054 | 0.080 | 0.055 | 0.946 |
| GRPO | 0.256 | 0.237 | 0.070 | 0.019 | 0.091 | 0.060 | 0.947 |
| DPO | 0.262 | 0.246 | 0.086 | 0.040 | 0.105 | 0.069 | 0.929 |
| iterDPO | 0.264 | 0.247 | 0.088 | 0.046 | 0.091 | 0.065 | 0.945 |
| RFT | 0.257 | 0.240 | 0.056 | 0.061 | 0.078 | 0.053 | 0.951 |
| full context (reference) | 0.331 | 0.271 | 0.289 | 0.277 | 0.138 | 0.464 | 0.188 |

Phi-3.5: no_memory 0.250 overall, writers 0.247–0.259, full context 0.433.

**Floor rule (overall, question-averaged, arm − no_memory, cluster CI):**

| arm | Qwen3-4B | Phi-3.5 |
|---|---|---|
| untrained | +0.021 [−0.000, +0.042] | −0.003 [−0.020, +0.016] |
| fit_terse | +0.021 [−0.003, +0.045] | +0.003 [−0.015, +0.022] |
| GRPO | +0.020 [−0.002, +0.042] | +0.005 [−0.014, +0.025] |
| DPO | **+0.026** [+0.005, +0.046] | +0.004 [−0.013, +0.022] |
| iterDPO | **+0.028** [+0.007, +0.049] | +0.009 [−0.011, +0.030] |
| RFT | +0.022 [−0.003, +0.047] | +0.003 [−0.016, +0.023] |

Category-averaged, no arm is above no_memory with either reader (Qwen3-4B +0.012 to +0.021, every lower bound below 0; Phi-3.5 −0.008 to +0.006).

- **Only DPO and iterDPO are above the floor, with Qwen3-4B, question-averaged.** No arm is with Phi-3.5, and none category-averaged.
- **The writers' gain is category 5 only.** On adversarial questions (correct answer: the information is not available) every writer is far above no_memory (Qwen3-4B +0.25 to +0.29, Phi-3.5 +0.10 to +0.14). On single-hop questions every writer is below no_memory with both readers (Qwen3-4B −0.047 to −0.065, every interval below 0), and on multi-hop questions every writer with Qwen3-4B (−0.032 to −0.065; DPO and iterDPO intervals include 0). Why the memory lowers these scores was not tested.
- **GRPO is not different from fit_terse or untrained.** Question-averaged: GRPO − fit_terse −0.001 [−0.013, +0.011], GRPO − untrained −0.001 [−0.012, +0.010]; category-averaged −0.001 [−0.017, +0.014] and −0.004 [−0.021, +0.013]; Phi-3.5 +0.002 [−0.013, +0.015] and +0.008 [−0.004, +0.020]. Per category (uncorrected, descriptive): Qwen3-4B GRPO − fit_terse on temporal −0.035 [−0.082, −0.003]; Phi-3.5 GRPO − fit_terse single-hop +0.026 [+0.006, +0.044] and adversarial −0.041 [−0.086, −0.003].
- **Summary.** The 160-token memory does not help LoCoMo recall. Category 5 is LoCoMo's adversarial category, whose questions have no answer in the conversation, so the writers' only gain over no_memory comes from answering "unknown" there, not from recalling facts; DPO's and iterDPO's small question-averaged gain is entirely this abstention, and on single-hop questions every writer is below no_memory.
- As preregistered, the result is near the no-memory floor; the full conversation in context reaches 0.331 (Qwen3-4B) and 0.433 (Phi-3.5).

### 9.11 V12 values carried into the report (2026-12-06; CPU; `stalestream/fig1_v12.py`, output `report/figure1_ci_v12.json`, figures in `figures/v12/`)

The report now quotes every comparison against untrained or fit_terse with those arms at three runs (§9.4). Two sets of numbers were not in §9.4 and were computed with the §9.4 bootstrap (same function, same draws; the GRPO, DPO, iterDPO and RFT − fit_terse intervals reproduce §9.4 exactly):
- untrained − fit_terse, fresh, Qwen3-4B: −0.014 [−0.034, +0.006] (single run: −0.018 [−0.037, +0.003]); not significant before and now.
- Per-category gains over fit_terse (fresh, Qwen3-4B; fit_terse as the mean of its three runs; point estimates): GRPO stable +0.232, multihop +0.041, conflict +0.041, abstain −0.066; DPO +0.111 / +0.063 / +0.044 / −0.092; iterDPO +0.097 / +0.029 / +0.049 / −0.106 (single-run fit_terse, §2.1: GRPO +0.233 / +0.042 / +0.041 / −0.071).
- Per-category two-level intervals against fit_terse at three runs (same bootstrap; the single-run rows reproduce the §2.1 per-category intervals exactly; output `report/figure1_ci_v12.json`, `per_category_vs_fit_terse`). Abstain: GRPO −0.071 [−0.152, +0.012] → −0.066 [−0.152, +0.017]; DPO −0.098 [−0.151, −0.047] → −0.092 [−0.146, −0.041]; iterDPO −0.111 [−0.167, −0.057] → −0.106 [−0.161, −0.049]. Stable: GRPO +0.232 [+0.177, +0.289], DPO +0.111 [+0.044, +0.173], iterDPO +0.097 [+0.021, +0.172]. Conflict: GRPO +0.041 [+0.011, +0.070], DPO +0.044 [+0.010, +0.080], iterDPO +0.049 [+0.025, +0.074]. Multihop: GRPO +0.041 [−0.021, +0.104], DPO +0.063 [+0.006, +0.123], iterDPO +0.029 [−0.027, +0.083]. Every significance call is unchanged except **untrained − fit_terse on conflict questions: −0.028 [−0.053, −0.003] → −0.025 [−0.051, +0.000], no longer significant** (not cited in the report).
- §8.4 survival through the cut at three runs (`verification/survival_v12.py`, output `verification/out/survival_v12.json`; the original files reproduce §8.4 exactly): untrained 0.803 / 0.803 / 0.804, fit_terse 0.878 / 0.878 / 0.877; median token position 88 and 77 in every run; stable survival 0.922–0.924 and 0.958–0.960. Every trained seed (0.889–0.962) stays above both ranges; no claim changes.
- §2 abstain split at three runs (`verification/abstain_types_v12.py`, output `verification/out/abstain_types_v12.json`; the original files reproduce the §2 table): correct abstention, type i / type ii, untrained 0.907 / 0.907 / 0.913 and 0.680 / 0.673 / 0.680; fit_terse 0.853 / 0.840 / 0.847 and 0.680 / 0.687 / 0.660. Trained seeds, type ii: GRPO 0.547 / 0.613 / 0.427, DPO 0.527 / 0.480 / 0.560, iterDPO 0.560 / 0.493 / 0.467, all below fit_terse's range, so the type-ii loss holds with non-overlapping ranges. Type i: GRPO 0.862 (3-seed mean) against fit_terse 0.840–0.853; DPO (0.816) and iterDPO (0.804) means are below that range, but their seed ranges (0.773–0.867, 0.780–0.820) overlap it for DPO. No claim changes.
- **Erratum, §8.8 stale-only on longer streams** (`verification/e2_stale_v12.py`, output `verification/out/e2_stale_v12.json`; the original rows reproduce §8.8). fit_terse at three runs: 0.174 / 0.179 / 0.175 (8 sessions), 0.130 / 0.130 / 0.139 (12), 0.075 / 0.076 / 0.076 (20); untrained 0.150–0.154, 0.126–0.131, 0.064–0.069. GRPO seeds: 0.240 / 0.198 / 0.240, 0.170 / 0.135 / 0.189, 0.114 / 0.075 / 0.101. "GRPO keeps more stale-only slots than fit_terse at 8 and 12 sessions (every GRPO seed above fit_terse)" now holds at 8 sessions only: at 12 sessions GRPO s1 (0.135) is inside fit_terse's range. The 20-session statement (not established) is unchanged.
- §7 MemPoison text at three runs: DPO − fit BCR −0.004 [−0.119, +0.100], iterDPO −0.037 [−0.142, +0.072] (n.s. before and now); untrained BCR 0.676–0.691; fit_terse clean accuracy 0.716–0.724.
- Figure 1 and Figure 2 are redrawn with untrained, fit_terse and the 32B pipeline (unbounded) at three runs (EM 0.368, 0.383, 0.768); no_memory 0.127 and oracle 0.980 are single runs.

### 9.12 V12 at the budget-sweep points (jobs 334578 / 334579, pull 334601, node02; STATUS 2026-12-06 preregistration; CPU analysis `stalestream/v12_budget_report.py`, output `verification/out/v12_budget_report.json`)

untrained and fit_terse were rerun twice at b512, b1024 and b1024p with the exact `budget_sweep.sh` writer and reader commands (`scripts/core/v12_budget.sh`, RUN=r1 / r2), and the §8.2 run plus r1 and r2 enter the §9.4 two-level bootstrap as three pseudo-seeds; trained arms keep their three seeds. "Original" below is the same script on the §8.2 run alone. It reproduces the Phi-3.5 parse-controlled values of §8.12 exactly and the §8.2 stale measures exactly; the Qwen3-4B §8.2 intervals differ from it in the third decimal (e.g. b1024p GRPO − untrained [−0.043, +0.025] in §8.2, [−0.040, +0.024] here) because §8.2 was computed with a different implementation of the two-level bootstrap (other draw order and seed handling, same resampling scheme). Primary: Qwen3-4B all episodes; Phi-3.5 on episodes parsed for every compared arm.

EM per run (fresh), untrained / fit_terse: Qwen3-4B b512 0.435 / 0.438 / 0.440 and 0.415 / 0.413 / 0.416; b1024 0.439 / 0.440 / 0.440 and 0.420 / 0.419 / 0.420; b1024p 0.457 / 0.445 / 0.445 and 0.424 / 0.432 / 0.424. Phi-3.5 b512 0.350 / 0.338 / 0.344 and 0.325 / 0.336 / 0.331; b1024 0.344 / 0.336 / 0.336 and 0.323 / 0.333 / 0.328; b1024p 0.365 / 0.366 / 0.370 and 0.348 / 0.342 / 0.342.

| budget, reader | GRPO − untrained | GRPO − fit_terse | DPO − fit_terse | iterDPO − fit_terse |
|---|---|---|---|---|
| 512, Qwen3-4B | +0.014 [−0.013, +0.038] → +0.011 [−0.015, +0.037] | +0.033 [+0.008, +0.059] → +0.034 [+0.009, +0.059] | +0.015 [−0.006, +0.035] → +0.015 [−0.005, +0.036] | +0.021 [−0.008, +0.049] → +0.021 [−0.008, +0.049] |
| 1024, Qwen3-4B | +0.008 [−0.017, +0.035] → +0.008 [−0.019, +0.035] | +0.028 [+0.000, +0.055] → +0.028 [+0.001, +0.054] | +0.012 [−0.007, +0.033] → +0.013 [−0.007, +0.032] | +0.014 [−0.009, +0.037] → +0.014 [−0.010, +0.038] |
| 1024p, Qwen3-4B | −0.008 [−0.040, +0.024] → −0.000 [−0.035, +0.033] | +0.025 [−0.008, +0.058] → +0.022 [−0.011, +0.055] | +0.021 [−0.002, +0.043] → +0.018 [−0.005, +0.041] | +0.016 [−0.005, +0.037] → +0.014 [−0.007, +0.034] |
| 512, Phi-3.5 parsed | +0.028 [+0.001, +0.054] → **+0.022 [−0.004, +0.049]** | +0.029 [+0.000, +0.058] → **+0.029 [+0.001, +0.057]** | +0.002 [−0.027, +0.032] → −0.003 [−0.031, +0.025] | +0.009 [−0.022, +0.041] → +0.007 [−0.025, +0.039] |
| 1024, Phi-3.5 parsed | +0.024 [−0.007, +0.052] → +0.023 [−0.006, +0.051] | +0.024 [−0.010, +0.055] → +0.015 [−0.018, +0.048] | −0.011 [−0.037, +0.016] → −0.018 [−0.044, +0.010] | −0.002 [−0.041, +0.034] → −0.005 [−0.043, +0.029] |
| 1024p, Phi-3.5 parsed | +0.017 [−0.018, +0.051] → +0.018 [−0.016, +0.050] | +0.016 [−0.018, +0.049] → +0.016 [−0.018, +0.048] | +0.012 [−0.018, +0.042] → +0.015 [−0.013, +0.044] | −0.002 [−0.030, +0.025] → −0.001 [−0.028, +0.027] |

DPO − untrained and iterDPO − untrained are not significant before or after at any budget or reader (output file). GRPO − DPO and GRPO − iterDPO do not involve the single-config arms and are unchanged.

- **Erratum (§8.12, 512, Phi-3.5).** GRPO − untrained, +0.028 [+0.001, +0.054] with one run, is +0.022 [−0.004, +0.049] with three: no longer significant. With Phi-3.5, GRPO's edge over the untrained writer is now not significant at any relaxed budget, so the Phi-3.5 budget sweep agrees with the training reader at 512 as well.
- **Erratum (§8.12 and §9.7, 512, Phi-3.5).** GRPO − fit_terse, lower bound 0.000 with one run, is +0.029 [+0.001, +0.057] with three: significant by a margin of 0.001. §9.7's "significant only at 80 and 160 (and at 512 with a lower bound of 0.000)" becomes "at 80, 160 and 512".
- Qwen3-4B: no verdict changes. GRPO − fit_terse at 1024, lower bound 0.000 before, is +0.028 [+0.001, +0.054]; §9.7's "every lower bound above 0 except the 1,024 point" now holds at every budget, by 0.001 at 1,024.
- Stale measures (fresh, Qwen3-4B), three runs: untrained superseded answers 0.417–0.421 (512), 0.434–0.436 (1024), 0.427–0.443 (1024p); stale-only 0.325–0.333, 0.311–0.312, 0.264–0.273. fit_terse superseded 0.399–0.415, 0.416–0.424, 0.415–0.421; stale-only 0.336–0.344, 0.326–0.336, 0.311–0.316. The §8.2 statement that the untrained writer's stale measures rise into the trained methods' range at 1,024 holds for all three runs.
- Figure 4 (`figures/v12/budget_sweep.png`, `stalestream/fig4_v12.py`) is redrawn with untrained and fit_terse at three runs at 160, 512 and 1,024.

