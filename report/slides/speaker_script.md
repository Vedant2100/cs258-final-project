# Presentation Walkthrough Script

Target length: 10 to 12 minutes (about 45 to 60 seconds per slide), leaving time for questions.
Deck: `report/pdf/slides.pdf` (13 slides, 16:9).

---

## Slide 1: Title (20 sec)

Hi everyone. My CS 258 project is on training a small language model to maintain a compact memory when facts change over time. Specifically, I compared downstream question-answering RL against preference training under a fixed 160-token memory budget.

## Slide 2: Why Agent Memory Goes Stale (45 sec)

Language models do not keep state between sessions, so any agent that works with a user across days or weeks needs a short set of notes it carries forward. In practice, that memory breaks in four predictable ways: facts change and need to be overwritten, older claims can arrive after newer ones, a source can turn out to be unreliable, and space is limited so you cannot just append forever.

The question I wanted to test is straightforward. Take a small 1.7B memory manager and train it purely on whether a separate, frozen 4B QA model (the "reader") can answer questions from those notes at the end. Does training actually beat a carefully tuned prompt? Which training algorithm works best? Does the model learn to resolve conflicts, or does it just learn to keep more text? And does any of this transfer to real chat benchmarks?

## Slide 3: Environment and Reward Loop (55 sec)

Here is how the task loop works. Each episode is a sequence of sessions containing dated, sourced statements paraphrased from MQuAKE counterfactual edits, plus about 25% irrelevant chatter. After Session 1, the 1.7B memory manager writes a free-text memory, and anything past 160 tokens is cut off. Session 1 is then thrown away. In Session 2, the manager sees only its previous notes plus the new statements, and rewrites the notes again.

After the final session, the frozen 4B QA model answers eight questions from the final 160-token memory alone: five conflict questions where the latest valid date wins, one stable fact, one multi-hop chain, and one abstain question where the answer is "unknown." Exact-match accuracy is the reward.

To block easy shortcuts, 37% of changing facts deliver an outdated value after the current one, dates mix absolute and relative offsets, entities use aliases, one source per episode is discredited by an audit correction, and pretraining world knowledge matches the gold answer less than half the time.

## Slide 4: Methodology (50 sec)

Every trained method starts from the same Qwen3-1.7B model with a rank-16 LoRA adapter, uses the exact same reward, and gets the exact same budget of 9,600 QA-scored memories per seed.

I compared four algorithms: GRPO (online RL with 8 rollouts per episode), offline DPO on sampled rollout pairs, three rounds of iterative on-policy DPO, and rejection-sampling fine-tuning (RFT), which trains on the best rollout above the episode mean. Baselines include `fit_terse` (the same untrained 1.7B model with a prompt tuned on validation to stay concise) and structured extraction-plus-rules pipelines.

For evaluation, every trained method has three seeds, every prompted baseline and pipeline was run three times to capture decoding noise, and all headline results come from 300 untouched fresh episodes with paired two-level bootstrap 95% confidence intervals.

## Slide 5: Main Result (55 sec)

Here is the headline result on the 300 fresh episodes under the Qwen3-4B QA model.

GRPO reaches 0.434 exact match, which is +5.2 points over the length-tuned prompt at 0.383. Offline DPO reaches 0.421 (+3.8 points), and iterative DPO reaches 0.416 (+3.3 points). All three beat the tuned prompt significantly. RFT at 0.372 does not, which tells us negative feedback matters here.

Two nuances are worth pointing out. First, GRPO is not significantly above offline DPO on the training QA model (+0.014, CI crosses zero). Second, while the unbounded 32B pipeline reaches 0.768 at the top of the chart, that comparison is not budget-matched because it stores every extracted claim without cutting between sessions. When we hold pipelines to the same 160-token carried state, 1.7B pipelines drop to 0.332 and the full-record 32B pipeline drops to 0.347, well below trained 1.7B GRPO.

## Slide 6: Where the Gain Comes From (60 sec)

Looking inside the four question categories shows what the trained models actually learned.

Almost the entire lift comes from stable facts. GRPO jumps +23.2 points to 0.917, compared to 0.684 for the tuned prompt, and that is the only category where GRPO separates clearly from DPO. On conflicts, every trained method sits around 0.30 to 0.31, only +4.1 points above the prompt and nearly 70 points below the oracle.

At the same time, abstention drops for DPO and iterative DPO because they keep claims from the discredited source instead of dropping them. Unreliable-source abstention falls from 0.66 to 0.69 down to 0.51 to 0.53.

When I checked memory lengths, GRPO writes about 238 raw tokens per session, almost identical to the untrained model at 240. It did not learn brevity. It learned ordering: 89 to 96% of the correct facts it writes appear before the 160-token cutoff, compared to 80% untrained.

## Slide 7: The Staleness Problem (45 sec)

Because accuracy training rewards packing more facts near the front of the memory, it makes staleness worse.

On the left panel, you can see the share of changing facts stored in a stale-only state (an outdated value is in memory and the current value is missing). On fresh episodes, GRPO sits at 33.5 to 38.3% across seeds, above the tuned prompt at 31.3 to 32.3% and the untrained model at 26.9 to 27.1%, with zero overlap. Superseded answers in the middle panel rise the same way. RFT gains neither accuracy nor staleness.

The right panel shows how often a late-arriving stale claim overwrites a current value already in memory. Seed-to-seed spread within GRPO runs from 0.12 to 0.46, which is wider than the gap between algorithms. Plain accuracy reward puts no consistent pressure on overwrite behavior.

## Slide 8: Six Staleness Interventions (60 sec)

Next, I tried six fixes on the same 1.7B GRPO setup across three seeds each.

First, I added stale-answer penalties at three strengths (0.25, 0.5, and 1.0) and a +0.25 partial credit for answering "unknown" on conflicts. Looking at the left plot, superseded answers do go down, from 0.353 down to 0.163 at lambda 1.0, but only because "unknown" responses shoot up to 60.5%. On the right plot, whenever the QA model commits to a non-unknown answer, the chance it picks the current value stays completely flat at 38 to 40% across every single reward variant. Every penalty pushed the model toward caution instead of better date reasoning.

I also replaced free-text rewriting with deterministic `SET`, `DEL`, and `NOTE` commands. Staleness actually got worse (0.41 vs. 0.36) because RL learned to almost never call `DEL` (under 0.1% of steps).

The one intervention that worked cleanly is the repetition penalty at the bottom. It preserves exact match at 160 tokens and fixes a severe looping bug we found when relaxing the token limit.

## Slide 9: Budget Sweep (45 sec)

To check how much of the gain depends on the tight 160-token limit, I evaluated the 160-token-trained models at 512 and 1,024 tokens without retraining.

Once the limit opens up, the untrained model jumps 7 points and catches GRPO under both Qwen3-4B and Phi-3.5 (the gap is no longer significant). Its staleness also climbs into the trained models' range, so staleness tracks retention directly. GRPO does stay ahead of `fit_terse`, because `fit_terse` was prompted to stay short.

Giving plain GRPO extra room also uncovered a surprise: 2 of the 3 plain GRPO seeds loop heavily, and 66 to 80% of their lines at 1,024 tokens are duplicates. That never showed up at 160 tokens because the cutoff clipped the loops off. Adding the 0.5 repetition penalty drops duplicate lines under 4.3% even at 1,024 tokens and raises 1,024-token EM to 0.472.

## Slide 10: Generalization Inside the Setting (50 sec)

Inside this dated-statement format, GRPO generalizes well along three axes.

First, on the left, GRPO beats `fit_terse` across all four QA models from three families: Qwen3-4B, Microsoft Phi-3.5-mini, Qwen3-32B, and Meta Llama-3.1-8B. DPO and iterative DPO lose significance on Phi-3.5, so GRPO is the most consistent choice across readers.

Second, on the right, I compared trained 1.7B GRPO against larger prompted Qwen3 models up to 8B. Trained 1.7B beats prompted 8B overall (+4.9 points) and matches 8B on conflicts (0.304 vs. 0.307).

Third, without retraining on longer episodes, GRPO keeps its +6 point lead over `fit_terse` at 8, 12, and 20 sessions. At 20 sessions, it even beats the head-truncated oracle (0.291 vs. 0.235) because an unfiltered oracle list overflows 160 tokens and loses later facts.

## Slide 11: Zero-Shot External Transfer (45 sec)

When we move outside our synthetic format, the gains disappear completely.

On full FactConsolidation-6k, 160 tokens cannot hold hundreds of facts and every model lands near the no-memory floor. On LongMemEval-500, scored with the official 32B judge and verified with a 60 out of 60 blind manual audit, GRPO matches the tuned prompt (0.143 vs. 0.139), far behind full context at 0.458. On LoCoMo across 1,986 questions, every 160-token memory hurts single-hop recall compared to no memory, and DPO's tiny overall lift comes entirely from answering "unknown" on adversarial unanswerable questions.

One reassuring result on MemPoison: even though trained models echoed the discredited source in our benchmark, they are not more susceptible to memory poisoning than prompted baselines.

## Slide 12: Code Status, Known Issues, and Resources Used (45 sec)

On the engineering side, the full codebase is released on GitHub: the deterministic episode generator with a SHA-256 manifest and leakage tests, a TRL-compatible reward interface, training scripts for all four algorithms plus the structured-edit and reward variants, and one-command bootstrap scripts reproducing every confidence interval in the report.

All experiments took 212.1 RTX 3090 GPU-hours across 127 jobs on one local 24 GB-GPU node. Three known issues are documented in the report: greedy vLLM plus LoRA decoding varies up to 0.010 EM across runs, which we handled with three-run baselines and a 256-question reproducibility check (0 flipped answers); Phi-3.5 fails output parsing on 14 to 19% of our benchmark episodes, so Phi comparisons restrict to mutually parsed episodes; and a minor scorer alias bug maps "NA" for North America to "unknown," affecting at most 0.0013 EM uniformly across methods.

## Slide 13: Takeaways and Future Directions (40 sec)

To wrap up: downstream-QA RL and DPO give a modest 3 to 5 point lift under a tight 160-token budget, with GRPO being the most consistent across QA models and long streams. What they learn is retention and front-loading, while conflict resolution barely moves and staleness increases.

The main lesson is about the reward signal. An end-of-episode accuracy score cannot tell "kept the right value" apart from "kept everything," so penalties just buy abstention. Moving forward, fixing conflicts likely needs memory-aware rewards that directly credit protecting a current value against a late stale claim, applying this reward loop directly to real conversational transcripts, and scaling training beyond 1.7B and 300 GRPO steps.

Thanks, and I am happy to take questions.

---

## Anticipated Q&A Notes

- **Why not train on 4B or 8B directly?** Hardware budget: all training ran on a single 24 GB RTX 3090 node while co-hosting the frozen 4B QA model in vLLM. Testing prompted 4B and 8B models let us benchmark where 1.7B GRPO lands relative to larger prompted models.
- **Why did `SET/DEL/NOTE` fail?** RL quickly discovered that appending free-text `NOTE` lines carried less risk than calling `DEL`, so `DEL` usage dropped below 0.1% of steps and old entries accumulated.
- **Why did LongMemEval scores stay around 14%?** Mostly compression: gold answer strings survived into the 160-token memory for at most 9 to 24% of short-answer questions, so the bottleneck is squeezing multi-turn chat into 160 tokens rather than the QA model.
- **Is the benchmark usable outside this project?** Yes. `stalestream/env/reward.py` exposes a standard TRL-compatible reward function, and the episode splits are locked with SHA-256 hashes.
