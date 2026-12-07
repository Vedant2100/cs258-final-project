---
license: mit
language:
- en
task_categories:
- question-answering
- reinforcement-learning
pretty_name: StaleStream v4
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
  - split: test
    path: test.jsonl
  - split: test_fresh
    path: test_fresh.jsonl
---

# StaleStream v4

StaleStream is a synthetic benchmark and training environment for memory writers. A writer reads a stream of sessions one at a time and keeps a memory of at most 160 tokens. At each session it sees only its previous memory and the new session. After the last session, a frozen reader answers eight questions from the memory alone. The reward for an episode is the reader's exact-match accuracy over the eight questions, with value aliases.

## Splits

| split | episodes | sessions per episode | source |
|---|---|---|---|
| train | 2,000 | 2 | generator seed 2031 |
| validation | 300 | 3 or 4 | generator seed 2031 |
| test | 300 | 3 or 4 | generator seed 2031 |
| test_fresh | 300 | 3 or 4 | generator seed 2032 |

All results in the accompanying report use `test_fresh`, which no model or prompt selection touched. Selection used `validation` only.

## Columns

- `episode_id`: string.
- `sessions`: list of sessions, each a list of lines. A session opens with its date line and holds about 12 statements: dated claims attributed to named sources, plus unrelated chatter lines.
- `questions`: the eight questions asked after the last session.
- `answers`: the gold answers. The abstention question's answer is `unknown`.
- `categories`: one per question. Each episode has five `conflict` questions, one `stable`, one `multihop` and one `abstain`.

`value_aliases.json` maps each answer value to the surface forms that count as correct.

A writer must see only `sessions`. `questions`, `answers` and `categories` are for the reward and for evaluation. Putting them in a writer prompt or training text leaks the labels.

## Generation

Facts come from MQuAKE-CF-3k-v2 relations. In a conflict slot, two or three values arrive over time, and the current value is the one with the latest date. In 37% of conflict slots, a superseded value is delivered after the current one. Dates appear in absolute, relative and cross-referenced forms. Entities can appear under aliases. One source per episode is unreliable, and an "Audit-Desk" line may report that it made a false claim. The abstention question asks for a fact that was never stated, or that only the unreliable source stated.

Statements were paraphrased by Qwen3-4B with a strict guard that keeps every value, date and name. A line that fails the guard keeps its template text; that happened to 6.5–7.2% of lines per split. Qwen3-32B-AWQ judged 400 paraphrased lines of test and of test_fresh, with a 2% bar: 5/400 and 2/400 were judged unfaithful. A second paraphrase run reproduced train, validation and test_fresh byte for byte; test matched on 92% of lines, so the test file is pinned by its checksum.

Primary-slot subjects are disjoint between train, validation and test, and between train or validation and test_fresh. test_fresh reuses the test subject pool. Hop-2 bridge entities and chatter lines are shared across splits. The subjects of FactConsolidation-6k (MemoryAgentBench) are excluded from primary slots, but 81 of them still appear as bridge entities in 1,439 of the 4,000 training hop-2 slots.

## Rebuilding

`python scripts/build_hf_dataset.py --data DATA --out OUT` converts the staged generator output to this layout. It first checks every input file's sha256 against `DATA_MANIFEST.json`. Generating the episodes from scratch (`scripts/core/data_v4.sh`) needs one GPU for the paraphrase and judge steps.

## Source data and license

The facts are derived from MQuAKE-CF-3k-v2 (Zhong et al., 2023), file `datasets/MQuAKE-CF-3k-v2.json` of https://github.com/princeton-nlp/MQuAKE at commit `fb43dadc2d8cd19d08ce81c63d957b59deb3f3cd` (sha256 `f82091cbb668cef8f2537f79f1768af1840184450b347ff8c344336090ddc71e`, identical to the copy used here). That repository's `LICENSE` file at the same commit reads:

> MIT License
>
> Copyright (c) 2023 Princeton Natural Language Processing

StaleStream v4 is released under the MIT License as well. No text from LoCoMo or LongMemEval is included.

## Limitations

The statements are templated facts and short chatter. They are not conversations, and writers trained on them did not transfer to LoCoMo or LongMemEval in our experiments. The facts are counterfactual edits from MQuAKE, so a reader's prior knowledge can conflict with the gold answer. Answers are scored by exact match after normalisation, with aliases.
