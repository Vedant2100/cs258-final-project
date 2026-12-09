# Training a small model to maintain memory when facts change

CS258 final project, Vedant Borkute.

This project asks whether a small model can learn to keep a useful memory across sessions when the memory is short. A memory manager ("writer", Qwen3-1.7B fine-tuned with a lightweight LoRA adapter) reads one session at a time and rewrites a memory of at most 160 tokens. It never sees earlier sessions again. After the last session, a separate, fixed Qwen3-4B QA model ("reader") answers eight questions from the memory alone, and its exact-match accuracy (EM) is the reward. Facts change over time, an old value can arrive after the new one, and one source per episode is unreliable.

The report is `report/pdf/report.pdf`, the slides are `report/pdf/slides.pdf`, and the generated StaleStream v4 splits (`train`, `validation`, `test`, `test_fresh`, plus `value_aliases.json`) are published on Hugging Face at https://huggingface.co/datasets/Artemis2100/stalestream-v4. Every number in the report is in `RESULTS_v4.md`, which also records each correction made after the first results.

## Main results

All results are on 300 fresh test episodes that no model or prompt selection used. Trained methods have three seeds; the prompted baselines were run three times. Intervals are 95% two-level bootstrap intervals resampling both seeds and episodes.

- In a 160-token memory, GRPO, offline DPO and iterative DPO all score higher than the same untrained model with a brevity prompt (`fit_terse`, EM 0.383): by +0.052 [+0.030, +0.075], +0.038 [+0.015, +0.060] and +0.033 [+0.014, +0.054]. Rejection-sampling fine-tuning stays at 0.372 (−0.011 [−0.029, +0.007]).
- Most of the gain is in stable facts. Conflict questions improve little, and the trained models keep more outdated values than the prompt.
- Each reward change we tried for staleness lowered outdated answers by turning them into "unknown" and did not make the model any more accurate when it actually gave an answer instead of saying "unknown".
- When the memory limit is raised to 512 or 1,024 tokens without retraining, GRPO no longer significantly beats the base untrained model.
- The trained models do not transfer to LongMemEval or LoCoMo: they are no better than the brevity prompt there, and every memory stays far below the full context.

## Layout

- `stalestream/`: the Python package: episode generator, writer, reader, rewards, GRPO / DPO / iterative DPO / RFT training, baselines, and the analysis scripts that produce every table.
- `stalestream/env/reward.py`: `MemoryReward`, a reward function with the TRL `reward_funcs` signature.
- `scripts/build_hf_dataset.py`: converts the generator output into the dataset layout described in `DATASET_CARD.md`.
- `scripts/run_baselines.sh`: one command for all baselines on one GPU.
- `scripts/core/`: the training and evaluation commands behind each reported run.
- `verification/`: the checks behind the report (CPU unless stated), with their outputs in `verification/out/`.
- `report/`: report sources (Markdown sections, the IEEE LaTeX in `report/ieee/`, slides in `report/slides/`) and the built PDFs.
- `figures/`: report figures; `figures/v12/` holds the versions with the prompted writers at three runs.
- `infra/requirements-lock.txt`: the locked GPU environment used for every run.

## Running it

```
pip install -e .            # CPU: package, dataset builder, analysis
pip install -e '.[gpu]'     # GPU: adds torch, vLLM, TRL, PEFT
```

To load the released benchmark splits directly from Hugging Face:

```python
from datasets import load_dataset
ds = load_dataset("Artemis2100/stalestream-v4")
```

The scripts in `scripts/core/` expect `S` to point to a work directory holding `data/` (the generated episodes and `MQuAKE-CF-3k-v2.json`) and the models at the revisions pinned in the scripts. They write to `$S/runs/`. Model outputs and checkpoints are not committed to this repository; the generated episode splits are hosted on Hugging Face (`Artemis2100/stalestream-v4`), and `scripts/core/data_v4.sh` can also regenerate them on one GPU.

Every run used RTX 3090 GPUs (24 GB). Training used two of them; `scripts/run_baselines.sh` needs one.

## AI tool usage

AI coding and writing assistants were used to help draft experiment/analysis scripts, plotting code, LaTeX formatting, and prose edits. All problem formulation, benchmark and reward design, experimental decisions, GPU runs, debugging, and verification of every reported number against the saved logs were directed and carried out by the author.

## License

MIT (`LICENSE`). The episode facts come from MQuAKE-CF-3k-v2, also MIT; see `DATASET_CARD.md`.
