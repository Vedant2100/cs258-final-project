"""GRPO training-health figure (RESULTS section 5), CPU only.

Six panels over training steps, each a moving average (window --smooth): within-group reward spread, raw memory
length (completion tokens per session), fraction of sessions truncated, fraction of tokens discarded, fraction of
zero-advantage groups, and the stale-penalty run's fraction of penalized questions. GRPO runs are solid lines and
stale-penalty runs dashed; the k-th run of each style gets the k-th colour, so a seed keeps its colour across styles.

  python -m stalestream.plot_health --run "GRPO s0=runs/core/grpo_lr3e-5_s0/train_log.jsonl" \
      --run "stale penalty s0=runs/ext/grpo_stalepen1_lr3e-5_s0/train_log.jsonl" --out figures/grpo_health.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
PANELS = [("reward_std", "Batch reward spread (sd)"), ("mean_completion_tokens", "Raw memory length (tokens)"),
          ("frac_truncated", "Fraction of sessions truncated"), ("frac_tokens_discarded", "Fraction of tokens discarded"),
          ("frac_zero_adv_groups", "Fraction of zero-advantage groups"),
          ("frac_questions_penalized", "Penalized questions (stale-penalty)")]


def smooth(v, w):
    out = []
    for i in range(len(v)):
        lo = max(0, i - w + 1)
        out.append(sum(v[lo:i + 1]) / (i + 1 - lo))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=train_log.jsonl; labels containing 'penalty' are dashed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smooth", type=int, default=15)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = []
    for spec in a.run:
        label, path = spec.split("=", 1)
        runs.append((label, [json.loads(l) for l in open(path)]))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), facecolor="#ffffff")
    for ax, (key, title) in zip(axes.flat, PANELS):
        ax.set_facecolor("#ffffff")
        seen = {}
        for label, rows in runs:
            dashed = "penalty" in label
            color = COLORS[seen.get(dashed, 0) % len(COLORS)]
            seen[dashed] = seen.get(dashed, 0) + 1
            pts = [(r["step"], r[key]) for r in rows if key in r and r[key] is not None]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ys = smooth(list(ys), a.smooth)
            ax.plot(xs, ys, color=color, lw=2, ls="--" if dashed else "-", label=label)
        ax.set_title(title, fontsize=10, color="#1f1f1e", loc="left")
        ax.set_xlabel("step", fontsize=8, color="#5e5d59")
        ax.tick_params(labelsize=8, colors="#5e5d59")
        ax.grid(True, color="#e5e4df", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c3c2b7")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(a.out)


if __name__ == "__main__":
    main()
