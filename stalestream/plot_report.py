"""Report figures from report/figures_data.json (values copied from RESULTS_v4.md, each block names its section).

  python -m stalestream.plot_report --data report/figures_data.json --out-dir figures
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

INK, MUTED, GRID, SURF = "#1f1f1e", "#5e5d59", "#e5e4df", "#fcfcfb"
COLORS = {"untrained": "#a8a69c", "fit_terse": "#5e5d59", "RFT": "#eda100", "iterDPO": "#1baf7a",
          "offline DPO": "#eb6834", "GRPO": "#2a78d6"}
TITLES = {"stale_only": "stale-only conflict facts", "superseded_answers": "answers giving a superseded value",
          "late_stale_replaced": "late stale value replaced the current one"}


def style(ax, grid_axis="x"):
    ax.set_facecolor(SURF)
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(labelsize=8, colors=MUTED)


def stale_figure(d, out, plt):
    arms = list(d["arms"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURF, sharey=True)
    for ax, m in zip(axes, d["metrics"]):
        for y, arm in enumerate(arms):
            vals = d["arms"][arm][m]
            c = COLORS[arm]
            ax.scatter(vals, [y] * len(vals), s=26, color=c, zorder=3)
            if len(vals) > 1:
                ax.plot([min(vals), max(vals)], [y, y], color=c, lw=1.5, alpha=0.6)
                mu = st.mean(vals)
                ax.plot([mu, mu], [y - 0.25, y + 0.25], color=INK, lw=1.5)
        ax.set_title(TITLES[m], loc="left", fontsize=9.5, color=INK)
        ax.set_xlim(0.0, 0.6)
        style(ax)
    axes[0].set_yticks(range(len(arms)), arms, fontsize=9, color=INK)
    fig.text(0.5, 0.01, "validation split, 1,500 conflict facts per method; dots are seeds, black tick is the 3-seed mean, "
             "line is the seed range (untrained and fit_terse have no training seed)", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=150)


def budget_figure(d, out, plt):
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURF)
    xs = d["budgets"]
    ends = []
    for arm, per_budget in d["arms"].items():
        c = COLORS[arm]
        means = [st.mean(v) for v in per_budget]
        ax.plot(xs, means, color=c, lw=2, marker="o", ms=4, label=arm)
        for x, v in zip(xs, per_budget):
            if len(v) > 1:
                ax.scatter([x] * len(v), v, s=12, color=c, alpha=0.5, zorder=3)
        ends.append([means[-1], arm])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.006)
    for y, arm in ends:
        ax.annotate(arm, (xs[-1], y), xytext=(8, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.set_xlim(140, 1700)
    ax.set_xlabel("stored-memory budget in tokens (models trained at 160)", fontsize=8, color=MUTED)
    ax.set_ylabel("exact match, fresh test split (Qwen3-4B QA model)", fontsize=8, color=MUTED)
    ax.set_title("Exact match when the token limit is relaxed (no retraining)", loc="left", fontsize=10, color=INK)
    style(ax, "y")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads(a.data.read_text())
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stale_figure(d["stale_val_3seed"], a.out_dir / "stale_split.png", plt)
    budget_figure(d["budget_sweep_fresh"], a.out_dir / "budget_sweep.png", plt)
    print(a.out_dir / "stale_split.png", a.out_dir / "budget_sweep.png")


if __name__ == "__main__":
    main()
