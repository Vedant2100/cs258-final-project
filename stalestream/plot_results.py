"""Report figures from report.py output (CPU only): main EM figure and per-category figure.

  python -m stalestream.plot_results --report results_fresh/report_qwen.jsonl --out-dir figures \
      --ci-json report/figure1_ci.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ["no_memory", "prompted_1.7b", "prompted_1.7b_fit", "RFT", "iterDPO", "DPO", "GRPO", "extract_rules_32b_ctx", "oracle"]
LABEL = {"no_memory": "no memory", "prompted_1.7b": "untrained", "prompted_1.7b_fit": "fit_terse", "RFT": "RFT",
         "iterDPO": "iterDPO", "DPO": "offline DPO", "GRPO": "GRPO", "extract_rules_32b_ctx": "32B pipeline",
         "oracle": "oracle"}
TRAINED = {"RFT", "iterDPO", "DPO", "GRPO"}
INK, MUTED, GRID, SURF = "#1f1f1e", "#5e5d59", "#e5e4df", "#fcfcfb"
BLUE, GRAY = "#2a78d6", "#a8a69c"
CAT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(labelsize=8, colors=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ref", default="prompted_1.7b_fit")
    ap.add_argument("--ci-json", type=Path, help="arm -> [delta, lo, hi] that replaces report.py's seed_and_episode interval in the right panel")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reps = {r["arm"]: r for r in map(json.loads, a.report.open())}
    ci = json.loads(a.ci_json.read_text())["arms"] if a.ci_json else {}
    arms = [x for x in ORDER if x in reps]
    a.out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURF, gridspec_kw={"width_ratios": [1.2, 1]})
    for y, arm in enumerate(arms):
        r = reps[arm]
        ax1.barh(y, r["em_mean"], height=0.55, color=BLUE if arm in TRAINED else GRAY)
        if r["seeds"] > 1:
            ax1.scatter(r["em_per_seed"], [y] * len(r["em_per_seed"]), s=14, color=INK, zorder=3)
        ax1.annotate(f"{r['em_mean']:.3f}", (max([r["em_mean"], *r["em_per_seed"]]), y), xytext=(6, 0), textcoords="offset points",
                     va="center", fontsize=8, color=INK)
    ax1.set_yticks(range(len(arms)), [LABEL[x] for x in arms], fontsize=9, color=INK)
    ax1.set_xlim(0, 1.08)
    ax1.set_xlabel("exact match, fresh test split (dots: seeds / runs)", fontsize=8, color=MUTED)
    ax1.set_title("Overall exact match by method", loc="left", fontsize=10, color=INK)
    style(ax1)

    key = f"vs_{a.ref}"
    comp = [x for x in ["prompted_1.7b", "RFT", "iterDPO", "DPO", "GRPO"] if x in reps and key in reps[x]]
    for y, arm in enumerate(comp):
        d, lo, hi = ci.get(arm, reps[arm][key]["seed_and_episode"])
        color = BLUE if lo > 0 else GRAY
        ax2.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax2.scatter([d], [y], s=36, color=color, zorder=3)
        ax2.annotate(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", (hi, y), xytext=(5, 0), textcoords="offset points",
                     va="center", fontsize=8, color=INK)
    ax2.axvline(0, color=MUTED, lw=1)
    ax2.set_yticks(range(len(comp)), [LABEL[x] for x in comp], fontsize=9, color=INK)
    ax2.set_xlim(-0.06, 0.16)
    ax2.set_xlabel(f"Δ EM vs {LABEL[a.ref]} (two-level 95% CI)", fontsize=8, color=MUTED)
    ax2.set_title("Gain beyond the tuned prompt", loc="left", fontsize=10, color=INK)
    style(ax2)
    fig.tight_layout()
    fig.savefig(a.out_dir / "main_em.png", dpi=150)

    cats = ["stable", "multihop", "conflict", "abstain"]
    sel = [x for x in ["prompted_1.7b", "prompted_1.7b_fit", "RFT", "iterDPO", "DPO", "GRPO"] if x in reps]
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURF)
    w = 0.8 / len(cats)
    for j, c in enumerate(cats):
        xs = [i + (j - (len(cats) - 1) / 2) * w for i in range(len(sel))]
        ys = [reps[x]["em_by_category"][c] for x in sel]
        ax.bar(xs, ys, width=w - 0.02, color=CAT_COLORS[j], label=c)
    ax.set_xticks(range(len(sel)), [LABEL[x] for x in sel], fontsize=9, color=INK)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("exact match, fresh test split (3-seed / 3-run mean)", fontsize=8, color=MUTED)
    ax.set_title("Exact match by question category", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    style(ax)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.grid(False, axis="x")
    fig.tight_layout()
    fig.savefig(a.out_dir / "per_category.png", dpi=150)
    print(a.out_dir / "main_em.png", a.out_dir / "per_category.png")


if __name__ == "__main__":
    main()
