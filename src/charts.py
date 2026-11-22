"""Static PNG charts for the results (used in slides and README)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_processing import ROOT

CHARTS = ROOT / "results" / "charts"
# validated categorical palette (fixed order: one hue per model, never cycled)
MODEL_COLORS = {
    "Popularity (all train weeks)": "#2a78d6",
    "Popularity (last train week)": "#eb6834",
    "Item-item CF": "#1baf7a",
    "ALS": "#6250d6",
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def model_comparison(comp: pd.DataFrame, path):
    """Small multiples: one panel per metric (different scales -> never one shared axis)."""
    overall = comp[comp["segment"] == "overall"].set_index("model")
    metrics = [("MAP@12", "Primary"), ("Recall@12", "Reported"),
               ("Coverage@12", "Guardrail"), ("Diversity@12", "Guardrail")]
    models = list(MODEL_COLORS)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), facecolor=SURFACE)
    for ax, (m, role) in zip(axes, metrics):
        vals = [overall.loc[mod, m] for mod in models]
        bars = ax.bar(range(len(models)), vals, color=[MODEL_COLORS[x] for x in models],
                      width=0.68, edgecolor=SURFACE, linewidth=2)
        _style(ax)
        ax.set_title(f"{m}  ({role})", color=INK, fontsize=11, loc="left", fontweight="bold")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(["Pop\n(all wks)", "Pop\n(last wk)", "Item\nCF", "ALS"], color=INK2, fontsize=9)
        fmt = "{:.4f}" if m in ("MAP@12", "Recall@12") else "{:.3f}"
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
    n = int(overall["n_customers"].iloc[0])
    fig.suptitle(f"Model comparison on the validation week (16–22 Sep 2020), {n:,} customers",
                 color=INK, fontsize=12.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def warm_vs_cold(comp: pd.DataFrame, path):
    """Grouped bars: MAP@12 for each model within each segment (one metric -> one axis)."""
    segs = [("overall", "All validation customers"), ("warm", "Warm (≥3 training purchases)"),
            ("cold", "Cold-start (<3 training purchases)")]
    models = list(MODEL_COLORS)
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=SURFACE)
    width = 0.19
    x = np.arange(len(segs))
    for i, mod in enumerate(models):
        sub = comp[comp["model"] == mod].set_index("segment")
        vals = [sub.loc[s, "MAP@12"] for s, _ in segs]
        bars = ax.bar(x + (i - 1.5) * width, vals, width=width - 0.02, color=MODEL_COLORS[mod],
                      label=mod, edgecolor=SURFACE, linewidth=1.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.4f}", ha="center",
                    va="bottom", fontsize=7.5, color=INK2, rotation=0)
    _style(ax)
    ns = comp[comp["model"] == models[0]].set_index("segment")["n_customers"]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(n = {int(ns[s]):,})" for s, lbl in segs], color=INK2)
    ax.set_ylabel("MAP@12", color=INK2)
    ax.set_title("MAP@12 by customer segment", color=INK, fontsize=12.5, loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=4, loc="upper left",
              bbox_to_anchor=(0, -0.16))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def make_charts(comp: pd.DataFrame, res: pd.DataFrame | None = None):
    CHARTS.mkdir(parents=True, exist_ok=True)
    model_comparison(comp, CHARTS / "model_comparison.png")
    warm_vs_cold(comp, CHARTS / "warm_vs_cold.png")
    # spec asks for these at results/ top level too
    import shutil
    for f in ("model_comparison.png", "warm_vs_cold.png"):
        shutil.copy(CHARTS / f, ROOT / "results" / f)
