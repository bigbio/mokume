"""Draw figures/unseen_steps.png from steps.tsv.

Usage: python plot.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

rows = list(csv.DictReader(open(HERE / "steps.tsv"), delimiter="\t"))
labels = ["Without", "+ test\nerror", "+ ratio\ncentring", "+ shape /\nsize (0.2.0)"]
panels = [
    ("wrong_share_pct", "Wrong share of the list (%) at adjusted\np ≤ 0.05; dashed: the nominal 5 %", "{:.1f} %"),
    ("found", "Changed proteins found\nat equal false positives", "{:,.0f}"),
    ("ratio_error_rel", "Ratio error relative\nto without the steps", "×{:.2f}"),
]

plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (column, title, fmt) in zip(axes, panels):
    values = [float(row[column]) for row in rows]
    bars = ax.bar(range(len(values)), values, width=0.6, color=BLUE)
    for bar, value in zip(bars, values):
        ax.annotate(fmt.format(value), (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=9, color=TEXT)
    if column == "wrong_share_pct":
        ax.axhline(5, color=MUTED, linewidth=1, linestyle="--")
    ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
fig.suptitle("TMT known ratios on unseen PRIDE data (PXD030340, PXD033711), the three 0.2.0 TMT steps added in turn",
             x=0.01, ha="left", fontsize=11, color=TEXT)
fig.tight_layout()
fig.savefig(HERE / "figures" / "unseen_steps.png", dpi=160, facecolor="white")
