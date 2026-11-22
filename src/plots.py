"""Shared plot style and figure saving for the notebooks."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIGURES_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"

# Colour-blind-checked categorical palette, used in this fixed order
SERIES_COLOR = "#2a78d6"
CATEGORICAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
NEUTRAL_COLOR = "#8a8984"
TEXT_COLOR = "#52514e"


def set_plot_style():
    """Apply the project's matplotlib style: no top/right spines, light grid behind data."""
    plt.rcParams.update({
        "figure.figsize": (10, 4),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e3",
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "lines.linewidth": 2,
    })


def label_line_ends(ax, x, y_values, labels, min_gap):
    """Label each line at its right end, nudging labels apart so they don't overlap.

    Args:
        ax: Matplotlib axes.
        x: x position of the line ends.
        y_values: y value at the end of each line.
        labels: Label text for each line.
        min_gap: Smallest vertical gap between labels, in data units.
    """
    order = np.argsort(y_values)
    positions = np.asarray(y_values, dtype=float)[order]
    # Push each label up until it clears the one below it
    for i in range(1, len(positions)):
        positions[i] = max(positions[i], positions[i - 1] + min_gap)
    for line_idx, y in zip(order, positions):
        ax.annotate(labels[line_idx], (x, y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT_COLOR)


def save_figure(fig, name):
    """Save a figure as PNG in results/figures.

    Args:
        fig: Matplotlib figure.
        name: File name without extension.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
