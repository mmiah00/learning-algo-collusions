"""Shared figure styling (light surface, validated categorical slots)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRIDLINE = "#e4e4e4"
REFERENCE = "#9c9c9c"

# Categorical slots in fixed order: 1 blue, 2 orange, 3 aqua, 4 yellow. The
# first three validate all-pairs; the fourth only on the adjacent pairlist, so
# use it for lines/bars with direct labels, not scatter or small multiples.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]

# Sequential (one hue, light -> dark) and diverging (blue <-> gray <-> red).
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0f4a96", "#519ced", "#efefef", "#f08a8a", "#c42f30"])


def style_axes(ax, grid_y: bool = False):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT_2, labelsize=9, width=0.8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    if grid_y:
        ax.yaxis.grid(True, color=GRIDLINE, lw=0.7)
        ax.set_axisbelow(True)


def new_figure(*args, **kwargs):
    kwargs.setdefault("facecolor", SURFACE)
    return plt.subplots(*args, **kwargs)


def caption(fig, text: str):
    fig.text(0.01, 0.01, text, fontsize=8, color=TEXT_2)


def save(fig, path, root=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    if root is not None:
        print(f"Saved {path.relative_to(root) if path.is_relative_to(root) else path}")
