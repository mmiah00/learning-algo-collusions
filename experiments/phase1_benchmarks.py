"""Phase 1: competitive and collusive benchmarks for the Calvano et al. (2020) game.

Prints the continuous and on-grid benchmarks, checks how the number of grid
equilibria depends on the grid size, and saves figures/phase1_benchmarks.png.

    python experiments/phase1_benchmarks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.bertrand import (  # noqa: E402
    LogitBertrand,
    continuous_benchmarks,
    grid_benchmarks,
    grid_monopoly,
    grid_nash_equilibria,
)
from src.metrics import profit_gain  # noqa: E402

# Palette (light surface): categorical slots 1-2, text inks, diverging blue<->gray<->red.
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRIDLINE = "#e4e4e4"
FIRM_1 = "#257de0"
FIRM_2 = "#f47230"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0f4a96", "#519ced", "#efefef", "#f08a8a", "#c42f30"]
)


def print_benchmarks(env, grid):
    cb, gb = continuous_benchmarks(env), grid_benchmarks(env, grid)
    rows = [
        ("Price, Nash", cb.p_nash[0], gb.p_nash[0]),
        ("Price, monopoly", cb.p_monopoly[0], gb.p_monopoly[0]),
        ("Profit per firm, Nash", cb.pi_nash[0], gb.pi_nash[0]),
        ("Profit per firm, monopoly", cb.pi_monopoly[0], gb.pi_monopoly[0]),
        ("Market share per firm, Nash", cb.q_nash[0], gb.q_nash[0]),
        ("Market share per firm, monopoly", cb.q_monopoly[0], gb.q_monopoly[0]),
    ]
    print("Calvano et al. baseline: n=2, a_i=2, c_i=1, a_0=0, mu=0.25, m=15, xi=0.1\n")
    print(f"| {'Benchmark':<33} | {'Continuous':>10} | {'Grid':>8} |")
    print(f"|{'-' * 35}|{'-' * 11}:|{'-' * 9}:|")
    for name, c, g in rows:
        print(f"| {name:<33} | {c:>10.4f} | {g:>8.4f} |")

    eqs = grid_nash_equilibria(env, grid)
    print(f"\nPrice grid: {np.array2string(grid, precision=4, max_line_width=100)}")
    print(f"Grid step: {grid[1] - grid[0]:.4f}")
    print(f"Pure Nash equilibria on grid: {[tuple(round(float(x), 4) for x in grid[list(e)]) for e in eqs]}")
    print(f"Grid joint-profit maximum:    {tuple(round(float(x), 4) for x in grid[list(grid_monopoly(env, grid))])}")

    # How the grid benchmarks shift the profit-gain scale.
    for label, p in [("grid Nash", gb.p_nash), ("grid monopoly", gb.p_monopoly)]:
        d = profit_gain(env.profit(p), cb.pi_nash, cb.pi_monopoly).mean()
        print(f"Profit gain of {label} measured against continuous benchmarks: {d:+.4f}")
    for e in eqs:
        d = profit_gain(env.profit(grid[list(e)]), cb.pi_nash, cb.pi_monopoly).mean()
        print(f"  grid equilibrium at {grid[e[0]]:.4f}: profit gain {d:+.4f}")


def print_grid_size_sensitivity(env, xi=0.1):
    print("\nNumber of pure grid equilibria by grid size (xi = 0.1):")
    print(f"| {'m':>3} | {'# equilibria':>12} | equilibrium prices |")
    print(f"|{'-' * 4}:|{'-' * 13}:|{'-' * 20}|")
    for m in [5, 10, 15, 20, 25, 30, 40, 50, 100]:
        g = env.price_grid(m=m, xi=xi)
        eqs = grid_nash_equilibria(env, g)
        prices = ", ".join(f"{g[e[0]]:.4f}" if len(set(e)) == 1 else str(np.round(g[list(e)], 4))
                           for e in eqs)
        print(f"| {m:>3} | {len(eqs):>12} | {prices} |")


def style_axes(ax):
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


def plot(env, grid, out_path):
    cb = continuous_benchmarks(env)
    p_n, p_m = cb.p_nash[0], cb.p_monopoly[0]
    eqs = grid_nash_equilibria(env, grid)
    k_m = grid_monopoly(env, grid)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [1, 1.12]})

    # --- Panel A: continuous best responses -------------------------------
    lo, hi = grid[0] - 0.03, grid[-1] + 0.03
    rival = np.linspace(lo, hi, 200)
    br = np.array([env.best_response(np.array([p_n, r]), 0) for r in rival])

    for g in grid:  # the discrete action set, recessive
        ax1.axvline(g, color=GRIDLINE, lw=0.7, zorder=0)
        ax1.axhline(g, color=GRIDLINE, lw=0.7, zorder=0)
    ax1.plot([lo, hi], [lo, hi], color=TEXT_2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax1.plot(br, rival, color=FIRM_1, lw=2, zorder=2)   # firm 1: p1 = BR(p2)
    ax1.plot(rival, br, color=FIRM_2, lw=2, zorder=2)   # firm 2: p2 = BR(p1)

    ax1.scatter([p_n], [p_n], s=70, color=TEXT, edgecolor=SURFACE, linewidth=2, zorder=4)
    ax1.scatter([p_m], [p_m], s=70, marker="s", color=TEXT, edgecolor=SURFACE, linewidth=2, zorder=4)
    for e in eqs:
        ax1.scatter([grid[e[0]]], [grid[e[1]]], s=80, facecolor=SURFACE, edgecolor=TEXT,
                    linewidth=1.5, zorder=3)

    ax1.annotate(f"Nash  {p_n:.3f}", (p_n, p_n), xytext=(12, -16), textcoords="offset points",
                 fontsize=9, color=TEXT)
    ax1.annotate(f"Monopoly\n{p_m:.3f}", (p_m, p_m), xytext=(9, -6), textcoords="offset points",
                 fontsize=9, color=TEXT, ha="left", va="top")
    # Direct labels at the end of each curve.
    k1 = np.searchsorted(rival, 1.93)
    ax1.annotate("Firm 1\nbest response", (br[k1], rival[k1]), xytext=(8, 0),
                 textcoords="offset points", fontsize=9, color=TEXT, va="center")
    ax1.annotate("Firm 2 best response", (rival[-1], br[-1]), xytext=(-2, 12),
                 textcoords="offset points", fontsize=9, color=TEXT, ha="right", va="bottom")

    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Firm 1 price")
    ax1.set_ylabel("Firm 2 price")
    ax1.set_title("A. Stage-game best responses", loc="left", fontsize=11, fontweight="bold")
    style_axes(ax1)

    legend = [
        Line2D([], [], marker="o", ls="", color=TEXT, markersize=7, label="Nash (continuous)"),
        Line2D([], [], marker="s", ls="", color=TEXT, markersize=7, label="Monopoly (continuous)"),
        Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=TEXT,
               markersize=8, label="Nash on 15-point grid"),
        Line2D([], [], color=GRIDLINE, lw=1.5, label="Price grid"),
    ]
    ax1.legend(handles=legend, loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT)

    # --- Panel B: profit gain on the grid ---------------------------------
    pi = env.grid_profits(grid)
    delta = profit_gain(pi.mean(axis=-1), cb.pi_nash[0], cb.pi_monopoly[0])
    norm = TwoSlopeNorm(vmin=min(delta.min(), -0.01), vcenter=0.0, vmax=max(delta.max(), 1.0))
    edges = np.concatenate([[grid[0] - (grid[1] - grid[0]) / 2],
                            (grid[:-1] + grid[1:]) / 2,
                            [grid[-1] + (grid[1] - grid[0]) / 2]])
    mesh = ax2.pcolormesh(edges, edges, delta.T, cmap=DIVERGING, norm=norm,
                          edgecolors=SURFACE, linewidth=1.0)  # delta.T: rows = firm 2 price
    for e in eqs:
        ax2.scatter([grid[e[0]]], [grid[e[1]]], s=60, facecolor="none", edgecolor=TEXT,
                    linewidth=1.5, zorder=3)
        ax2.annotate(f"{delta[e]:+.2f}", (grid[e[0]], grid[e[1]]), xytext=(9, -3),
                     textcoords="offset points", fontsize=8.5, color=TEXT)
    ax2.scatter([grid[k_m[0]]], [grid[k_m[1]]], s=55, marker="s", facecolor="none",
                edgecolor=TEXT, linewidth=1.5, zorder=3)
    ax2.annotate(f"{delta[k_m]:.2f}", (grid[k_m[0]], grid[k_m[1]]), xytext=(-9, -3),
                 textcoords="offset points", fontsize=8.5, color=TEXT, ha="right")

    ax2.set_aspect("equal")
    ax2.set_xlabel("Firm 1 price")
    ax2.set_ylabel("Firm 2 price")
    ax2.set_title("B. Average profit gain Δ at each grid profile", loc="left",
                  fontsize=11, fontweight="bold")
    style_axes(ax2)
    cbar = fig.colorbar(mesh, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Δ   (0 = competitive, 1 = full collusion)", color=TEXT, fontsize=9)
    vmin_tick = np.ceil(delta.min() * 10) / 10
    cbar.set_ticks([vmin_tick, 0, 0.25, 0.5, 0.75, 1.0])
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT_2, labelsize=8.5)

    fig.text(0.01, 0.01,
             "Calvano et al. (2020) baseline: logit demand, a_i = 2, c_i = 1, a_0 = 0, μ = 0.25; "
             "grid m = 15, ξ = 0.1. Δ uses continuous benchmarks.",
             fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    print(f"\nSaved {out_path.relative_to(ROOT)}")


def main():
    env = LogitBertrand.calvano_baseline()
    grid = env.price_grid(m=15, xi=0.1)
    print_benchmarks(env, grid)
    print_grid_size_sensitivity(env)
    plot(env, grid, ROOT / "figures" / "phase1_benchmarks.png")


if __name__ == "__main__":
    main()
