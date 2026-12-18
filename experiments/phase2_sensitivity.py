"""Phase 2: sensitivity of the Q-learning results to alpha, beta and delta.

* alpha x beta grid (Calvano et al., Figures 1-2): 10 x 10 cells over
  alpha in [0.025, 0.25] and beta in [0.2, 2.0] x 1e-5, at delta = 0.95.
* delta sweep (Calvano et al., Figure 3) at alpha = 0.15, beta = 4e-6.

Writes results/phase2_sensitivity.npz, results/phase2_sensitivity_summary.json,
figures/phase2_alpha_beta.png and figures/phase2_delta.png.

    python experiments/phase2_sensitivity.py [--sessions-grid 100] [--sessions-delta 500]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.bertrand import (  # noqa: E402
    LogitBertrand, continuous_benchmarks, grid_monopoly, grid_nash_equilibria,
)
from src.metrics import profit_gain, static_best_response  # noqa: E402
from src.plotting import (  # noqa: E402
    REFERENCE, SEQUENTIAL, SERIES, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes,
)
from src.simulate import BASELINE, analyze_sessions, run_qlearning  # noqa: E402

ALPHAS = np.round(np.linspace(0.025, 0.25, 10), 4)
BETAS = np.round(np.linspace(0.2, 2.0, 10), 4) * 1e-5
DELTAS = np.array([0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])


def cell_stats(run, out, keys):
    """Group per-session outcomes by parameter cell."""
    stats = {}
    for name, values in [
        ("gain", out["gain"]),
        ("one_shot_eq", out["one_shot_path"].astype(float)),
        ("exact_eq", out["nash_on_path"].astype(float)),
        ("value_loss", out["value_loss_path"].mean(axis=1)),
        ("q_loss", out["q_loss_path"].mean(axis=1)),
        ("periods", run.periods.astype(float)),
        ("converged", run.converged.astype(float)),
        ("dev_unprofitable", (out["dev_gain"] < 0).astype(float)),
    ]:
        groups = [values[keys == k] for k in np.unique(keys)]
        stats[name] = np.array([g.mean() for g in groups])
        stats[name + "_se"] = np.array([g.std(ddof=1) / np.sqrt(g.size) for g in groups])
    return stats


def grim_trigger_threshold(env, grid):
    """Smallest delta at which grim trigger (monopoly / grid-Nash reversion) is an SPE."""
    profits = env.grid_profits(grid)
    k_m = grid_monopoly(env, grid)[0]
    k_n = grid_nash_equilibria(env, grid)[0][0]
    pi_m = profits[k_m, k_m, 0]
    pi_n = profits[k_n, k_n, 0]
    pi_d = profits[static_best_response(profits, 0, k_m), k_m, 0]
    return float((pi_d - pi_m) / (pi_d - pi_n))


def plot_alpha_beta(stats, path):
    panels = [
        ("gain", "A. Average profit gain Δ", "{:.2f}", (0.6, 0.95)),
        ("one_shot_eq", "B. Equilibrium share,\none-shot check (paper's definition)", "{:.0%}", (0, 1)),
        ("value_loss", "C. Exploitability: gain to an informed\nrival from best-responding", "{:.0%}", (0, None)),
    ]
    fig, axes = new_figure(1, 3, figsize=(15, 5.2))
    da, db = ALPHAS[1] - ALPHAS[0], (BETAS[1] - BETAS[0]) * 1e5
    a_edges = np.append(ALPHAS - da / 2, ALPHAS[-1] + da / 2)
    b_edges = np.append(BETAS * 1e5 - db / 2, BETAS[-1] * 1e5 + db / 2)
    ia = int(np.argmin(np.abs(ALPHAS - BASELINE["alpha"])))
    ib = int(np.argmin(np.abs(BETAS - BASELINE["beta"])))
    for ax, (key, title, fmt, (lo, hi)) in zip(axes, panels):
        z = stats[key].reshape(len(ALPHAS), len(BETAS))
        mesh = ax.pcolormesh(b_edges, a_edges, z, cmap=SEQUENTIAL, vmin=lo,
                             vmax=hi if hi is not None else z.max(),
                             edgecolors=SURFACE, linewidth=1.0)
        ax.add_patch(matplotlib_rect(BETAS[ib] * 1e5 - db / 2, ALPHAS[ia] - da / 2, db, da))
        ax.annotate(f"Baseline\n{fmt.format(z[ia, ib])}", (BETAS[ib] * 1e5 + db / 2, ALPHAS[ia]),
                    xytext=(4, 0), textcoords="offset points", fontsize=8, color=TEXT,
                    va="center", bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
        ax.set_xlabel("β × 10⁵  (exploration decay)")
        ax.set_ylabel("α  (learning rate)")
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        style_axes(ax)
        cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=TEXT_2, labelsize=8.5)
        if fmt.endswith("%}"):
            cb.ax.yaxis.set_major_formatter(matplotlib_pct())
    caption(fig, "Each cell: mean over independent Q-learning sessions at δ = 0.95. "
                 "Less exploration = larger β (right). Outlined cell: baseline α = 0.15, "
                 "β = 0.4×10⁻⁵.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, path, ROOT)


def matplotlib_rect(x, y, w, h):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), w, h, fill=False, ec=TEXT, lw=1.6, zorder=3)


def matplotlib_pct():
    from matplotlib.ticker import PercentFormatter
    return PercentFormatter(1.0, decimals=0)


def plot_delta(stats, grid_eq_gain, threshold, path):
    fig, ax = new_figure(figsize=(8, 4.6))
    mean, half = stats["gain"], 1.96 * stats["gain_se"]
    ax.axhline(0, color=REFERENCE, lw=1, ls=(0, (4, 3)))
    ax.axhline(grid_eq_gain, color=REFERENCE, lw=1, ls=(0, (1, 2)))
    ax.text(1.0, grid_eq_gain - 0.015, "Upper grid Nash equilibrium (discretization alone)",
            fontsize=8.5, color=TEXT_2, va="top", ha="right")
    ax.axvline(threshold, color=REFERENCE, lw=1, ls=(0, (1, 2)))
    ax.text(threshold + 0.01, 0.97, f"Grim trigger sustains\nmonopoly for δ ≥ {threshold:.2f}",
            fontsize=8.5, color=TEXT_2, va="top")
    ax.fill_between(DELTAS, mean - half, mean + half, color=SERIES[0], alpha=0.15, lw=0)
    ax.plot(DELTAS, mean, color=SERIES[0], lw=2, marker="o", markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.2)
    k = int(np.where(np.isclose(DELTAS, 0.95))[0][0])
    ax.annotate(f"Baseline δ = 0.95: {mean[k]:.2f}", (DELTAS[k], mean[k]), xytext=(-8, 8),
                textcoords="offset points", ha="right", fontsize=8.5, color=TEXT)
    ax.set_xlim(-0.03, 1.02)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlabel("Discount factor δ")
    ax.set_ylabel("Average profit gain Δ")
    ax.set_title("Profit gain as a function of the discount factor", loc="left", fontsize=11,
                 fontweight="bold")
    style_axes(ax, grid_y=True)
    caption(fig, "α = 0.15, β = 4×10⁻⁶. Shaded: 95% CI across sessions.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions-grid", type=int, default=100)
    parser.add_argument("--sessions-delta", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw figures from results/phase2_sensitivity.npz")
    args = parser.parse_args()
    env = LogitBertrand.calvano_baseline()
    cb = continuous_benchmarks(env)
    grid = env.price_grid()
    upper_eq = grid_nash_equilibria(env, grid)[-1]
    grid_eq_gain = float(profit_gain(env.profit(grid[list(upper_eq)]), cb.pi_nash, cb.pi_monopoly).mean())
    threshold = grim_trigger_threshold(env, grid)

    if args.plot_only:
        with np.load(ROOT / "results" / "phase2_sensitivity.npz") as f:
            grid_stats = {k[5:]: f[k] for k in f.files if k.startswith("grid_")}
            delta_stats = {k[6:]: f[k] for k in f.files if k.startswith("delta_")}
        plot_alpha_beta(grid_stats, ROOT / "figures" / "phase2_alpha_beta.png")
        plot_delta(delta_stats, grid_eq_gain, threshold, ROOT / "figures" / "phase2_delta.png")
        return

    # alpha x beta grid
    A, B = np.meshgrid(ALPHAS, BETAS, indexing="ij")
    reps = args.sessions_grid
    cell = np.repeat(np.arange(A.size), reps)
    t0 = time.time()
    run = run_qlearning(env, seed=args.seed, alpha=np.repeat(A.ravel(), reps),
                        beta=np.repeat(B.ravel(), reps))
    print(f"alpha x beta grid: {run.n} sessions in {time.time() - t0:.0f}s")
    out = analyze_sessions(run, env)
    grid_stats = cell_stats(run, out, cell)

    # delta sweep
    reps_d = args.sessions_delta
    t0 = time.time()
    run_d = run_qlearning(env, seed=args.seed + 1, delta=np.repeat(DELTAS, reps_d))
    print(f"delta sweep: {run_d.n} sessions in {time.time() - t0:.0f}s")
    out_d = analyze_sessions(run_d, env)
    delta_stats = cell_stats(run_d, out_d, np.repeat(np.arange(DELTAS.size), reps_d))

    np.savez_compressed(ROOT / "results" / "phase2_sensitivity.npz", alphas=ALPHAS, betas=BETAS,
                        deltas=DELTAS, **{f"grid_{k}": v for k, v in grid_stats.items()},
                        **{f"delta_{k}": v for k, v in delta_stats.items()})

    g = {k: v.reshape(len(ALPHAS), len(BETAS)) for k, v in grid_stats.items()}
    ia_mid = int(np.argmin(np.abs(ALPHAS - 0.125)))
    ib_mid = int(np.argmin(np.abs(BETAS - 1e-5)))
    summary = {
        "alpha_beta_grid": {
            "alphas": ALPHAS.tolist(), "betas": BETAS.tolist(), "sessions_per_cell": reps,
            "gain_range": [float(g["gain"].min()), float(g["gain"].max())],
            "one_shot_eq_range": [float(g["one_shot_eq"].min()), float(g["one_shot_eq"].max())],
            "exact_eq_max": float(g["exact_eq"].max()),
            "value_loss_range": [float(g["value_loss"].min()), float(g["value_loss"].max())],
            "q_loss_max": float(g["q_loss"].max()),
            "share_converged_min": float(g["converged"].min()),
            "dev_unprofitable_range": [float(g["dev_unprofitable"].min()),
                                       float(g["dev_unprofitable"].max())],
            "midpoint_alpha_0.125_beta_1e-5": {
                "mean_periods": float(g["periods"][ia_mid, ib_mid]),
                "gain": float(g["gain"][ia_mid, ib_mid]),
            },
            "periods_range": [float(g["periods"].min()), float(g["periods"].max())],
            "corr_gain_one_shot_eq_across_cells": float(np.corrcoef(grid_stats["gain"],
                                                                    grid_stats["one_shot_eq"])[0, 1]),
        },
        "delta_sweep": {
            "deltas": DELTAS.tolist(), "sessions_per_delta": reps_d,
            "gain": delta_stats["gain"].tolist(),
            "gain_ci95_halfwidth": (1.96 * delta_stats["gain_se"]).tolist(),
            "one_shot_eq": delta_stats["one_shot_eq"].tolist(),
            "exact_eq": delta_stats["exact_eq"].tolist(),
            "value_loss": delta_stats["value_loss"].tolist(),
            "share_converged": delta_stats["converged"].tolist(),
        },
        "grim_trigger_delta_threshold": threshold,
        "upper_grid_equilibrium_gain": grid_eq_gain,
        "seed": args.seed,
    }
    (ROOT / "results" / "phase2_sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    plot_alpha_beta(grid_stats, ROOT / "figures" / "phase2_alpha_beta.png")
    plot_delta(delta_stats, grid_eq_gain, threshold, ROOT / "figures" / "phase2_delta.png")


if __name__ == "__main__":
    main()
