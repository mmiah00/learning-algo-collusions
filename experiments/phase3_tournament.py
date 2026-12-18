"""Phase 3: no-regret learners and the algorithm tournament.

Every algorithm (Q-learning, Hedge, Exp3, Blum-Mansour swap-regret, FTPL)
plays every other, including itself, for T periods. Writes

    results/phase3_tournament.npz            per-session outcomes
    results/phase3_tournament_summary.json   matrices, meta-game equilibria, regret checks
    figures/phase3_tournament.png            profit-gain heatmap (row algo vs column algo)
    figures/phase3_price_dynamics.png        self-play prices over time
    figures/phase3_regret_frontier.png       profit gain vs measured regret, with eps-CCE bound

    python experiments/phase3_tournament.py [--sessions 100] [--T 2000000] [--plot-only]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.bertrand import LogitBertrand, continuous_benchmarks, grid_nash_equilibria  # noqa: E402
from src.equilibria import extreme_equilibrium, max_gain_frontier  # noqa: E402
from src.metrics import profit_gain  # noqa: E402
from src.plotting import (  # noqa: E402
    DIVERGING, REFERENCE, SERIES, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes,
)
from src.tournament import best_responses, meta_game_equilibria, run_tournament  # noqa: E402

ALGORITHMS = ["Q-learning", "Hedge", "Exp3", "Swap-regret", "FTPL"]
# Five series in fixed categorical order (slots 1-5).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
NPZ = ROOT / "results" / "phase3_tournament.npz"


def save_results(t, path):
    r = t.results
    np.savez_compressed(path, algorithms=np.array(t.algorithms), pair=t.pair,
                        n_sessions=t.n_sessions, T=r.T, window=r.window, types=r.types,
                        params=r.params, gain_full=r.gain_full, gain_window=r.gain_window,
                        price_window=r.price_window, freq_window=r.freq_window,
                        ext_full=r.ext_full, swap_full=r.swap_full, ext_window=r.ext_window,
                        swap_window=r.swap_window, price_blocks=r.price_blocks)


def load_results(path):
    from src.tournament import MatchResults, Tournament
    f = np.load(path)
    res = MatchResults(**{k: f[k] for k in ["types", "params", "gain_full", "gain_window",
                                           "price_window", "freq_window", "ext_full",
                                           "swap_full", "ext_window", "swap_window",
                                           "price_blocks"]},
                       T=int(f["T"]), window=int(f["window"]))
    return Tournament(algorithms=[str(a) for a in f["algorithms"]], results=res,
                      pair=f["pair"], n_sessions=int(f["n_sessions"]))


def frontier_check(t, env):
    """Every session's full-horizon play is an eps-CCE with eps = its regrets, so its
    joint profit cannot exceed the eps-CCE maximum. Count violations (should be 0)."""
    profits = env.grid_profits(env.price_grid())
    cb = continuous_benchmarks(env)
    r = t.results
    gains = r.gain_full.mean(axis=1)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(gains), size=min(300, len(gains)), replace=False)
    violations, slack = 0, []
    for i in idx:
        b = extreme_equilibrium(profits, "cce", eps=r.ext_full[i], maximize=True)
        bound = profit_gain(b.profits, cb.pi_nash, cb.pi_monopoly).mean()
        slack.append(bound - gains[i])
        violations += gains[i] > bound + 1e-6
    return {"sessions_checked": int(len(idx)), "violations": int(violations),
            "min_slack": float(np.min(slack))}


def summarize(t, env):
    G = t.gain_matrix()
    eqs = meta_game_equilibria(G)
    cb = continuous_benchmarks(env)
    grid = env.price_grid()
    upper = grid_nash_equilibria(env, grid)[-1]
    upper_gain = float(profit_gain(env.profit(grid[list(upper)]), cb.pi_nash, cb.pi_monopoly).mean())
    algs = t.algorithms

    def mat(x):
        return {a: {b: float(x[i, j]) for j, b in enumerate(algs)} for i, a in enumerate(algs)}

    return {
        "algorithms": algs,
        "sessions_per_pair": t.n_sessions,
        "T": t.results.T,
        "window": t.results.window,
        "gain_row_vs_col_window": mat(G),
        "gain_se_window": mat(t.standard_errors()),
        "gain_row_vs_col_full": mat(t.gain_matrix(window=False)),
        "joint_gain_window": mat(t.joint_gain_matrix()),
        "avg_price_window": mat(t.price_matrix()),
        "external_regret_full": mat(t.regret_matrix("ext")),
        "swap_regret_full": mat(t.regret_matrix("swap")),
        "external_regret_window": mat(t.regret_matrix("ext", window=True)),
        "swap_regret_window": mat(t.regret_matrix("swap", window=True)),
        "best_response_to_each_column": {b: algs[k] for b, k in zip(algs, best_responses(G))},
        "meta_game_equilibria": [
            {"row": {a: float(p) for a, p in zip(algs, x) if p > 1e-9},
             "col": {a: float(p) for a, p in zip(algs, y) if p > 1e-9},
             "row_payoff": float(x @ G @ y)}
            for x, y in eqs],
        "upper_grid_equilibrium_gain": upper_gain,
        "eps_cce_frontier_check": frontier_check(t, env),
    }


def plot_heatmap(t, path):
    G = t.gain_matrix()
    se = t.standard_errors()
    k = len(t.algorithms)
    fig, ax = new_figure(figsize=(7.6, 6.2))
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)   # symmetric: color tracks |Δ|
    mesh = ax.pcolormesh(np.arange(k + 1), np.arange(k + 1), G, cmap=DIVERGING, norm=norm,
                         edgecolors=SURFACE, linewidth=2)
    for i in range(k):
        for j in range(k):
            v = G[i, j]
            dark = abs(norm(v) - 0.5) > 0.32
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=11,
                    color=SURFACE if dark else TEXT, fontweight="bold")
            ax.text(j + 0.5, i + 0.24, f"±{1.96 * se[i, j]:.2f}", ha="center", va="center",
                    fontsize=7.5, color=SURFACE if dark else TEXT_2)
    ax.set_xticks(np.arange(k) + 0.5, t.algorithms)
    ax.set_yticks(np.arange(k) + 0.5, t.algorithms)
    ax.invert_yaxis()
    ax.set_xlabel("Rival's algorithm")
    ax.set_ylabel("Own algorithm")
    ax.set_aspect("equal")
    style_axes(ax)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Profit gain Δ of the row algorithm against the column algorithm",
                 loc="left", fontsize=11, fontweight="bold")
    cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Δ   (0 = competitive, 1 = monopoly)", color=TEXT, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8.5)
    caption(fig, f"{t.n_sessions} sessions per pairing, T = {t.results.T:,} periods; Δ over the "
                 f"last {t.results.window:,} periods. Small numbers: 95% CI.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def plot_dynamics(t, env, path):
    cb = continuous_benchmarks(env)
    r = t.results
    T = r.T
    n_blocks = r.price_blocks.shape[1]
    x = (np.arange(n_blocks) + 0.5) * T / n_blocks / 1e6
    fig, ax = new_figure(figsize=(9, 5))
    for y, lbl in [(cb.p_nash[0], "Nash price"), (cb.p_monopoly[0], "Monopoly price")]:
        ax.axhline(y, color=REFERENCE, lw=1, ls=(0, (4, 3)))
        ax.text(x[0], y + 0.006, lbl, fontsize=8.5, color=TEXT_2, va="bottom")
    ends = []
    for a_idx, name in enumerate(t.algorithms):
        sel = (t.pair[:, 0] == a_idx) & (t.pair[:, 1] == a_idx)
        series = r.price_blocks[sel].mean(axis=(0, 2))
        ax.plot(x, series, color=COLORS[a_idx], lw=2, label=name)
        ends.append((series[-1], name, a_idx))
    # Direct labels at the right end, nudged apart so they don't collide.
    ends.sort()
    placed = []
    for y, name, a_idx in ends:
        y_lbl = y if not placed else max(y, placed[-1] + 0.018)
        placed.append(y_lbl)
        ax.text(x[-1] + T / 1e6 * 0.015, y_lbl, name, fontsize=9, color=TEXT, va="center")
    ax.set_xlim(0, T / 1e6 * 1.13)
    ax.set_ylim(cb.p_nash[0] - 0.06, cb.p_monopoly[0] + 0.05)
    ax.set_xlabel("Period (millions)")
    ax.set_ylabel("Average price (both firms)")
    ax.set_title("Self-play: average price over time", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(0.88, 0.5),
              labelcolor=TEXT)
    style_axes(ax, grid_y=True)
    caption(fig, f"Mean over {t.n_sessions} self-play sessions per algorithm, in blocks of "
                 f"{T // n_blocks:,} periods.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def plot_frontier(t, env, path):
    profits = env.grid_profits(env.price_grid())
    cb = continuous_benchmarks(env)
    r = t.results
    eps_max = r.ext_full.max(axis=1)
    gain = r.gain_full.mean(axis=1)
    has_ql = (r.types == 0)
    groups = [("Both Q-learning", has_ql.all(axis=1), SERIES[0]),
              ("One Q-learner vs. no-regret learner", has_ql.any(axis=1) & ~has_ql.all(axis=1), SERIES[1]),
              ("Both no-regret learners", ~has_ql.any(axis=1), SERIES[2])]
    eps_grid = np.concatenate([[0], np.geomspace(1e-4, max(0.2, eps_max.max() * 1.1), 40)])
    frontier = max_gain_frontier(profits, cb.pi_nash, cb.pi_monopoly, eps_grid, "cce")

    fig, ax = new_figure(figsize=(8.5, 5.2))
    ax.plot(eps_grid, frontier, color=TEXT, lw=1.8, zorder=3)
    ax.fill_between(eps_grid, frontier, 1.1, color=REFERENCE, alpha=0.12, lw=0)
    ax.text(eps_grid[len(eps_grid) // 3], 1.02, "Infeasible for any ε-coarse correlated equilibrium",
            fontsize=8.5, color=TEXT_2, va="center")
    for name, sel, color in groups:
        ax.scatter(eps_max[sel], gain[sel], s=14, color=color, alpha=0.7, edgecolor="none",
                   label=f"{name} ({sel.sum()})", zorder=2)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlim(0, eps_grid[-1])
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("Larger of the two firms' average external regret (share of max profit)")
    ax.set_ylabel("Average profit gain Δ (whole horizon)")
    ax.set_title("Collusion requires regret: profit gain vs. measured regret", loc="left",
                 fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT, markerscale=1.6)
    style_axes(ax, grid_y=True)
    caption(fig, "Black line: largest profit gain consistent with both firms' regret ≤ ε "
                 "(linear program over ε-CCE of the grid game). Each dot is one session.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--T", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    env = LogitBertrand.calvano_baseline()

    if args.plot_only:
        t = load_results(NPZ)
    else:
        t0 = time.time()
        t = run_tournament(env, ALGORITHMS, n_sessions=args.sessions, T=args.T,
                           window=args.T // 10, seed=args.seed)
        print(f"Tournament: {t.pair.shape[0]} sessions in {time.time() - t0:.0f}s")
        save_results(t, NPZ)
        summary = summarize(t, env)
        summary["seed"] = args.seed
        (ROOT / "results" / "phase3_tournament_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: summary[k] for k in ["gain_row_vs_col_window", "meta_game_equilibria",
                                                  "best_response_to_each_column",
                                                  "eps_cce_frontier_check"]}, indent=2))

    plot_heatmap(t, ROOT / "figures" / "phase3_tournament.png")
    plot_dynamics(t, env, ROOT / "figures" / "phase3_price_dynamics.png")
    plot_frontier(t, env, ROOT / "figures" / "phase3_regret_frontier.png")


if __name__ == "__main__":
    main()
