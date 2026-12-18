"""Phase 4: commitment without threats.

Firm 0 deploys a learning algorithm; firm 1 commits to a fixed mixed price
distribution chosen to maximize its profit against a best-responding learner
(the Stackelberg commitment LP). Writes

    results/phase4_commitment.npz            per-session outcomes
    results/phase4_commitment_summary.json   LP benchmarks, simulation results, meta-game
    figures/phase4_commitment.png            predicted vs realized profit gains, learner prices

    python experiments/phase4_commitment.py [--sessions 100] [--T 2000000] [--plot-only]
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

from src.agents.match import STATIC  # noqa: E402
from src.commitment import (  # noqa: E402
    best_two_point, expected_profits, pure_leadership, stackelberg_commitment,
)
from src.env.bertrand import LogitBertrand, continuous_benchmarks, grid_nash_equilibria  # noqa: E402
from src.equilibria import extreme_equilibrium  # noqa: E402
from src.metrics import profit_gain  # noqa: E402
from src.plotting import (  # noqa: E402
    REFERENCE, SERIES, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes,
)
from src.tournament import CODES, default_params, meta_game_equilibria, run_batch  # noqa: E402

LEARNERS = ["Q-learning", "Hedge", "Exp3", "Swap-regret", "FTPL"]
MARGINS = {"exact (indifferent learner)": 0.0, "robust (margin 5e-4)": 5e-4}
NPZ = ROOT / "results" / "phase4_commitment.npz"
PHASE3 = ROOT / "results" / "phase3_tournament.npz"


def dist_dict(d):
    return {int(k): round(float(d[k]), 4) for k in np.where(d > 1e-6)[0]}


def analytic(env):
    grid = env.price_grid()
    P = env.grid_profits(grid)
    cb = continuous_benchmarks(env)
    gain = lambda v: float(profit_gain(v, cb.pi_nash[0], cb.pi_monopoly[0]))  # noqa: E731
    rows = {}
    for k, e in zip(["grid Nash (lower)", "grid Nash (upper)"],
                    [grid_nash_equilibria(env, grid)[0], grid_nash_equilibria(env, grid)[-1]]):
        rows[k] = {"committer_gain": gain(P[e][1]), "learner_gain": gain(P[e][0]),
                   "learner_price": float(grid[e[0]]), "committer_avg_price": float(grid[e[1]])}
    for name, c in [("pure price leadership", pure_leadership(P)),
                    ("best two-point mixture (pessimistic ties)", best_two_point(P)),
                    *[(f"mixed commitment, {k}", stackelberg_commitment(P, 0, mg))
                      for k, mg in MARGINS.items()]]:
        b = c.learner_action
        r = P[b, :, 1] / P.max()
        rows[name] = {"committer_gain": gain(c.committer_profit), "learner_gain": gain(c.learner_profit),
                      "learner_price": float(grid[b]), "committer_avg_price": float(c.dist @ grid),
                      "committer_dist": dist_dict(c.dist), "learner_action": b,
                      "committer_regret_if_learner_best_responds": float(r.max() - c.dist @ r)}
    infeasible = []
    for mg in [1e-3, 2e-3, 5e-3]:
        try:
            stackelberg_commitment(P, 0, mg)
        except RuntimeError:
            infeasible.append(mg)
    return rows, infeasible


def simulate(env, sessions, T, seed):
    P = env.grid_profits(env.price_grid())
    m = P.shape[0]
    types, params, sdist, keys = [], [], [], []
    combos = [(mk, a) for mk in MARGINS for a in LEARNERS]
    for k, (mk, a) in enumerate(combos):
        D = stackelberg_commitment(P, 0, MARGINS[mk]).dist
        c = CODES[a]
        for _ in range(sessions):
            types.append([c, STATIC])
            params.append([default_params(c, T, m), np.zeros(4)])
            sdist.append([np.full(m, 1 / m), D])
            keys.append(k)
    res = run_batch(env, types, params, T, T // 10, seed=seed, static_dist=sdist, n_blocks=50)
    return combos, np.array(keys), res


def group(res, keys, k):
    s = keys == k
    se = lambda x: float(x.std(ddof=1) / np.sqrt(x.size))  # noqa: E731
    return {
        "learner_gain": float(res.gain_window[s, 0].mean()), "learner_gain_se": se(res.gain_window[s, 0]),
        "committer_gain": float(res.gain_window[s, 1].mean()), "committer_gain_se": se(res.gain_window[s, 1]),
        "learner_price": float(res.price_window[s, 0].mean()),
        "learner_freq": res.freq_window[s, 0].mean(0).tolist(),
        "learner_ext_regret": float(res.ext_full[s, 0].mean()),
        "learner_swap_regret": float(res.swap_full[s, 0].mean()),
        "committer_ext_regret": float(res.ext_full[s, 1].mean()),
        "committer_swap_regret": float(res.swap_full[s, 1].mean()),
        "learner_ext_regret_window": float(res.ext_window[s, 0].mean()),
        "committer_ext_regret_window": float(res.ext_window[s, 1].mean()),
    }


def meta_game(env, sim_rows, margin_key):
    """Meta-game over {learners from Phase 3} + {Commit}."""
    from phase3_tournament import load_results
    t = load_results(PHASE3)
    names = t.algorithms + ["Commit"]
    k = len(names)
    G = np.full((k, k), np.nan)
    G[:-1, :-1] = t.gain_matrix()
    for i, a in enumerate(t.algorithms):
        row = sim_rows[f"{margin_key} | {a}"]
        G[i, -1] = row["learner_gain"]       # learner a facing the committer
        G[-1, i] = row["committer_gain"]     # committer facing learner a
    P = env.grid_profits(env.price_grid())
    cb = continuous_benchmarks(env)
    D = stackelberg_commitment(P, 0, MARGINS[margin_key]).dist
    G[-1, -1] = float(profit_gain(expected_profits(P, D, D), cb.pi_nash, cb.pi_monopoly).mean())
    eqs = meta_game_equilibria(G)
    return names, G, eqs


def plot(summary, path):
    rows = summary["simulation"]
    an = summary["analytic"]
    mk = "robust (margin 5e-4)"
    pred = an[f"mixed commitment, {mk}"]
    fig, (ax1, ax2) = new_figure(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})

    y = np.arange(len(LEARNERS))[::-1]
    for i, (key, label, color) in enumerate([("learner_gain", "Learner (firm deploying the algorithm)", SERIES[0]),
                                             ("committer_gain", "Committer (fixed distribution)", SERIES[1])]):
        vals = np.array([rows[f"{mk} | {a}"][key] for a in LEARNERS])
        se = np.array([rows[f"{mk} | {a}"][key + "_se"] for a in LEARNERS])
        off = 0.15 if i == 0 else -0.15
        ax1.errorbar(vals, y + off, xerr=1.96 * se, fmt="o", color=color, markersize=8,
                     markeredgecolor=SURFACE, markeredgewidth=1.2, ecolor=color, elinewidth=1.2,
                     label=label, zorder=3)
        ax1.axvline(pred[key], color=color, lw=1.2, ls=(0, (4, 3)), zorder=1)
    for key in ("learner_gain", "committer_gain"):
        ax1.text(pred[key], len(LEARNERS) - 0.45, f"LP prediction {pred[key]:.2f}",
                 ha="center", va="bottom", fontsize=8.5, color=TEXT_2,
                 bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none"))
    ax1.axvline(0, color=REFERENCE, lw=1)
    ax1.set_yticks(y, LEARNERS)
    ax1.set_ylim(-0.6, len(LEARNERS) + 0.35)
    ax1.set_xlim(-0.05, 1.0)
    ax1.set_xlabel("Profit gain Δ (final 10% of periods)")
    ax1.set_title("A. Both firms gain when one commits and the other learns", loc="left",
                  fontsize=11, fontweight="bold", pad=24)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=TEXT)
    style_axes(ax1)
    ax1.xaxis.grid(True, color="#e4e4e4", lw=0.7)
    ax1.set_axisbelow(True)

    grid = np.array(summary["grid"])
    b = pred["learner_action"]
    width = 0.15
    for i, a in enumerate(LEARNERS):
        f = np.array(rows[f"{mk} | {a}"]["learner_freq"])
        ax2.bar(np.arange(len(grid)) + (i - 2) * width, f, width=width, color=
                ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"][i], label=a,
                edgecolor=SURFACE, linewidth=0.5)
    ax2.axvline(b, color=TEXT, lw=1, ls=(0, (1, 2)))
    ax2.text(b + 0.15, 0.97, f"Predicted best\nresponse ({grid[b]:.3f})", fontsize=8.5,
             color=TEXT_2, va="top", transform=ax2.get_xaxis_transform())
    ax2.set_xticks(np.arange(1, 8), [f"{p:.3f}" for p in grid[1:8]])
    ax2.set_xlim(0.5, 7.5)
    ax2.set_xlabel("Learner's price")
    ax2.set_ylabel("Share of final-window periods")
    ax2.set_title("B. Learners settle on the predicted price", loc="left", fontsize=11,
                  fontweight="bold", pad=24)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=TEXT)
    style_axes(ax2, grid_y=True)
    caption(fig, f"{summary['sessions']} sessions per learner, T = {summary['T']:,}. Committer plays the "
                 f"Stackelberg LP distribution with margin 5×10⁻⁴. Error bars: 95% CI.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--T", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "experiments"))
    env = LogitBertrand.calvano_baseline()
    out_json = ROOT / "results" / "phase4_commitment_summary.json"

    if args.plot_only:
        summary = json.loads(out_json.read_text())
    else:
        rows, infeasible = analytic(env)
        t0 = time.time()
        combos, keys, res = simulate(env, args.sessions, args.T, args.seed)
        print(f"Simulated {len(keys)} sessions in {time.time() - t0:.0f}s")
        np.savez_compressed(NPZ, keys=keys, types=res.types, gain_window=res.gain_window,
                            gain_full=res.gain_full, price_window=res.price_window,
                            freq_window=res.freq_window, ext_full=res.ext_full,
                            swap_full=res.swap_full, ext_window=res.ext_window,
                            swap_window=res.swap_window, price_blocks=res.price_blocks)
        sim = {f"{mk} | {a}": group(res, keys, k) for k, (mk, a) in enumerate(combos)}

        # eps-CCE check: every session's play must respect the bound implied by its regrets.
        P = env.grid_profits(env.price_grid())
        cb = continuous_benchmarks(env)
        viol, slack = 0, []
        for i in np.random.default_rng(0).choice(len(keys), 200, replace=False):
            bnd = extreme_equilibrium(P, "cce", eps=res.ext_full[i], maximize=True)
            bound = profit_gain(bnd.profits, cb.pi_nash, cb.pi_monopoly).mean()
            slack.append(bound - res.gain_full[i].mean())
            viol += res.gain_full[i].mean() > bound + 1e-6

        names, G, eqs = meta_game(env, sim, "robust (margin 5e-4)")
        summary = {
            "grid": env.price_grid().tolist(), "sessions": args.sessions, "T": args.T,
            "seed": args.seed, "analytic": rows, "infeasible_margins": infeasible,
            "simulation": sim,
            "eps_cce_check": {"sessions_checked": 200, "violations": int(viol),
                              "min_slack": float(np.min(slack))},
            "meta_game_with_commitment": {
                "algorithms": names,
                "gain_row_vs_col": {a: {b: float(G[i, j]) for j, b in enumerate(names)}
                                    for i, a in enumerate(names)},
                "equilibria": [{"row": {a: float(p) for a, p in zip(names, x) if p > 1e-9},
                                "col": {a: float(p) for a, p in zip(names, y) if p > 1e-9},
                                "row_payoff": float(x @ G @ y)} for x, y in eqs],
            },
        }
        out_json.write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: summary[k] for k in ["analytic", "eps_cce_check",
                                                  "meta_game_with_commitment"]}, indent=2))
        for key, row in sim.items():
            print(f"{key:55s} learner {row['learner_gain']:.3f}  committer {row['committer_gain']:.3f}  "
                  f"learner price {row['learner_price']:.3f}  regrets L {row['learner_ext_regret']:.4f} "
                  f"C {row['committer_ext_regret']:.4f}")
    plot(summary, ROOT / "figures" / "phase4_commitment.png")


if __name__ == "__main__":
    main()
