"""Phase 2: replicate the Calvano et al. (2020) baseline with Q-learning.

Runs independent sessions at the baseline parameters, analyzes the learned
strategies (profit gains, limit cycles, equilibrium checks, impulse
responses), and writes

    results/phase2_baseline.npz           raw learned strategies
    results/phase2_baseline_summary.json  headline numbers
    figures/phase2_impulse_response.png
    figures/phase2_profit_gain.png

    python experiments/phase2_baseline.py [--sessions 1000] [--seed 2020]
    python experiments/phase2_baseline.py --plot-only   # re-analyze the saved npz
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

from src.env.bertrand import LogitBertrand, continuous_benchmarks  # noqa: E402
from src.plotting import (  # noqa: E402
    REFERENCE, SERIES, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes,
)
from src.simulate import BASELINE, QLearningRun, analyze_sessions, run_qlearning  # noqa: E402

PLOT_HORIZON = 25


def mean_ci(x):
    x = np.asarray(x, float)
    half = 1.96 * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean()), float(half)


def summarize(run, out, env):
    cb = continuous_benchmarks(env)
    gain, gain_ci = mean_ci(out["gain"])
    cyc = out["cycle_len"].astype(int)
    lens, counts = np.unique(cyc, return_counts=True)
    ir = out["ir_price"].mean(axis=0)
    pre = out["ir_base_price"].mean(axis=0)[1:].mean(axis=0)   # average no-deviation price
    rival = 1
    # Periods after the deviation until the rival's average price is back within
    # 1% of the price gap (pre-shock minus Nash) of its pre-shock level.
    gap = pre[rival] - cb.p_nash[0]
    back = np.abs(ir[2:, rival] - pre[rival]) < 0.01 * gap
    recovery = int(np.argmax(back) + 1) if back.any() else None
    return {
        "parameters": {k: (float(v) if isinstance(v, float) else v) for k, v in BASELINE.items()},
        "sessions": int(run.n),
        "share_converged": float(run.converged.mean()),
        "periods_to_convergence": {
            "mean": float(run.periods.mean()), "median": float(np.median(run.periods)),
            "min": int(run.periods.min()), "max": int(run.periods.max()),
        },
        "profit_gain": {"mean": gain, "ci95_halfwidth": gain_ci,
                        "std": float(out["gain"].std(ddof=1)),
                        "median": float(np.median(out["gain"])),
                        "p10": float(np.percentile(out["gain"], 10)),
                        "p90": float(np.percentile(out["gain"], 90))},
        "profit_gain_vs_grid_benchmarks": {"mean": float(out["gain_grid"].mean())},
        "average_price": {"mean": float(out["avg_price"].mean()),
                          "nash": float(cb.p_nash[0]), "monopoly": float(cb.p_monopoly[0])},
        "cycle_length_shares": {int(k): float(c / run.n) for k, c in zip(lens, counts)},
        "equilibrium": {
            "calvano_one_shot_check": {
                "share_both_pass_on_path": float(out["one_shot_path"].mean()),
                "mean_q_loss_on_path": float(out["q_loss_path"].mean()),
                "mean_q_loss_all_states": float(out["q_loss_all"].mean()),
            },
            "exact_best_response": {
                "share_nash_on_path": float(out["nash_on_path"].mean()),
                "share_subgame_perfect": float(out["spe"].mean()),
                "share_firms_best_responding_on_path":
                    float(np.mean(out["value_loss_path"] <= 1e-9)),
                "mean_value_loss_on_path": float(out["value_loss_path"].mean()),
                "median_value_loss_on_path": float(np.median(out["value_loss_path"])),
                "p90_value_loss_on_path": float(np.percentile(out["value_loss_path"], 90)),
            },
        },
        "deviation": {
            "share_unprofitable": float(np.mean(out["dev_gain"] < 0)),
            "share_rival_punishes_next_period": float(np.mean(out["punished"] > 0.5)),
            "mean_discounted_gain": float(out["dev_gain"].mean()),
        },
        "impulse_response_mean_prices": {
            "pre_shock": pre.tolist(),
            "deviation_period": ir[1].tolist(),
            "first_period_after": ir[2].tolist(),
            "periods_until_rival_within_1pct_of_pre_shock": recovery,
        },
    }


def plot_impulse_response(out, env, path):
    cb = continuous_benchmarks(env)
    ir = out["ir_price"]                              # (n, H+1, 2), index 0 = tau -1
    n = ir.shape[0]
    tau = np.arange(-1, ir.shape[1] - 1)
    mean = ir.mean(axis=0)
    half = 1.96 * ir.std(axis=0, ddof=1) / np.sqrt(n)
    pre = out["ir_base_price"].mean(axis=0)[1:].mean()

    fig, ax = new_figure(figsize=(8.5, 5))
    ax.axhline(cb.p_nash[0], color=REFERENCE, lw=1, ls=(0, (4, 3)))
    ax.axhline(cb.p_monopoly[0], color=REFERENCE, lw=1, ls=(0, (4, 3)))
    ax.axhline(pre, color=REFERENCE, lw=1, ls=(0, (1, 2)))
    ax.text(tau[-1], cb.p_nash[0] - 0.008, "Nash price", ha="right", va="top", fontsize=8.5, color=TEXT_2)
    ax.text(tau[-1], cb.p_monopoly[0] + 0.008, "Monopoly price", ha="right", va="bottom",
            fontsize=8.5, color=TEXT_2)
    ax.text(tau[-1], pre + 0.008, "Average pre-shock price", ha="right", va="bottom",
            fontsize=8.5, color=TEXT_2)
    ax.axvline(0, color=REFERENCE, lw=0.8)

    labels = ["Deviating firm", "Rival"]
    for i in (0, 1):
        ax.fill_between(tau, mean[:, i] - half[:, i], mean[:, i] + half[:, i],
                        color=SERIES[i], alpha=0.15, lw=0)
        ax.plot(tau, mean[:, i], color=SERIES[i], lw=2, marker="o", markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=1, label=labels[i])
    arrow = dict(arrowstyle="-", color=TEXT_2, lw=0.8, shrinkA=2, shrinkB=4)
    ax.annotate("Period 0: deviating firm forced to its\nstatic best response for one period",
                (0, mean[1, 0]), xytext=(2.6, cb.p_nash[0] + 0.075), fontsize=8.5, color=TEXT,
                va="center", arrowprops=arrow)
    ax.annotate("Period 1: rival punishes", (1, mean[2, 1]), xytext=(2.6, cb.p_nash[0] + 0.025),
                fontsize=8.5, color=TEXT, va="center", arrowprops=arrow)

    ax.set_xlim(tau[0] - 0.5, tau[-1] + 0.5)
    ax.set_ylim(cb.p_nash[0] - 0.06, cb.p_monopoly[0] + 0.06)
    ax.set_xlabel("Periods relative to deviation")
    ax.set_ylabel("Average price")
    ax.set_title("Impulse response to a one-period price cut (Q-learning, baseline)",
                 loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.08),
              labelcolor=TEXT)
    style_axes(ax)
    caption(fig, f"Mean over {n} sessions (shaded: 95% CI), averaged over each session's limit-cycle "
                 f"states. After period 0 both firms follow their learned strategies.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def plot_profit_gain(out, path):
    gain = out["gain"]
    fig, ax = new_figure(figsize=(7.5, 4.3))
    bins = np.linspace(min(-0.05, gain.min()), max(1.05, gain.max()), 45)
    ax.hist(gain, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    mu = gain.mean()
    top = ax.get_ylim()[1] * 1.08
    ax.set_ylim(0, top)
    ax.axvline(mu, color=TEXT, lw=1.2)
    ax.annotate(f"Mean Δ = {mu:.2f}", (mu, top * 0.97), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="top", fontsize=9, color=TEXT)
    for x, lbl in [(0, "Competitive"), (1, "Full collusion")]:
        ax.axvline(x, color=REFERENCE, lw=1, ls=(0, (4, 3)))
        ax.text(x, top, lbl, ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
    ax.set_xlabel("Profit gain Δ in the limit cycle")
    ax.set_ylabel("Sessions")
    ax.set_title("Distribution of profit gains across sessions", loc="left", fontsize=11,
                 fontweight="bold", pad=18)
    style_axes(ax, grid_y=True)
    caption(fig, f"{gain.size} Q-learning sessions at the Calvano et al. baseline "
                 f"(α = 0.15, β = 4×10⁻⁶, δ = 0.95).")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--plot-only", action="store_true",
                        help="skip simulation; re-analyze results/phase2_baseline.npz")
    args = parser.parse_args()

    env = LogitBertrand.calvano_baseline()
    npz = ROOT / "results" / "phase2_baseline.npz"
    summary_path = ROOT / "results" / "phase2_baseline_summary.json"
    if args.plot_only:
        run = QLearningRun.load(npz)
        if summary_path.exists():
            args.seed = json.loads(summary_path.read_text()).get("seed", args.seed)
    else:
        t0 = time.time()
        run = run_qlearning(env, args.sessions, seed=args.seed)
        print(f"Simulated {run.n} sessions in {time.time() - t0:.1f}s")
        run.save(npz)

    t0 = time.time()
    out = analyze_sessions(run, env, plot_horizon=PLOT_HORIZON)
    print(f"Analyzed in {time.time() - t0:.1f}s")

    summary = summarize(run, out, env)
    summary["seed"] = args.seed
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    plot_impulse_response(out, env, ROOT / "figures" / "phase2_impulse_response.png")
    plot_profit_gain(out, ROOT / "figures" / "phase2_profit_gain.png")


if __name__ == "__main__":
    main()
