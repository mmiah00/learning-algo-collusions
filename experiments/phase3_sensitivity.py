"""Phase 3 robustness: learning rates and horizon for no-regret learners in self-play.

* Learning-rate sweep: each no-regret algorithm plays itself with its
  theory-tuned learning rate multiplied by 0.1 ... 100 (FTPL: perturbation
  scale divided by the multiplier).
* Horizon sweep: Hedge and Exp3 self-play for T = 10^4 ... 10^7 with
  theory-tuned rates, to show regret and profit gain shrinking with T.

Writes results/phase3_sensitivity.npz, results/phase3_sensitivity_summary.json
and figures/phase3_learning_rates.png.

    python experiments/phase3_sensitivity.py [--sessions 50] [--plot-only]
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
from src.plotting import REFERENCE, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes  # noqa: E402
from src.tournament import CODES, default_params, run_batch  # noqa: E402

ALGOS = ["Hedge", "Exp3", "Swap-regret", "FTPL"]
COLORS = {"Hedge": "#f47230", "Exp3": "#00b894", "Swap-regret": "#f2a600", "FTPL": "#ee7fac"}
MULTS = np.array([0.1, 0.3, 1, 3, 10, 30, 100])
HORIZONS = np.array([10_000, 100_000, 1_000_000, 10_000_000])
NPZ = ROOT / "results" / "phase3_sensitivity.npz"


def group_stats(res, keys, n_keys):
    out = {}
    for name, v in [("gain", res.gain_window.mean(1)), ("gain_full", res.gain_full.mean(1)),
                    ("ext", res.ext_full.max(1)), ("swap", res.swap_full.max(1)),
                    ("price", res.price_window.mean(1))]:
        out[name] = np.array([v[keys == k].mean() for k in range(n_keys)])
        out[name + "_se"] = np.array([v[keys == k].std(ddof=1) / np.sqrt((keys == k).sum())
                                      for k in range(n_keys)])
    return out


def run_learning_rates(env, sessions, T, seed):
    m = 15
    combos = [(a, mult) for a in ALGOS for mult in MULTS]
    types, params, keys = [], [], []
    for k, (a, mult) in enumerate(combos):
        c = CODES[a]
        p = default_params(c, T, m, eta_mult=mult)
        for _ in range(sessions):
            types.append([c, c])
            params.append([p, p])
            keys.append(k)
    res = run_batch(env, types, params, T, T // 10, seed=seed, n_blocks=20)
    stats = group_stats(res, np.array(keys), len(combos))
    return {k: v.reshape(len(ALGOS), len(MULTS)) for k, v in stats.items()}


def run_horizons(env, sessions, seed):
    m = 15
    out = {}
    for a in ["Hedge", "Exp3"]:
        rows = []
        for T in HORIZONS:
            c = CODES[a]
            p = default_params(c, int(T), m)
            res = run_batch(env, [[c, c]] * sessions, [[p, p]] * sessions, int(T), int(T) // 10,
                            seed=seed + int(T) % 9973, n_blocks=10)
            rows.append(group_stats(res, np.zeros(sessions, int), 1))
        out[a] = {k: np.array([r[k][0] for r in rows]) for k in rows[0]}
    return out


def plot(lr, env, path):
    profits = env.grid_profits(env.price_grid())
    cb = continuous_benchmarks(env)
    fig, (ax1, ax2) = new_figure(1, 2, figsize=(13, 4.8))
    for i, a in enumerate(ALGOS):
        for ax, key in [(ax1, "gain"), (ax2, "ext")]:
            y, half = lr[key][i], 1.96 * lr[key + "_se"][i]
            ax.fill_between(MULTS, y - half, y + half, color=COLORS[a], alpha=0.15, lw=0)
            ax.plot(MULTS, y, color=COLORS[a], lw=2, marker="o", markersize=5.5,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=a)
    ax1.axhline(0.1166, color=REFERENCE, lw=1, ls=(0, (1, 2)))
    ax1.text(1.4, 0.1166 + 0.004, "Most collusive CCE (upper grid Nash)", fontsize=8.5,
             color=TEXT_2, va="bottom")
    ax1.axhline(0, color=REFERENCE, lw=1, ls=(0, (4, 3)))
    ax1.set_ylabel("Average profit gain Δ (final 10% of periods)")
    ax1.set_title("A. Profit gain in self-play", loc="left", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Average external regret (larger of the two firms)")
    ax2.set_yscale("log")
    ax2.set_title("B. Measured regret in self-play", loc="left", fontsize=11, fontweight="bold")
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(MULTS, [f"{m:g}\u00d7" for m in MULTS])
        ax.minorticks_off()
        ax.axvline(1, color=REFERENCE, lw=0.8)
        ax.set_xlabel("Learning rate relative to the theory-tuned value")
        style_axes(ax, grid_y=True)
    ax1.text(1.08, ax1.get_ylim()[1] * 0.97, "theory-tuned rate", fontsize=8.5, color=TEXT_2, va="top")
    ax1.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.92), labelcolor=TEXT)
    caption(fig, "Self-play, T = 2,000,000 periods. FTPL's multiplier divides its perturbation "
                 "scale. Shaded: 95% CI across sessions.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=50)
    parser.add_argument("--T", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    env = LogitBertrand.calvano_baseline()

    if args.plot_only:
        with np.load(NPZ) as f:
            lr = {k[3:]: f[k] for k in f.files if k.startswith("lr_")}
    else:
        t0 = time.time()
        lr = run_learning_rates(env, args.sessions, args.T, args.seed)
        print(f"Learning-rate sweep in {time.time() - t0:.0f}s")
        t0 = time.time()
        hz = run_horizons(env, args.sessions, args.seed + 1)
        print(f"Horizon sweep in {time.time() - t0:.0f}s")
        np.savez_compressed(NPZ, mults=MULTS, horizons=HORIZONS,
                            **{f"lr_{k}": v for k, v in lr.items()},
                            **{f"hz_{a}_{k}": v for a, d in hz.items() for k, v in d.items()})
        summary = {
            "sessions": args.sessions, "T": args.T, "multipliers": MULTS.tolist(),
            "learning_rate_sweep": {a: {k: lr[k][i].tolist() for k in
                                        ["gain", "gain_se", "ext", "swap", "price"]}
                                    for i, a in enumerate(ALGOS)},
            "horizon_sweep": {"horizons": HORIZONS.tolist(),
                              **{a: {k: d[k].tolist() for k in ["gain", "gain_full", "ext", "swap"]}
                                 for a, d in hz.items()}},
            "seed": args.seed,
        }
        (ROOT / "results" / "phase3_sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    plot(lr, env, ROOT / "figures" / "phase3_learning_rates.png")


if __name__ == "__main__":
    main()
