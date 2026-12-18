"""Phase 5: learning market makers competing on quoted spreads.

Two dealers quote half-spreads on a tick grid (see src/env/market_making.py).
For each tick size this script computes the stage-game benchmarks (grid Nash
equilibria and the range of profit gains over all CCEs and CEs), then runs
self-play sessions of Q-learning, Hedge, Exp3 and the swap-regret learner and
measures spreads, profit gains, taker costs, regrets, Q-learning convergence
and odd/even tick clustering (Christie & Schultz, 1994). Writes

    results/phase5_market_making.npz             per-session outcomes
    results/phase5_market_making_summary.json    benchmarks and summary statistics
    figures/phase5_market_making.png             profit gain and spread vs. tick size
    figures/phase5_spreads.png                   best-quote distributions at the finest tick

    python experiments/phase5_market_making.py [--sessions 100] [--plot-only]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env.market_making import MarketMaking, best_spread_distribution  # noqa: E402
from src.equilibria import extreme_equilibrium, pure_nash  # noqa: E402
from src.plotting import (  # noqa: E402
    GRIDLINE, REFERENCE, SERIES, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes,
)
from src.simulate import BASELINE  # noqa: E402
from src.tournament import CODES, default_params, run_batch  # noqa: E402

TICKS = [0.5, 0.25, 0.125, 0.0625]
TICK_LABELS = ["1/2", "1/4", "1/8", "1/16"]
ALGORITHMS = ["Q-learning", "Hedge", "Exp3", "Swap-regret"]
T_NOREGRET = 2_000_000
T_QL_FIXED = 5_000_000
T_LONG = 10_000_000
NPZ = ROOT / "results" / "phase5_market_making.npz"
SUMMARY = ROOT / "results" / "phase5_market_making_summary.json"
FIELDS = ["gain_full", "gain_window", "freq_window", "joint_window", "ext_full", "swap_full",
          "ext_window", "swap_window", "conv_time", "price_blocks"]


def ql_schedule(m: int):
    """Exploration rate scaled so each state-action pair gets as many expected
    exploratory visits as in Calvano's m = 15 baseline (cells grow as m^3), and
    a horizon long enough for exploration to die out (eps_T = e^-20)."""
    beta = BASELINE["beta"] * (15 / m) ** 3
    T = int(max(2e6, np.ceil(20 / beta / 1e6) * 1e6))
    return beta, T


# ---------------------------------------------------------------------------
# Stage-game benchmarks
# ---------------------------------------------------------------------------
def analytic(env):
    out = {"continuous": {"competitive_half_spread": env.competitive_spread(),
                          "monopoly_half_spread": env.monopoly_spread(),
                          "monopoly_profit_per_firm": env.monopoly_profit_per_firm()},
           "ticks": {}}
    for tick, label in zip(TICKS, TICK_LABELS):
        grid = env.spread_grid(tick)
        P, _, _, _, span = env.kernel_tables(grid)
        ne = pure_nash(P)
        bounds = {}
        for kind in ["cce", "ce"]:
            for lab, mx in [("min", False), ("max", True)]:
                b = extreme_equilibrium(P, kind, 0.0, mx, scale=span)
                bs = best_spread_distribution(b.distribution, grid)
                bounds[f"{kind}_{lab}"] = {"gain": float(env.gain(b.profits).mean()),
                                           "avg_best_spread": float(bs @ grid)}
        out["ticks"][label] = {
            "tick": tick, "m": int(grid.size), "reward_span": span,
            "grid_nash": [{"spreads": [float(grid[a]), float(grid[b])],
                           "gain": float(env.gain(P[a, b]).mean())} for a, b in ne],
            **bounds,
        }
    return out


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def batch(env, algo, tick, T, n, seed, beta=None):
    m = env.spread_grid(tick).size
    c = CODES[algo]
    p = default_params(c, T, m)
    if beta is not None:
        p[1] = beta
    t0 = time.time()
    r = run_batch(env, [[c, c]] * n, [[p, p]] * n, T, T // 10, seed=seed, n_blocks=50,
                  tick=tick)
    print(f"  tick {tick:<7} {algo:<12} T={T:>11,}  {time.time() - t0:7.1f}s  "
          f"gain {r.gain_window.mean():.3f}  ext {r.ext_window.mean():.4f}", flush=True)
    return {f: getattr(r, f) for f in FIELDS} | {"T": np.array(T)}


def simulate(env, sessions, seed):
    data = {}
    specs = []
    for i, tick in enumerate(TICKS):
        m = env.spread_grid(tick).size
        for j, algo in enumerate(ALGORITHMS):
            s = seed + 100 * i + j
            if algo == "Q-learning":
                beta, T = ql_schedule(m)
                specs.append(("main", algo, tick, T, sessions, s, beta))
                specs.append(("ql_fixed_beta", algo, tick, T_QL_FIXED, sessions, s, None))
            else:
                specs.append(("main", algo, tick, T_NOREGRET, sessions, s, None))
    # Horizon robustness for the no-regret learners at the finest tick.
    for j, algo in enumerate(ALGORITHMS[1:], start=1):
        n = sessions if algo != "Swap-regret" else max(16, sessions // 3)
        specs.append(("long_horizon", algo, TICKS[-1], T_LONG, n, seed + 1000 + j, None))
    for spec, algo, tick, T, n, s, beta in specs:
        out = batch(env, algo, tick, T, n, s, beta)
        if spec != "ql_fixed_beta":
            out |= regret_bound_check(env, out, tick)
        for f, v in out.items():
            data[f"{spec}|{algo}|{tick}|{f}"] = v
    np.savez_compressed(NPZ, **data)
    return data


def cells(data):
    """{(spec, algo, tick): {field: array}}."""
    out = {}
    for key, v in data.items():
        spec, algo, tick, f = key.split("|")
        out.setdefault((spec, algo, float(tick)), {})[f] = v
    return out


def session_metrics(env, d, tick):
    grid = env.spread_grid(tick)
    bs = np.array([best_spread_distribution(j, grid) for j in d["joint_window"]])  # (n, m)
    vol = env.volume(grid)
    adverse = env.informed_prob * np.maximum(env.info_value - grid, 0.0)
    best = bs @ grid
    volume = bs @ vol
    k = np.arange(1, grid.size + 1)
    odd = d["freq_window"][:, :, k % 2 == 1].sum(axis=-1).mean(axis=1)
    return {"gain": d["gain_window"].mean(axis=1), "best_spread": best,
            "best_spread_ticks": best / tick, "volume": volume,
            "effective_spread": (bs @ (vol * grid)) / volume,
            "informed_profit": bs @ adverse, "odd_share": odd,
            "ext": d["ext_window"].mean(axis=1), "swap": d["swap_window"].mean(axis=1),
            "ext_full": d["ext_full"].mean(axis=1), "swap_full": d["swap_full"].mean(axis=1),
            "best_dist": bs}


def regret_bound_check(env, d, tick):
    """The window's empirical joint distribution is an eps-CCE (eps-CE) with
    eps = the window's external (swap) regrets; its joint profit cannot exceed
    the corresponding LP maximum. Returns, per session, the implied maximum
    gain and whether the session violates it."""
    grid = env.spread_grid(tick)
    P, _, _, _, span = env.kernel_tables(grid)
    out = {}
    for kind, eps_all in [("cce", d["ext_window"]), ("ce", d["swap_window"])]:
        bound, viol = [], []
        for J, eps in zip(d["joint_window"], eps_all):
            b = extreme_equilibrium(P, kind, eps + 1e-9, True, scale=span)
            bound.append(float(env.gain(b.profits).mean()))
            viol.append(float((J[..., None] * P).sum()) > b.joint_profit + 1e-7)
        out[f"bound_{kind}"] = np.array(bound)
        out[f"violation_{kind}"] = np.array(viol)
    return out


def mean_se(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(x.size))}


def summarize(env, data, bench):
    C = cells(data)
    out = {}
    for (spec, algo, tick), d in sorted(C.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        sm = session_metrics(env, d, tick)
        row = {k: mean_se(v) for k, v in sm.items() if k != "best_dist"}
        row["T"] = int(d["T"])
        row["sessions"] = int(d["gain_window"].shape[0])
        if algo == "Q-learning":
            conv = d["conv_time"]
            both = (conv >= 0).all(axis=1)
            row["share_converged"] = float(both.mean())
            row["median_convergence_period"] = (float(np.median(conv[both].max(axis=1)))
                                               if both.any() else None)
        if "bound_cce" in d:
            row["regret_bound_violations"] = {k: int(d[f"violation_{k}"].sum())
                                              for k in ("cce", "ce")}
            row["regret_implied_max_gain"] = {k: mean_se(d[f"bound_{k}"])
                                              for k in ("cce", "ce")}
        out.setdefault(spec, {}).setdefault(TICK_LABELS[TICKS.index(tick)], {})[algo] = row
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
MARKERS = ["o", "s", "D", "^"]


def plot_main(env, data, bench, path):
    C = cells(data)
    x = np.arange(len(TICKS))
    fig, (ax1, ax2) = new_figure(1, 2, figsize=(12.5, 5.4))

    ne_lo = [min(e["gain"] for e in bench["ticks"][t]["grid_nash"]) for t in TICK_LABELS]
    ne_hi = [max(e["gain"] for e in bench["ticks"][t]["grid_nash"]) for t in TICK_LABELS]
    cce_hi = [bench["ticks"][t]["cce_max"]["gain"] for t in TICK_LABELS]
    ce_hi = [bench["ticks"][t]["ce_max"]["gain"] for t in TICK_LABELS]
    ax1.fill_between(x, ne_lo, ne_hi, color=GRIDLINE, lw=0, zorder=0)
    ax1.plot(x, ce_hi, color=REFERENCE, lw=1.2, zorder=1)
    ax1.plot(x, cce_hi, color=REFERENCE, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax1.annotate("max over all CCEs\n(no external regret)", (x[-1], cce_hi[-1]),
                 xytext=(6, 0), textcoords="offset points", fontsize=8.5, color=TEXT_2,
                 va="center")
    ax1.annotate("max over all CEs\n(no swap regret)", (x[-1], ce_hi[-1]), xytext=(6, 4),
                 textcoords="offset points", fontsize=8.5, color=TEXT_2, va="center")
    ax1.annotate("grid Nash\nequilibria", (x[1], (ne_lo[1] + ne_hi[1]) / 2), xytext=(0, 0),
                 textcoords="offset points", fontsize=8.5, color=TEXT_2, ha="center",
                 va="center")

    for k, algo in enumerate(ALGORITHMS):
        sm = [session_metrics(env, C[("main", algo, t)], t) for t in TICKS]
        g = np.array([s["gain"].mean() for s in sm])
        se = np.array([s["gain"].std(ddof=1) / np.sqrt(s["gain"].size) for s in sm])
        ax1.errorbar(x, g, yerr=1.96 * se, color=SERIES[k], lw=2, marker=MARKERS[k],
                     markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=0,
                     label=algo, zorder=3)
        b = np.array([s["best_spread"].mean() for s in sm])
        ax2.plot(x, b, color=SERIES[k], lw=2, marker=MARKERS[k], markersize=7,
                 markeredgecolor=SURFACE, markeredgewidth=1.5, label=algo, zorder=3)

    ax1.set_xticks(x, TICK_LABELS)
    ax1.set_xlim(-0.2, len(TICKS) - 0.2)
    ax1.set_ylim(0, 1.0)
    ax1.set_xlabel("Tick size  (finer →)")
    ax1.set_ylabel("Profit gain Δ  (0 = competitive, 1 = monopoly)")
    ax1.set_title("A. Dealer profit gain vs. tick size", loc="left", fontsize=11,
                  fontweight="bold")
    ax1.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT)
    style_axes(ax1, grid_y=True)

    s0 = bench["continuous"]["competitive_half_spread"]
    sM = bench["continuous"]["monopoly_half_spread"]
    for y, lab in [(s0, f"competitive  {s0:.2f}"), (sM, f"monopoly  {sM:.2f}")]:
        ax2.axhline(y, color=REFERENCE, lw=1, ls=(0, (4, 3)), zorder=1)
        ax2.annotate(lab, (x[-1] + 0.15, y), xytext=(0, 4), textcoords="offset points",
                     fontsize=8.5, color=TEXT_2, ha="right", va="bottom")
    ne_s = [[e["spreads"][0] for e in bench["ticks"][t]["grid_nash"]] for t in TICK_LABELS]
    ax2.fill_between(x, [min(v) for v in ne_s], [max(v) for v in ne_s], color=GRIDLINE, lw=0,
                     zorder=0)
    ax2.set_xticks(x, TICK_LABELS)
    ax2.set_xlim(-0.2, len(TICKS) - 0.2 + 0.15)
    ax2.set_ylim(0, 2.2)
    ax2.set_xlabel("Tick size  (finer →)")
    ax2.set_ylabel("Average best quoted half-spread")
    ax2.set_title("B. Best quote vs. tick size", loc="left", fontsize=11, fontweight="bold")
    style_axes(ax2, grid_y=True)

    caption(fig, "Self-play, 100 sessions per cell, final 10% of each run. Shaded: range of "
                 "grid Nash equilibria. Q-learning exploration scaled to the grid size; "
                 "no-regret learners T = 2M. Bars: 95% CI.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def plot_spreads(env, data, bench, path):
    C = cells(data)
    tick = TICKS[-1]
    grid = env.spread_grid(tick)
    fig, axes = new_figure(len(ALGORITHMS), 1, figsize=(10, 7.5), sharex=True)
    s0 = bench["continuous"]["competitive_half_spread"]
    ne = [e["spreads"][0] for e in bench["ticks"][TICK_LABELS[-1]]["grid_nash"]]
    for k, (ax, algo) in enumerate(zip(axes, ALGORITHMS)):
        sm = session_metrics(env, C[("main", algo, tick)], tick)
        dist = sm["best_dist"].mean(axis=0)
        ax.bar(grid, dist, width=tick * 0.8, color=SERIES[k], lw=0, zorder=2)
        for v in ne:
            ax.axvline(v, color=TEXT_2, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.axvline(s0, color=REFERENCE, lw=1, zorder=1)
        ax.text(0.99, 0.85, f"{algo}   mean {sm['best_spread'].mean():.2f},  "
                f"Δ = {sm['gain'].mean():.2f}", transform=ax.transAxes, ha="right",
                fontsize=9.5, color=TEXT)
        ax.set_ylabel("Share", fontsize=9)
        style_axes(ax, grid_y=True)
    axes[-1].set_xlabel("Best quoted half-spread (tick = 1/16)")
    axes[0].set_title("Distribution of the best quote, final 10% of play, finest tick",
                      loc="left", fontsize=11, fontweight="bold")
    caption(fig, f"Average over 100 self-play sessions per algorithm. Solid gray line: "
                 f"competitive half-spread ({s0:.2f}); dotted: grid Nash equilibrium spreads "
                 f"({', '.join(f'{v:.4g}' for v in ne)}).")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    env = MarketMaking()
    bench = analytic(env)
    print(json.dumps(bench, indent=1))
    if args.plot_only:
        with np.load(NPZ) as f:
            data = {k: f[k] for k in f.files}
    else:
        t0 = time.time()
        data = simulate(env, args.sessions, args.seed)
        print(f"Simulated in {time.time() - t0:.0f}s")
    summary = {"seed": args.seed, "environment": asdict(env),
               "benchmarks": bench, "results": summarize(env, data, bench)}
    SUMMARY.write_text(json.dumps(summary, indent=2))
    for spec, rows in summary["results"].items():
        print(f"\n== {spec} ==")
        for tick, algos in rows.items():
            for algo, r in algos.items():
                extra = (f" conv {r['share_converged']:.2f}" if "share_converged" in r else "")
                print(f"tick {tick:<5} {algo:<12} Δ {r['gain']['mean']:.3f}  best "
                      f"{r['best_spread']['mean']:.3f} ({r['best_spread_ticks']['mean']:.1f} "
                      f"ticks)  ext {r['ext']['mean']:.4f} swap {r['swap']['mean']:.4f}  odd "
                      f"{r['odd_share']['mean']:.2f}{extra}")
    plot_main(env, data, bench, ROOT / "figures" / "phase5_market_making.png")
    plot_spreads(env, data, bench, ROOT / "figures" / "phase5_spreads.png")


if __name__ == "__main__":
    main()
