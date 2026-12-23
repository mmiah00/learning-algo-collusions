"""Phase 5 extension: Q-learning dealers against no-regret dealers.

Phase 5 ran each algorithm in self-play. Here one dealer runs Q-learning (with
the exploration rate scaled to the grid, as in Phase 5) and the other runs a
no-regret learner (Hedge, Exp3 or the swap-regret learner). The question is
whether a single no-regret dealer is enough to break Q-learning collusion.

Theory benchmark: against a learner with no swap regret, no strategy of the
rival, adaptive or not, earns more on average than the rival's Stackelberg
commitment value (Deng, Schneider & Sivan, 2019). Against a learner with no
external regret, the rival may earn up to the one-sided CCE bound. Both are LPs
(``src.equilibria.one_sided_bound``); every session is checked against the
bound implied by the learner's measured regret.

Every pairing runs for the Q-learner's convergence horizon (2M, 2M, 12M and 95M
periods from tick 1/2 to 1/16). The swap-regret learner is skipped at tick 1/16:
at 40 quotes and 95M periods it would take about 40 hours.

    results/phase5_crossplay.npz             per-session outcomes
    results/phase5_crossplay_summary.json    benchmarks and summary statistics
    figures/phase5_crossplay.png

    python experiments/phase5_crossplay.py [--sessions 100] [--plot-only]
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

from experiments.phase5_market_making import (  # noqa: E402
    FIELDS, TICK_LABELS, TICKS, mean_se, ql_schedule, session_metrics,
)
from src.commitment import stackelberg_commitment  # noqa: E402
from src.env.market_making import MarketMaking, best_spread_distribution  # noqa: E402
from src.equilibria import one_sided_bound, pure_nash  # noqa: E402
from src.plotting import (  # noqa: E402
    GRIDLINE, REFERENCE, SERIES, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes,
)
from src.tournament import CODES, default_params, run_batch  # noqa: E402

LEARNERS = ["Hedge", "Exp3", "Swap-regret"]
SKIP = {("Swap-regret", 0.0625)}
QL, LEARNER = 0, 1          # firm indices: firm 0 runs Q-learning
NPZ = ROOT / "results" / "phase5_crossplay.npz"
SUMMARY = ROOT / "results" / "phase5_crossplay_summary.json"
SELFPLAY = ROOT / "results" / "phase5_market_making_summary.json"


# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------
def theory(env):
    out = {}
    for tick, label in zip(TICKS, TICK_LABELS):
        grid = env.spread_grid(tick)
        P, _, _, _, span = env.kernel_tables(grid)
        ne = [env.gain(P[a, b]).mean() for a, b in pure_nash(P)]
        com = stackelberg_commitment(P, learner=LEARNER, margin=0.0)
        ce = one_sided_bound(P, LEARNER, "ce", 0.0, scale=span)
        cce = one_sided_bound(P, LEARNER, "cce", 0.0, scale=span)
        support = np.flatnonzero(com.dist > 1e-6)
        out[label] = {
            "best_grid_nash_gain": float(max(ne)),
            "stackelberg": {
                "committer_gain": float(env.gain(ce.profits[QL])),
                "learner_gain": float(env.gain(ce.profits[LEARNER])),
                "learner_quote": float(grid[com.learner_action]),
                "commitment_support": [float(grid[k]) for k in support],
                "commitment_weights": [float(com.dist[k]) for k in support],
            },
            "one_sided_cce": {"committer_gain": float(env.gain(cce.profits[QL])),
                              "learner_gain": float(env.gain(cce.profits[LEARNER]))},
        }
    return out


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def batch(env, algo, tick, n, seed):
    m = env.spread_grid(tick).size
    beta, T = ql_schedule(m)
    q = default_params(CODES["Q-learning"], T, m)
    q[1] = beta
    o = default_params(CODES[algo], T, m)
    t0 = time.time()
    r = run_batch(env, [[CODES["Q-learning"], CODES[algo]]] * n, [[q, o]] * n, T, T // 10,
                  seed=seed, n_blocks=50, tick=tick)
    print(f"  tick {tick:<7} Q-learning vs {algo:<12} T={T:>11,}  {time.time() - t0:7.1f}s  "
          f"QL Δ {r.gain_window[:, QL].mean():.3f}  learner Δ {r.gain_window[:, LEARNER].mean():.3f}",
          flush=True)
    return {f: getattr(r, f) for f in FIELDS} | {"T": np.array(T)}


def bound_check(env, d, tick):
    """The Q-learner's expected profit over the final window cannot exceed the
    one-sided bound at the learner's measured window regret (external regret ->
    CCE bound, swap regret -> CE bound)."""
    grid = env.spread_grid(tick)
    P, _, _, _, span = env.kernel_tables(grid)
    out = {}
    for kind, eps_all in [("cce", d["ext_window"][:, LEARNER]), ("ce", d["swap_window"][:, LEARNER])]:
        bound, viol = [], []
        for J, eps in zip(d["joint_window"], eps_all):
            b = one_sided_bound(P, LEARNER, kind, eps + 1e-9, scale=span)
            bound.append(float(env.gain(b.profits[QL])))
            viol.append(float((J * P[:, :, QL]).sum()) > b.profits[QL] + 1e-7)
        out[f"bound_{kind}"] = np.array(bound)
        out[f"violation_{kind}"] = np.array(viol)
    return out


def simulate(env, sessions, seed):
    """Run every cell, saving after each one. Cells already in a saved file with
    the same sessions and seed are reused, so an interrupted run resumes."""
    meta = {"meta|sessions": np.array(sessions), "meta|seed": np.array(seed)}
    data = dict(meta)
    if NPZ.exists():
        with np.load(NPZ) as f:
            old = {k: f[k] for k in f.files}
        if all(k in old and int(old[k]) == int(v) for k, v in meta.items()):
            data = old
            print(f"Resuming from {NPZ.name}")
    for i, tick in enumerate(TICKS):
        for j, algo in enumerate(LEARNERS):
            if (algo, tick) in SKIP or f"{algo}|{tick}|T" in data:
                continue
            out = batch(env, algo, tick, sessions, seed + 100 * i + j)
            out |= bound_check(env, out, tick)
            for f, v in out.items():
                data[f"{algo}|{tick}|{f}"] = v
            np.savez_compressed(NPZ, **data)
    return data


def cells(data):
    out = {}
    for key, v in data.items():
        if key.startswith("meta|"):
            continue
        algo, tick, f = key.split("|")
        out.setdefault((algo, float(tick)), {})[f] = v
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def quote_shares(env, d, tick):
    """Share of window periods in which each firm alone quotes the best (tighter) spread."""
    J = d["joint_window"]
    m = J.shape[1]
    a0, a1 = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    return (J * (a0 < a1)).sum(axis=(1, 2)), (J * (a1 < a0)).sum(axis=(1, 2))


def summarize(env, data):
    C = cells(data)
    out = {}
    for (algo, tick), d in sorted(C.items(), key=lambda kv: (kv[0][1], kv[0][0]), reverse=True):
        sm = session_metrics(env, d, tick)
        ql_tight, learner_tight = quote_shares(env, d, tick)
        conv = d["conv_time"][:, QL]
        row = {
            "sessions": int(d["gain_window"].shape[0]), "T": int(d["T"]),
            "joint_gain": mean_se(sm["gain"]),
            "ql_gain": mean_se(d["gain_window"][:, QL]),
            "learner_gain": mean_se(d["gain_window"][:, LEARNER]),
            "best_spread": mean_se(sm["best_spread"]),
            "best_spread_ticks": mean_se(sm["best_spread_ticks"]),
            "effective_spread": mean_se(sm["effective_spread"]),
            "volume": mean_se(sm["volume"]),
            "ql_quote": mean_se(d["freq_window"][:, QL] @ env.spread_grid(tick)),
            "learner_quote": mean_se(d["freq_window"][:, LEARNER] @ env.spread_grid(tick)),
            "share_ql_alone_tighter": mean_se(ql_tight),
            "share_learner_alone_tighter": mean_se(learner_tight),
            "ql_ext_regret": mean_se(d["ext_window"][:, QL]),
            "ql_swap_regret": mean_se(d["swap_window"][:, QL]),
            "learner_ext_regret": mean_se(d["ext_window"][:, LEARNER]),
            "learner_swap_regret": mean_se(d["swap_window"][:, LEARNER]),
            "ql_share_converged": float((conv >= 0).mean()),
            "ql_median_convergence_period": float(np.median(conv[conv >= 0])) if (conv >= 0).any() else None,
            "ql_gain_bound": {k: mean_se(d[f"bound_{k}"]) for k in ("cce", "ce")},
            "bound_violations": {k: int(d[f"violation_{k}"].sum()) for k in ("cce", "ce")},
        }
        out.setdefault(TICK_LABELS[TICKS.index(tick)], {})[algo] = row
    return out


def selfplay_reference():
    s = json.loads(SELFPLAY.read_text())["results"]["main"]
    return {t: {a: {"gain": r["gain"]["mean"], "best_spread": r["best_spread"]["mean"]}
                for a, r in s[t].items()} for t in TICK_LABELS}


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
MARKERS = ["s", "D", "^"]


def plot(summary, path):
    th, res, ref = summary["theory"], summary["results"], summary["selfplay"]
    x = np.arange(len(TICKS))
    fig, (ax1, ax2) = new_figure(1, 2, figsize=(12.5, 5.4))

    nash = [th[t]["best_grid_nash_gain"] for t in TICK_LABELS]
    stack_ql = [th[t]["stackelberg"]["committer_gain"] for t in TICK_LABELS]
    ax1.plot(x, nash, color=REFERENCE, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax1.annotate("best grid Nash\n(no-regret self-play)", (x[-1], nash[-1]), xytext=(6, 0),
                 textcoords="offset points", fontsize=8.5, color=TEXT_2, va="center")
    ax1.plot(x, stack_ql, color=REFERENCE, lw=1.2, zorder=1)
    ax1.annotate("Stackelberg value\n(cap vs. swap regret)", (x[-1], stack_ql[-1]), xytext=(6, 0),
                 textcoords="offset points", fontsize=8.5, color=TEXT_2, va="center")
    ql_self = [ref[t]["Q-learning"]["gain"] for t in TICK_LABELS]
    ax1.plot(x, ql_self, color=SERIES[0], lw=2, marker="o", markersize=7,
             markeredgecolor=SURFACE, markeredgewidth=1.5, label="Q-learning vs. Q-learning",
             zorder=3)

    for k, algo in enumerate(LEARNERS, start=1):
        xs = [i for i, t in enumerate(TICK_LABELS) if algo in res.get(t, {})]
        ql = [res[TICK_LABELS[i]][algo]["ql_gain"]["mean"] for i in xs]
        ln = [res[TICK_LABELS[i]][algo]["learner_gain"]["mean"] for i in xs]
        bs = [res[TICK_LABELS[i]][algo]["best_spread"]["mean"] for i in xs]
        ax1.plot(xs, ql, color=SERIES[k], lw=2, marker=MARKERS[k - 1], markersize=7,
                 markeredgecolor=SURFACE, markeredgewidth=1.5,
                 label=f"Q-learner vs. {algo}", zorder=3)
        ax1.plot(xs, ln, color=SERIES[k], lw=1.4, ls=(0, (2, 2)), marker=MARKERS[k - 1],
                 markersize=6, markerfacecolor=SURFACE, markeredgecolor=SERIES[k],
                 markeredgewidth=1.4, zorder=3)
        ax2.plot(xs, bs, color=SERIES[k], lw=2, marker=MARKERS[k - 1], markersize=7,
                 markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"Q-learning vs. {algo}",
                 zorder=3)

    ax2.plot(x, [ref[t]["Q-learning"]["best_spread"] for t in TICK_LABELS], color=SERIES[0],
             lw=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
             label="Q-learning vs. Q-learning", zorder=3)
    ax2.plot(x, [ref[t]["Hedge"]["best_spread"] for t in TICK_LABELS], color=REFERENCE, lw=1.2,
             ls=(0, (4, 3)), zorder=1)
    ax2.annotate("Hedge vs. Hedge", (x[-1], ref[TICK_LABELS[-1]]["Hedge"]["best_spread"]),
                 xytext=(6, 0), textcoords="offset points", fontsize=8.5, color=TEXT_2,
                 va="center")

    for ax in (ax1, ax2):
        ax.set_xticks(x, TICK_LABELS)
        ax.set_xlim(-0.2, len(TICKS) - 0.2 + 0.25)
        ax.set_xlabel("Tick size  (finer →)")
        style_axes(ax, grid_y=True)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Profit gain Δ  (0 = competitive, 1 = monopoly)")
    ax1.set_title("A. Each dealer's profit gain", loc="left", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT)
    ax1.text(0.99, 0.02, "solid: Q-learner    dashed, hollow: no-regret rival",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.5, color=TEXT_2)
    ax2.set_ylim(0, 2.2)
    ax2.set_ylabel("Average best quoted half-spread")
    ax2.set_title("B. Best quote (what takers pay)", loc="left", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT)
    caption(fig, "100 sessions per cell, final 10% of each run; each run lasts the Q-learner's "
                 "convergence horizon. Swap-regret is not run at tick 1/16 (about 40 h of compute).")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    env = MarketMaking()
    th = theory(env)
    print(json.dumps(th, indent=1))
    if args.plot_only:
        with np.load(NPZ) as f:
            data = {k: f[k] for k in f.files}
    else:
        t0 = time.time()
        data = simulate(env, args.sessions, args.seed)
        print(f"Simulated in {time.time() - t0:.0f}s")
    summary = {"seed": args.seed, "sessions": args.sessions, "theory": th,
               "results": summarize(env, data), "selfplay": selfplay_reference()}
    SUMMARY.write_text(json.dumps(summary, indent=2))
    for tick, rows in summary["results"].items():
        for algo, r in rows.items():
            print(f"tick {tick:<5} QL vs {algo:<12} QL Δ {r['ql_gain']['mean']:.3f}  learner Δ "
                  f"{r['learner_gain']['mean']:.3f}  best {r['best_spread']['mean']:.3f}  "
                  f"QL tighter {r['share_ql_alone_tighter']['mean']:.2f}  learner tighter "
                  f"{r['share_learner_alone_tighter']['mean']:.2f}  QL ext {r['ql_ext_regret']['mean']:.3f}  "
                  f"learner swap {r['learner_swap_regret']['mean']:.4f}  conv {r['ql_share_converged']:.2f}  "
                  f"viol {r['bound_violations']}")
    plot(summary, ROOT / "figures" / "phase5_crossplay.png")


if __name__ == "__main__":
    main()
