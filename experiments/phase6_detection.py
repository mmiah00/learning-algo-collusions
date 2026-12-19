"""Phase 6: can a regulator detect collusion from measured regret?

The regulator sees both firms' prices over a window and knows the demand model,
so it can compute each firm's external and swap regret (src/detection.py).
This script assembles every kind of session from Phases 2-5, computes the
regret statistics a regulator would see, labels each session's *outcome* as
collusive if its average profit gain exceeds what any correlated equilibrium
allows (plus a margin), and asks how well regret separates the two.

Data sources (all reproduce earlier phases exactly from their seeds):
    Phase 2   converged Q-learning strategies (limit cycles), plus a new delta sweep
    Phase 3   the algorithm tournament, re-run with seed 2022 to recover joint play
    Phase 4   commitment sessions, re-run with seed 2024
    Phase 5   market-making sessions (joint play saved)
    new       recorded sessions for the observation-window analysis

Writes results/phase6_detection.npz, results/phase6_detection_summary.json,
figures/phase6_regret_vs_gain.png and figures/phase6_roc.png.

    python experiments/phase6_detection.py [--plot-only]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from src.agents.match import STATIC, run_match  # noqa: E402
from src.commitment import stackelberg_commitment  # noqa: E402
from src.detection import (  # noqa: E402
    confusion, joint_from_actions, regret_batch, regret_frontier, roc_curve,
)
from src.equilibria import extreme_equilibrium  # noqa: E402
from src.env.bertrand import LogitBertrand, continuous_benchmarks  # noqa: E402
from src.env.market_making import MarketMaking  # noqa: E402
from src.metrics import limit_cycle, profit_gain  # noqa: E402
from src.plotting import (  # noqa: E402
    GRIDLINE, REFERENCE, SERIES, SURFACE, TEXT, TEXT_2, caption, new_figure, save, style_axes,
)
from src.simulate import QLearningRun, run_qlearning  # noqa: E402
from src.tournament import CODES, default_params, run_tournament  # noqa: E402

NPZ = ROOT / "results" / "phase6_detection.npz"
SUMMARY = ROOT / "results" / "phase6_detection_summary.json"
MARGIN = 0.05                       # label: average gain > max CE gain + MARGIN
THRESHOLDS = [0.005, 0.01, 0.02]    # regret thresholds, share of per-firm monopoly profit
HEADLINE = 0.01
DELTAS = [0.0, 0.25, 0.5, 0.75, 0.9]
WINDOWS = [100, 1_000, 10_000, 100_000]
WINDOW_PAIRS = [("Q-learning", "Q-learning"), ("Hedge", "Hedge"), ("Exp3", "Exp3"),
                ("Swap-regret", "Swap-regret"), ("FTPL", "FTPL"), ("Q-learning", "Hedge"),
                ("Hedge", "Commit"), ("Exp3", "Commit")]
TICKS = [0.5, 0.25, 0.125, 0.0625]
TICK_LABELS = {0.5: "1/2", 0.25: "1/4", 0.125: "1/8", 0.0625: "1/16"}


# ---------------------------------------------------------------------------
# Environments: payoff table, profit -> gain map, monopoly profit per firm
# ---------------------------------------------------------------------------
def bertrand(env=None):
    env = env or LogitBertrand.calvano_baseline()
    base = LogitBertrand.calvano_baseline()
    grid = base.price_grid()               # the grid the firms actually used
    cb = continuous_benchmarks(base)
    return {"P": env.grid_profits(grid), "pi_m": float(cb.pi_monopoly[0]),
            "gain": lambda pi: profit_gain(pi, cb.pi_nash, cb.pi_monopoly)}


def market(tick, env=None):
    env = env or MarketMaking()
    base = MarketMaking()
    return {"P": env.expected_profits(base.spread_grid(tick)),
            "pi_m": base.monopoly_profit_per_firm(), "gain": base.gain}


def env_spec(name):
    return bertrand() if name == "Bertrand" else market(float(name.split("|")[1]))


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
def cycle_joint(greedy, state, m):
    J = np.zeros((m, m))
    cyc = limit_cycle(greedy, state, m)
    for s in cyc:
        J[s // m, s % m] += 1.0 / len(cyc)
    return J


def from_qlearning_run(run, label):
    m = run.profits.shape[0]
    J = np.array([cycle_joint(run.greedy[i], run.final_state[i], m) for i in range(run.n)])
    pi = np.einsum("nab,abk->nk", J, run.profits)
    return {"J": J, "profit": pi, "algo0": ["Q-learning"] * run.n, "algo1": ["Q-learning"] * run.n,
            "group": [f"{label} (δ = {d:g})" for d in run.delta]}


def collect_bertrand(env):
    blocks = []
    # Phase 2 baseline (saved converged strategies) + a delta sweep.
    blocks.append(from_qlearning_run(QLearningRun.load(ROOT / "results" / "phase2_baseline.npz"),
                                     "Q-learning limit cycle"))
    t0 = time.time()
    run = run_qlearning(env, seed=2026, delta=np.repeat(DELTAS, 200))
    print(f"delta sweep: {run.n} sessions in {time.time() - t0:.0f}s", flush=True)
    blocks.append(from_qlearning_run(run, "Q-learning limit cycle"))

    # Phase 3 tournament, re-run with its seed.
    from phase3_tournament import ALGORITHMS, load_results
    t0 = time.time()
    t = run_tournament(env, ALGORITHMS, n_sessions=100, T=2_000_000, window=200_000, seed=2022)
    saved = load_results(ROOT / "results" / "phase3_tournament.npz")
    assert np.allclose(t.results.gain_window, saved.results.gain_window), "Phase 3 not reproduced"
    print(f"phase 3 re-run: {time.time() - t0:.0f}s (reproduces saved results)", flush=True)
    names = [[ALGORITHMS[i], ALGORITHMS[j]] for i, j in t.pair]
    P = env.grid_profits(env.price_grid())
    J = t.results.joint_window
    blocks.append({"J": J, "profit": np.einsum("nab,abk->nk", J, P),
                   "algo0": [a for a, _ in names], "algo1": [b for _, b in names],
                   "group": [f"{a} vs {b}" for a, b in names]})

    # Phase 4 commitment, re-run with its seed (firm 1 commits).
    import phase4_commitment as p4
    t0 = time.time()
    combos, keys, res = p4.simulate(env, 100, 2_000_000, 2024)
    with np.load(ROOT / "results" / "phase4_commitment.npz") as f:
        assert np.allclose(res.gain_window, f["gain_window"]), "Phase 4 not reproduced"
    print(f"phase 4 re-run: {time.time() - t0:.0f}s (reproduces saved results)", flush=True)
    J = res.joint_window
    blocks.append({"J": J, "profit": np.einsum("nab,abk->nk", J, P),
                   "algo0": [combos[k][1] for k in keys], "algo1": ["Commit"] * len(keys),
                   "group": [f"{combos[k][1]} vs Commit"
                             + (" (exact)" if MARGINS_EXACT(combos[k][0]) else "") for k in keys]})
    return blocks


def MARGINS_EXACT(margin_key):
    return margin_key.startswith("exact")


def collect_market():
    blocks = []
    with np.load(ROOT / "results" / "phase5_market_making.npz") as f:
        data = {k: f[k] for k in f.files}
    keys = sorted({tuple(k.split("|")[:3]) for k in data})
    for spec, algo, tick in keys:
        J = data[f"{spec}|{algo}|{tick}|joint_window"]
        P = market(float(tick))["P"]
        suffix = {"main": "", "long_horizon": ", T = 10M", "ql_fixed_beta": ", unscaled β"}[spec]
        blocks.append({"J": J, "profit": np.einsum("nab,abk->nk", J, P),
                       "algo0": [algo] * len(J), "algo1": [algo] * len(J),
                       "group": [f"{algo} vs {algo}{suffix}"] * len(J), "env": f"MM|{tick}"})
    return blocks


def collect_windows(env, sessions=20, T=2_000_000, seed=2027):
    """Record full action paths for a subset of Bertrand pairings and measure
    regret over the final W periods for several W."""
    P = env.grid_profits(env.price_grid())
    m = P.shape[0]
    D = stackelberg_commitment(P, 0, 5e-4).dist
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in WINDOW_PAIRS:
        t0 = time.time()
        types = np.array([CODES[a], STATIC if b == "Commit" else CODES[b]])
        params = np.stack([default_params(types[0], T, m),
                           np.zeros(4) if b == "Commit" else default_params(types[1], T, m)])
        sd = np.stack([np.full(m, 1 / m), D if b == "Commit" else np.full(m, 1 / m)])
        for s in rng.integers(0, 2**31 - 1, size=sessions):
            acts = run_match(P, types, params, sd, T, T // 10, 10, int(s), True)[9]
            Jlong = joint_from_actions(acts[-T // 10:], m)
            row = {"pair": f"{a} vs {b}", "J_long": Jlong,
                   "J_w": np.array([joint_from_actions(acts[-w:], m) for w in WINDOWS])}
            rows.append(row)
        print(f"  windows: {a} vs {b}: {time.time() - t0:.0f}s", flush=True)
    return rows


def simulate():
    env = LogitBertrand.calvano_baseline()
    out = {}
    blocks = [dict(b, env="Bertrand") for b in collect_bertrand(env)] + collect_market()
    for k in ["profit", "algo0", "algo1", "group", "env"]:
        out[k] = np.concatenate([np.asarray(b[k]) if k != "env" else
                                 np.repeat(b["env"], len(b["J"])) for b in blocks])
    # Joint distributions differ in size across environments; store per block.
    out["block_sizes"] = np.array([len(b["J"]) for b in blocks])
    for i, b in enumerate(blocks):
        out[f"J_{i}"] = b["J"]
    w = collect_windows(env)
    out["w_pair"] = np.array([r["pair"] for r in w])
    out["w_J_long"] = np.array([r["J_long"] for r in w])
    out["w_J"] = np.array([r["J_w"] for r in w])
    np.savez_compressed(NPZ, **out)
    return out


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def ce_max(spec):
    return regret_frontier(spec["P"], spec["gain"], [0.0], "ce", spec["pi_m"])[0]


def session_table(data, misspec=None):
    """Per-session gain, regrets (share of per-firm monopoly profit) and label.
    ``misspec`` maps an environment name to a payoff table the regulator
    (wrongly) uses to compute regret."""
    n = data["profit"].shape[0]
    ext = np.zeros((n, 2))
    swap = np.zeros((n, 2))
    gain = np.zeros(n)
    label = np.zeros(n, bool)
    start = 0
    bounds = {}
    for i, size in enumerate(data["block_sizes"]):
        sl = slice(start, start + size)
        name = str(data["env"][start])
        spec = env_spec(name)
        if name not in bounds:
            bounds[name] = ce_max(spec)
        P = spec["P"] if misspec is None else misspec.get(name, spec["P"])
        ext[sl], swap[sl] = regret_batch(data[f"J_{i}"], P, spec["pi_m"])
        gain[sl] = spec["gain"](data["profit"][sl]).mean(axis=1)
        label[sl] = gain[sl] > bounds[name] + MARGIN
        start += size
    rng = np.random.default_rng(0)
    pick = rng.integers(0, 2, size=n)
    return {"gain": gain, "label": label, "ext": ext, "swap": swap, "ce_max": bounds,
            "stats": {"pair max swap regret": swap.max(axis=1),
                      "pair max external regret": ext.max(axis=1),
                      "one firm's swap regret (random)": swap[np.arange(n), pick],
                      "lower of the two swap regrets": swap.min(axis=1)}}


def family(a0, a1):
    if "Commit" in (a0, a1):
        return "Commitment"
    if "Q-learning" in (a0, a1):
        return "Involves Q-learning"
    return "No-regret only"


def group_rows(data, tab):
    rows = {}
    for g in np.unique(data["group"]):
        for e in np.unique(data["env"][data["group"] == g]):
            s = (data["group"] == g) & (data["env"] == e)
            env_lab = "Bertrand" if e == "Bertrand" else f"MM tick {TICK_LABELS[float(e.split('|')[1])]}"
            rows[f"{env_lab} | {g}"] = {
                "n": int(s.sum()), "gain": float(tab["gain"][s].mean()),
                "share_labeled_collusive": float(tab["label"][s].mean()),
                "swap_regret_firm0": float(tab["swap"][s, 0].mean()),
                "swap_regret_firm1": float(tab["swap"][s, 1].mean()),
                "ext_regret_max": float(tab["ext"][s].max(axis=1).mean()),
                "flagged_pair_swap": float((tab["swap"][s].max(axis=1) > HEADLINE).mean()),
                "flagged_firm0_swap": float((tab["swap"][s, 0] > HEADLINE).mean()),
            }
    return rows


def roc_summary(tab, mask):
    out = {}
    for name, score in tab["stats"].items():
        fpr, tpr, thr, auc = roc_curve(score[mask], tab["label"][mask])
        out[name] = {"auc": auc, **{f"at_{t:g}": confusion(score[mask], tab["label"][mask], t)
                                    for t in THRESHOLDS}}
    return out


def misspecification(data):
    """Regulator computes regret with a wrong demand model."""
    cases = {
        "logit μ −20%": {"Bertrand": replace(LogitBertrand.calvano_baseline(), mu=0.2)},
        "logit μ +20%": {"Bertrand": replace(LogitBertrand.calvano_baseline(), mu=0.3)},
        "marginal cost −10%": {"Bertrand": replace(LogitBertrand.calvano_baseline(),
                                                   c=np.array([0.9, 0.9]))},
        "marginal cost +10%": {"Bertrand": replace(LogitBertrand.calvano_baseline(),
                                                   c=np.array([1.1, 1.1]))},
        "informed share 0.2": {"MM": MarketMaking(informed_prob=0.2)},
        "informed share 0.4": {"MM": MarketMaking(informed_prob=0.4)},
        "liquidity κ −20%": {"MM": MarketMaking(kappa=1.6)},
        "liquidity κ +20%": {"MM": MarketMaking(kappa=2.4)},
    }
    out = {}
    envs = np.unique(data["env"])
    for case, spec in cases.items():
        mis = {}
        for e in envs:
            e = str(e)
            if e == "Bertrand" and "Bertrand" in spec:
                mis[e] = bertrand(spec["Bertrand"])["P"]
            elif e.startswith("MM") and "MM" in spec:
                mis[e] = market(float(e.split("|")[1]), spec["MM"])["P"]
        tab = session_table(data, mis)
        mask = np.isin(data["env"], list(mis))
        score = tab["stats"]["pair max swap regret"][mask]
        lab = tab["label"][mask]
        out[case] = {"auc": roc_curve(score, lab)[3], **confusion(score, lab, HEADLINE)}
    return out


def window_analysis(data):
    spec = bertrand()
    P, pi_m, gain = spec["P"], spec["pi_m"], spec["gain"]
    bound = ce_max(spec)
    Jl = data["w_J_long"]
    label = gain(np.einsum("nab,abk->nk", Jl, P)).mean(axis=1) > bound + MARGIN
    out = {"windows": WINDOWS, "pairs": {}, "tpr": [], "fpr": [], "auc": []}
    for k, w in enumerate(WINDOWS):
        ext, swap = regret_batch(data["w_J"][:, k], P, pi_m)
        score = swap.max(axis=1)
        c = confusion(score, label, HEADLINE)
        out["tpr"].append(c["tpr"])
        out["fpr"].append(c["fpr"])
        out["auc"].append(roc_curve(score, label)[3])
        for p in np.unique(data["w_pair"]):
            s = data["w_pair"] == p
            out["pairs"].setdefault(str(p), {"labeled_collusive": float(label[s].mean()),
                                             "flag_rate": []})["flag_rate"].append(
                float((score[s] > HEADLINE).mean()))
    return out


def frontiers():
    eps = np.r_[0, np.geomspace(1e-4, 2.0, 30)]
    out = {}
    for name in ["Bertrand"] + [f"MM|{t}" for t in TICKS]:
        spec = env_spec(name)
        out[name] = {"eps": eps.tolist(),
                     "ce": regret_frontier(spec["P"], spec["gain"], eps, "ce", spec["pi_m"]).tolist(),
                     "cce": regret_frontier(spec["P"], spec["gain"], eps, "cce", spec["pi_m"]).tolist()}
    return out


def summarize(data):
    tab = session_table(data)
    bert = data["env"] == "Bertrand"
    fr = frontiers()
    # Every session's gain must lie below the exact eps-CE maximum at its own
    # measured swap regret (checked by LP on a random sample of sessions).
    rng = np.random.default_rng(1)
    sample = rng.choice(tab["gain"].size, size=600, replace=False)
    slack = []
    for i in sample:
        spec = env_spec(str(data["env"][i]))
        b = extreme_equilibrium(spec["P"], "ce", tab["swap"][i].max() + 1e-9, True,
                                scale=spec["pi_m"])
        slack.append(float(np.mean(spec["gain"](b.profits))) - tab["gain"][i])
    slack = np.array(slack)
    return tab, fr, {
        "label_rule": f"average profit gain > max over correlated equilibria + {MARGIN}",
        "regret_units": "per-period regret as a share of per-firm monopoly profit",
        "headline_threshold": HEADLINE,
        "ce_max_gain": tab["ce_max"],
        "sessions": {"total": int(tab["gain"].size), "bertrand": int(bert.sum()),
                     "market_making": int((~bert).sum()),
                     "labeled_collusive": int(tab["label"].sum())},
        "roc": {"Bertrand": roc_summary(tab, bert), "Market making": roc_summary(tab, ~bert),
                "Pooled": roc_summary(tab, np.ones_like(bert))},
        "groups": group_rows(data, tab),
        "misspecification": misspecification(data),
        "windows": window_analysis(data),
        "theory_check": {"sessions_checked": int(slack.size), "min_slack": float(slack.min()),
                         "violations": int((slack < -1e-6).sum())},
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
FAMILIES = ["Involves Q-learning", "No-regret only", "Commitment"]
MARKERS = {"Involves Q-learning": "o", "No-regret only": "s", "Commitment": "D"}
FLOOR = 1e-5


def plot_scatter(data, tab, fr, path):
    fig, axes = new_figure(1, 2, figsize=(12.5, 5.4), sharey=True)
    panels = [("Bertrand", "A. Logit Bertrand (Phases 2–4)", data["env"] == "Bertrand"),
              ("MM|0.0625", "B. Market making, tick 1/16 (Phase 5)", data["env"] == "MM|0.0625")]
    fam = np.array([family(a, b) for a, b in zip(data["algo0"], data["algo1"])])
    score = np.maximum(tab["stats"]["pair max swap regret"], FLOOR)
    for ax, (name, title, mask) in zip(axes, panels):
        f = fr[name]
        eps = np.maximum(np.array(f["eps"]), FLOOR)
        ax.plot(eps, f["cce"], color=REFERENCE, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.plot(eps, f["ce"], color=TEXT_2, lw=1.4, zorder=1)
        ax.axvline(HEADLINE, color=TEXT_2, lw=0.9, ls=(0, (1, 2)), zorder=1)
        ax.axhline(tab["ce_max"][name] + MARGIN, color=GRIDLINE, lw=1.2, zorder=0)
        for k, fname in enumerate(FAMILIES):
            s = mask & (fam == fname)
            if s.any():
                ax.scatter(score[s], tab["gain"][s], s=16, color=SERIES[k], alpha=0.55,
                           marker=MARKERS[fname], edgecolor="none", label=fname, zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(FLOOR * 0.7, 2.0)
        ax.set_ylim(-0.1, 1.0)
        ax.set_xlabel("Larger of the two firms' swap regret (share of monopoly profit, log)")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        style_axes(ax)
        ax.text(0.02, 0.44, "solid: largest Δ any pair can reach\nwith that swap regret (ε-CE)\n"
                "dashed: same for external regret (ε-CCE)", transform=ax.transAxes,
                fontsize=8, color=TEXT_2, va="top")
        ax.annotate(f"threshold {HEADLINE:g}", (HEADLINE, 0.97), xytext=(3, 0),
                    textcoords="offset points", fontsize=8, color=TEXT_2, va="top")
        ax.annotate("collusive outcome above", (FLOOR, tab["ce_max"][name] + MARGIN),
                    xytext=(2, 3), textcoords="offset points", fontsize=8, color=TEXT_2)
    axes[0].set_ylabel("Average profit gain Δ")
    axes[0].legend(loc="center left", bbox_to_anchor=(0, 0.62), frameon=False, fontsize=8.5,
                   labelcolor=TEXT, markerscale=1.5)
    caption(fig, f"Each point is one session (final window of play). Regret below {FLOOR:g} is "
                 f"drawn at {FLOOR:g}. Horizontal line: label threshold (max Δ over all CEs + "
                 f"{MARGIN}).")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path, ROOT)


def plot_roc(data, tab, summ, path):
    fig, axes = new_figure(1, 3, figsize=(15, 5.0), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    names = ["pair max swap regret", "pair max external regret",
             "one firm's swap regret (random)"]
    for ax, (title, mask) in zip(axes[:2], [("A. Bertrand", data["env"] == "Bertrand"),
                                             ("B. Market making", data["env"] != "Bertrand")]):
        ax.plot([0, 1], [0, 1], color=GRIDLINE, lw=1, zorder=0)
        for k, n in enumerate(names):
            fpr, tpr, _, auc = roc_curve(tab["stats"][n][mask], tab["label"][mask])
            ax.plot(fpr, tpr, color=SERIES[k], lw=2, label=f"{n}  (AUC {auc:.2f})",
                    drawstyle="steps-post")
        ax.set_xlim(-0.01, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=TEXT)
        style_axes(ax)
    ax = axes[2]
    mis = summ["misspecification"]
    short = lambda k: k.replace("marginal cost", "cost").replace("logit ", "")  # noqa: E731
    rows = [("correct model", summ["roc"]["Bertrand"]["pair max swap regret"]["at_0.01"])]
    rows += [(short(k), v) for k, v in mis.items() if "logit" in k or "cost" in k]
    rows += [("correct model", summ["roc"]["Market making"]["pair max swap regret"]["at_0.01"])]
    rows += [(short(k), v) for k, v in mis.items() if "informed" in k or "liquidity" in k]
    y = np.arange(len(rows))[::-1].astype(float)
    y[:5] += 0.6                                   # gap between the two environments
    h = 0.38
    ax.barh(y + h / 2, [r[1]["tpr"] for r in rows], height=h, color=SERIES[0],
            label="true positive rate")
    ax.barh(y - h / 2, [r[1]["fpr"] for r in rows], height=h, color=SERIES[1],
            label="false positive rate")
    for yy, (_, r) in zip(y, rows):
        ax.text(r["fpr"] + 0.02, yy - h / 2, f"{r['fpr']:.2f}", va="center", fontsize=7.5,
                color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    for yy, lab in [(y[0] + 0.75, "Bertrand"), (y[5] + 0.75, "Market making")]:
        ax.text(-0.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8.5, color=TEXT, fontweight="bold")
    ax.set_ylim(y.min() - 0.7, y.max() + 1.1)
    ax.set_xlim(0, 1.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Rate at threshold 0.01")
    ax.set_title("C. Wrong demand model", loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="center right", frameon=False, fontsize=8, labelcolor=TEXT)
    style_axes(ax)
    caption(fig, "Positive = average profit gain above every correlated equilibrium by 0.05. "
                 "Test statistic in C: larger of the two firms' swap regret, computed with the "
                 "regulator's (misspecified) payoffs.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, path, ROOT)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        with np.load(NPZ, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
    else:
        t0 = time.time()
        data = simulate()
        print(f"Collected in {time.time() - t0:.0f}s", flush=True)
    tab, fr, summ = summarize(data)
    SUMMARY.write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: summ[k] for k in ["sessions", "ce_max_gain", "theory_check",
                                           "misspecification"]}, indent=1))
    for env_name, r in summ["roc"].items():
        for stat, v in r.items():
            print(f"{env_name:<14} {stat:<34} AUC {v['auc']:.3f}  at 0.01: "
                  f"TPR {v['at_0.01']['tpr']:.2f} FPR {v['at_0.01']['fpr']:.2f}")
    print("windows", summ["windows"]["windows"], "TPR", np.round(summ["windows"]["tpr"], 2),
          "FPR", np.round(summ["windows"]["fpr"], 2))
    plot_scatter(data, tab, fr, ROOT / "figures" / "phase6_regret_vs_gain.png")
    plot_roc(data, tab, summ, ROOT / "figures" / "phase6_roc.png")


if __name__ == "__main__":
    main()
