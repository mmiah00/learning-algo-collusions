"""Multi-session runners and per-session analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from src.agents.qlearning import run_sessions
from src.env.bertrand import LogitBertrand, continuous_benchmarks, grid_benchmarks
from src.metrics import (
    best_response_check,
    decode_state,
    discounted_sum,
    impulse_response,
    limit_cycle,
    profit_gain,
)

# Calvano et al. (2020) baseline hyperparameters.
BASELINE = dict(alpha=0.15, beta=4e-6, delta=0.95, m=15, xi=0.1,
                conv_periods=100_000, max_periods=1_000_000_000)


@dataclass
class QLearningRun:
    """Raw output of a batch of Q-learning sessions."""

    grid: np.ndarray          # (m,)
    profits: np.ndarray       # (m, m, 2)
    alpha: np.ndarray         # (n,)
    beta: np.ndarray          # (n,)
    delta: np.ndarray         # (n,)
    seeds: np.ndarray         # (n,)
    greedy: np.ndarray        # (n, 2, m^2) learned strategies at termination
    final_state: np.ndarray   # (n,)
    periods: np.ndarray       # (n,) periods until termination
    converged: np.ndarray     # (n,) bool
    conv_periods: int
    max_periods: int

    @property
    def n(self) -> int:
        return self.seeds.size

    @property
    def m(self) -> int:
        return self.grid.size

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **asdict(self))

    @classmethod
    def load(cls, path) -> "QLearningRun":
        with np.load(path) as f:
            kw = {fld.name: f[fld.name] for fld in fields(cls)}
        kw["conv_periods"] = int(kw["conv_periods"])
        kw["max_periods"] = int(kw["max_periods"])
        return cls(**kw)


def run_qlearning(env: LogitBertrand, n_sessions: int | None = None, seed: int = 0, *,
                  alpha=BASELINE["alpha"], beta=BASELINE["beta"], delta=BASELINE["delta"],
                  m: int = BASELINE["m"], xi: float = BASELINE["xi"],
                  conv_periods: int = BASELINE["conv_periods"],
                  max_periods: int = BASELINE["max_periods"]) -> QLearningRun:
    """Run independent Q-learning sessions on ``env``'s price grid.

    ``alpha``, ``beta`` and ``delta`` may be scalars or arrays (one value per
    session) so a parameter sweep runs as one parallel batch. If any is an
    array, ``n_sessions`` defaults to its length.
    """
    if env.n != 2:
        raise ValueError("the Q-learning kernel supports two firms")
    params = np.broadcast_arrays(np.atleast_1d(np.asarray(alpha, float)),
                                 np.atleast_1d(np.asarray(beta, float)),
                                 np.atleast_1d(np.asarray(delta, float)))
    n_param = params[0].size
    if n_sessions is None:
        n_sessions = n_param
    if n_param not in (1, n_sessions):
        raise ValueError("parameter arrays must have length n_sessions")
    alpha, beta, delta = (np.broadcast_to(p, (n_sessions,)).copy() for p in params)

    grid = env.price_grid(m=m, xi=xi)
    profits = env.grid_profits(grid)
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=n_sessions)
    greedy, state, periods, converged = run_sessions(
        profits, alpha, beta, delta, conv_periods, max_periods, seeds)
    return QLearningRun(grid=grid, profits=profits, alpha=alpha, beta=beta, delta=delta,
                        seeds=seeds, greedy=greedy, final_state=state, periods=periods,
                        converged=converged, conv_periods=conv_periods,
                        max_periods=max_periods)


def _horizon(delta: float, plot_horizon: int) -> int:
    """Periods needed so that truncating the discounted sum loses < 1e-10."""
    if delta <= 0:
        return plot_horizon
    return int(max(plot_horizon, min(10_000, np.ceil(np.log(1e-10) / np.log(delta)))))


def analyze_sessions(run: QLearningRun, env: LogitBertrand, detailed: bool = True,
                     plot_horizon: int = 30, deviator: int = 0) -> dict[str, np.ndarray]:
    """Per-session outcomes of the learned strategies.

    Always computed (arrays over sessions):
      cycle_len, avg_price (n, 2), avg_profit (n, 2),
      gain (profit gain vs continuous benchmarks, averaged over firms),
      gain_grid (vs the lowest-profit grid Nash equilibrium and grid monopoly).

    With ``detailed=True`` also:
      nash_on_path   both strategies are exact best responses on the limit cycle
      spe            both strategies are best responses in every state
      value_loss_path (n, 2) share of discounted profit an informed firm gains
                     by best-responding, averaged over limit-cycle states
      one_shot_path  both strategies pass Calvano et al.'s one-shot deviation
                     check on the limit cycle (their "Nash equilibrium" share)
      q_loss_path    (n, 2) Calvano et al.'s Q-loss on path
      q_loss_all     (n, 2) Calvano et al.'s Q-loss over all states
      ir_price       (n, plot_horizon + 1, 2) prices from one period before a
                     forced deviation by ``deviator`` (index 0) onward,
                     averaged over starting points on the limit cycle
      ir_base_price  (n, plot_horizon + 1, 2) same without the deviation
      dev_gain       discounted profit gain from deviating (negative means
                     the deviation is unprofitable), averaged over cycle states
      punished       rival's price in the period after the deviation is below
                     its no-deviation price (averaged over cycle states)
    """
    cb = continuous_benchmarks(env)
    gb = grid_benchmarks(env, run.grid)
    m, grid, profits = run.m, run.grid, run.profits

    out = {k: np.empty(run.n) for k in ("cycle_len", "gain", "gain_grid")}
    out["avg_price"] = np.empty((run.n, 2))
    out["avg_profit"] = np.empty((run.n, 2))
    if detailed:
        out.update(nash_on_path=np.empty(run.n, bool), spe=np.empty(run.n, bool),
                   value_loss_path=np.empty((run.n, 2)), one_shot_path=np.empty(run.n, bool),
                   q_loss_path=np.empty((run.n, 2)), q_loss_all=np.empty((run.n, 2)),
                   dev_gain=np.empty(run.n),
                   punished=np.empty(run.n),
                   ir_price=np.empty((run.n, plot_horizon + 1, 2)),
                   ir_base_price=np.empty((run.n, plot_horizon + 1, 2)))

    for k in range(run.n):
        g = run.greedy[k]
        cycle = limit_cycle(g, run.final_state[k], m)
        acts = np.array([decode_state(s, m) for s in cycle])          # (L, 2)
        pi = profits[acts[:, 0], acts[:, 1]]                          # (L, 2)
        out["cycle_len"][k] = len(cycle)
        out["avg_price"][k] = grid[acts].mean(axis=0)
        out["avg_profit"][k] = pi.mean(axis=0)
        out["gain"][k] = profit_gain(pi.mean(axis=0), cb.pi_nash, cb.pi_monopoly).mean()
        out["gain_grid"][k] = profit_gain(pi.mean(axis=0), gb.pi_nash, gb.pi_monopoly).mean()
        if not detailed:
            continue

        d = float(run.delta[k])
        on_path = best_response_check(g, profits, d, states=cycle)
        everywhere = best_response_check(g, profits, d)
        out["nash_on_path"][k] = on_path["is_br"].all()
        out["spe"][k] = everywhere["is_br"].all()
        out["value_loss_path"][k] = on_path["value_loss"]
        out["one_shot_path"][k] = on_path["one_shot_ok"].all()
        out["q_loss_path"][k] = on_path["one_shot_q_loss"]
        out["q_loss_all"][k] = everywhere["one_shot_q_loss"]

        H = _horizon(d, plot_horizon)
        ir, ir_base, gains, punished = [], [], [], []
        for s in cycle:
            dev, base = impulse_response(g, s, profits, deviator=deviator, horizon=H)
            pre = np.array(decode_state(s, m))[None, :]
            ir.append(grid[np.vstack([pre, dev[:plot_horizon]])])
            ir_base.append(grid[np.vstack([pre, base[:plot_horizon]])])
            pi_dev = profits[dev[:, 0], dev[:, 1], deviator]
            pi_base = profits[base[:, 0], base[:, 1], deviator]
            gains.append(discounted_sum(pi_dev - pi_base, d))
            rival = 1 - deviator
            punished.append(dev[1, rival] < base[1, rival])
        out["ir_price"][k] = np.mean(ir, axis=0)
        out["ir_base_price"][k] = np.mean(ir_base, axis=0)
        out["dev_gain"][k] = np.mean(gains)
        out["punished"][k] = np.mean(punished)
    return out
