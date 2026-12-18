"""Algorithm tournament: every learning algorithm plays every other.

The result is a symmetric meta-game whose "strategies" are algorithms and whose
payoffs are the profit gains each algorithm earns against each opponent. Its
Nash equilibria answer the question a firm actually faces: which algorithm
should it deploy, given what its rival might deploy?
"""

from __future__ import annotations

from dataclasses import dataclass, field

import nashpy
import numpy as np

from src.agents import exp3, ftpl, hedge, swap_regret
from src.agents.match import (
    EXP3, FTPL, HEDGE, NAMES, QLEARNING, STATIC, SWAP, deterministic_tables, play_many,
)
from src.env.bertrand import LogitBertrand, continuous_benchmarks
from src.env.market_making import MarketMaking
from src.metrics import profit_gain
from src.simulate import BASELINE

CODES = {name: code for code, name in NAMES.items()}


def default_params(code: int, T: int, m: int, eta_mult: float = 1.0) -> np.ndarray:
    """Theory-tuned learning rates for horizon T (scaled by ``eta_mult``);
    Calvano baseline parameters for Q-learning."""
    p = np.zeros(4)
    if code == QLEARNING:
        p[:4] = BASELINE["alpha"], BASELINE["beta"], BASELINE["delta"], BASELINE["conv_periods"]
    elif code == HEDGE:
        p[0] = eta_mult * hedge.default_eta(T, m)
    elif code == EXP3:
        p[0] = eta_mult * exp3.default_eta(T, m)
    elif code == SWAP:
        p[0] = eta_mult * swap_regret.default_eta(T, m)
    elif code == FTPL:
        p[0] = ftpl.default_scale(T, m) / eta_mult   # smaller perturbation = more aggressive
    elif code != STATIC:
        raise ValueError(f"unknown algorithm code {code}")
    return p


@dataclass
class MatchResults:
    """Per-session outcomes of a batch of matches (arrays over sessions)."""

    types: np.ndarray           # (n, 2)
    params: np.ndarray          # (n, 2, 4)
    gain_full: np.ndarray       # (n, 2) profit gain over the whole horizon
    gain_window: np.ndarray     # (n, 2) profit gain over the final window
    price_window: np.ndarray    # (n, 2) average price over the final window
    freq_window: np.ndarray     # (n, 2, m)
    ext_full: np.ndarray        # (n, 2) average external regret (scaled units)
    swap_full: np.ndarray
    ext_window: np.ndarray
    swap_window: np.ndarray
    price_blocks: np.ndarray    # (n, n_blocks, 2) average price over time
    T: int
    window: int
    joint_window: np.ndarray | None = None   # (n, m, m) joint action frequencies
    conv_time: np.ndarray | None = None      # (n, 2) Q-learner convergence period, -1 if none
    extra: dict = field(default_factory=dict)


def stage_game(env, m: int = BASELINE["m"], xi: float = BASELINE["xi"],
               tick: float | None = None):
    """Action grid, kernel tables (profits, outcomes, cdf, lo, span) and a
    profit -> profit-gain map for either environment."""
    if isinstance(env, MarketMaking):
        if tick is None:
            raise ValueError("market making needs a tick size")
        grid = env.spread_grid(tick)
        return grid, env.kernel_tables(grid), env.gain
    grid = env.price_grid(m=m, xi=xi)
    profits = env.grid_profits(grid)
    cb = continuous_benchmarks(env)
    return (grid, (profits, *deterministic_tables(profits)),
            lambda pi: profit_gain(pi, cb.pi_nash, cb.pi_monopoly))


def run_batch(env: LogitBertrand | MarketMaking, types, params, T: int, window: int,
              seed: int = 0, static_dist=None, n_blocks: int = 100, m: int = BASELINE["m"],
              xi: float = BASELINE["xi"], tick: float | None = None) -> MatchResults:
    types = np.asarray(types, dtype=np.int64)
    params = np.asarray(params, dtype=float)
    n = types.shape[0]
    grid, (profits, outcomes, cdf, lo, span), gain = stage_game(env, m, xi, tick)
    m = grid.size
    if static_dist is None:
        static_dist = np.full((n, 2, m), 1.0 / m)
    seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=n)
    static_dist = np.asarray(static_dist, float)
    # Numba's prange hands each thread a contiguous chunk of sessions. Sessions
    # are grouped by algorithm and costs differ ~30x (swap-regret is slowest),
    # so shuffle for load balance. Each session keeps its own seed, so results
    # do not depend on the shuffle.
    perm = np.random.default_rng(12345).permutation(n)
    inv = np.argsort(perm)
    out = play_many(profits, outcomes, cdf, lo, span, types[perm], params[perm],
                    static_dist[perm], T, window, n_blocks, seeds[perm])
    pf, pw, idx_w, freq, ext, swp, ext_w, swp_w, blocks, joint, conv = (x[inv] for x in out)
    price_w = np.einsum("nkm,m->nk", freq, grid)
    # Block averages are in grid-index units; convert by linear interpolation.
    price_blocks = np.interp(blocks, np.arange(m), grid)
    return MatchResults(types=types, params=params,
                        gain_full=gain(pf), gain_window=gain(pw),
                        price_window=price_w, freq_window=freq, ext_full=ext, swap_full=swp,
                        ext_window=ext_w, swap_window=swp_w, price_blocks=price_blocks,
                        T=T, window=window, joint_window=joint, conv_time=conv,
                        extra={"profit_full": pf, "profit_window": pw})


@dataclass
class Tournament:
    algorithms: list[str]
    results: MatchResults
    pair: np.ndarray            # (n, 2) algorithm indices for each session
    n_sessions: int

    def _cells(self, values):
        """Mean of per-firm ``values`` (n, 2) for each ordered pair (row algo vs col algo)."""
        k = len(self.algorithms)
        total = np.zeros((k, k))
        count = np.zeros((k, k))
        for (i, j), v in zip(self.pair, values):
            total[i, j] += v[0]
            count[i, j] += 1
            total[j, i] += v[1]
            count[j, i] += 1
        with np.errstate(invalid="ignore"):
            return total / count   # NaN for pairings that were never played

    def gain_matrix(self, window: bool = True) -> np.ndarray:
        """G[i, j]: average profit gain of algorithm i when its rival runs algorithm j."""
        return self._cells(self.results.gain_window if window else self.results.gain_full)

    def joint_gain_matrix(self, window: bool = True) -> np.ndarray:
        """Average of both firms' profit gains in each pairing (symmetric)."""
        G = self.gain_matrix(window)
        return (G + G.T) / 2

    def regret_matrix(self, kind: str = "ext", window: bool = False) -> np.ndarray:
        r = getattr(self.results, f"{kind}_{'window' if window else 'full'}")
        return self._cells(r)

    def price_matrix(self) -> np.ndarray:
        return self._cells(self.results.price_window)

    def standard_errors(self, window: bool = True) -> np.ndarray:
        k = len(self.algorithms)
        vals = self.results.gain_window if window else self.results.gain_full
        groups = [[[] for _ in range(k)] for _ in range(k)]
        for (i, j), v in zip(self.pair, vals):
            groups[i][j].append(v[0])
            groups[j][i].append(v[1])
        return np.array([[np.std(g, ddof=1) / np.sqrt(len(g)) for g in row] for row in groups])


def run_tournament(env: LogitBertrand, algorithms: list[str], n_sessions: int, T: int,
                   window: int, seed: int = 0, eta_mult: float = 1.0,
                   n_blocks: int = 100) -> Tournament:
    """Play every unordered pair of algorithms (including self-play) ``n_sessions`` times."""
    m = BASELINE["m"]
    pairs = [(i, j) for i in range(len(algorithms)) for j in range(i, len(algorithms))]
    pair = np.repeat(np.array(pairs), n_sessions, axis=0)
    codes = np.array([CODES[a] for a in algorithms])
    types = codes[pair]
    params = np.array([[default_params(c, T, m, eta_mult) for c in row] for row in types])
    res = run_batch(env, types, params, T, window, seed=seed, n_blocks=n_blocks)
    return Tournament(algorithms=list(algorithms), results=res, pair=pair, n_sessions=n_sessions)


def meta_game_equilibria(G: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """All Nash equilibria of the symmetric meta-game with row payoffs G
    (column player's payoffs G.T), by support enumeration."""
    game = nashpy.Game(G, G.T)
    eqs = []
    for x, y in game.support_enumeration(tol=1e-12):
        x, y = np.clip(x, 0, None), np.clip(y, 0, None)
        eqs.append((x / x.sum(), y / y.sum()))
    return eqs


def best_responses(G: np.ndarray) -> np.ndarray:
    """Index of the best-responding algorithm (row) to each opponent algorithm (column)."""
    return np.argmax(G, axis=0)
