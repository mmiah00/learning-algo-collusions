"""Logit-demand Bertrand oligopoly from Calvano et al. (AER, 2020).

Demand for firm i (Section II.A of the paper):

    q_i(p) = exp((a_i - p_i) / mu) / ( sum_j exp((a_j - p_j) / mu) + exp(a_0 / mu) )

where a_i is product quality, a_0 the outside good, and mu the degree of
horizontal differentiation (mu -> 0 means perfect substitutes). Per-period
profit is pi_i = (p_i - c_i) q_i.

This module provides:
  * ``LogitBertrand``: vectorized demand and profit for any number of firms.
  * Continuous benchmarks: one-shot Bertrand-Nash and joint-profit-maximizing
    (monopoly) prices.
  * The discrete price grid used by the learning agents, plus the pure-strategy
    Nash equilibria and joint-profit maximum *on that grid*, which can differ
    from the continuous benchmarks.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


@dataclass(frozen=True)
class LogitBertrand:
    """Stage game of the repeated pricing duopoly/oligopoly.

    Parameters
    ----------
    a : quality index for each firm, shape (n,)
    c : marginal cost for each firm, shape (n,)
    a0 : quality of the outside good (aggregate demand shifter)
    mu : horizontal differentiation
    """

    a: np.ndarray
    c: np.ndarray
    a0: float = 0.0
    mu: float = 0.25

    def __post_init__(self):
        a = np.atleast_1d(np.asarray(self.a, dtype=float))
        c = np.atleast_1d(np.asarray(self.c, dtype=float))
        if a.shape != c.shape or a.ndim != 1:
            raise ValueError("a and c must be 1-D arrays of equal length")
        if self.mu <= 0:
            raise ValueError("mu must be positive")
        # frozen dataclass: bypass __setattr__ to store the coerced arrays
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "c", c)

    @classmethod
    def calvano_baseline(cls, n: int = 2) -> "LogitBertrand":
        """Baseline parameters: c_i = 1, a_i - c_i = 1, a_0 = 0, mu = 1/4."""
        return cls(a=np.full(n, 2.0), c=np.full(n, 1.0), a0=0.0, mu=0.25)

    @property
    def n(self) -> int:
        return self.a.size

    # ------------------------------------------------------------------
    # Demand and profit (vectorized over leading axes)
    # ------------------------------------------------------------------
    def demand(self, p: np.ndarray) -> np.ndarray:
        """Market shares. ``p`` has shape (..., n); returns shape (..., n)."""
        p = np.asarray(p, dtype=float)
        u = (self.a - p) / self.mu
        outside = np.full(u.shape[:-1] + (1,), self.a0 / self.mu)
        log_denom = logsumexp(np.concatenate([u, outside], axis=-1), axis=-1, keepdims=True)
        return np.exp(u - log_denom)

    def profit(self, p: np.ndarray) -> np.ndarray:
        """Per-period profits. ``p`` has shape (..., n); returns shape (..., n)."""
        p = np.asarray(p, dtype=float)
        return (p - self.c) * self.demand(p)

    # ------------------------------------------------------------------
    # Continuous benchmarks
    # ------------------------------------------------------------------
    def best_response(self, p: np.ndarray, i: int) -> float:
        """Continuous best response of firm i to rivals' prices in ``p``.

        Firm i's first-order condition with logit demand is
            g(x) = x - c_i - mu / (1 - q_i(x, p_{-i})) = 0.
        g is strictly increasing (q_i falls as x rises), negative at x = c_i
        and positive for large x, so the root is unique and bracketed.
        """
        p = np.array(p, dtype=float)

        def g(x):
            p[i] = x
            return x - self.c[i] - self.mu / (1.0 - self.demand(p)[i])

        hi = self.c[i] + self.mu
        while g(hi) <= 0:
            hi = self.c[i] + 2 * (hi - self.c[i])
        return float(brentq(g, self.c[i], hi, xtol=1e-14, rtol=1e-14))

    def nash_prices(self, tol: float = 1e-13, max_iter: int = 100_000) -> np.ndarray:
        """One-shot Bertrand-Nash prices, by Gauss-Seidel best-response iteration.

        Logit best responses have slope below one, so the iteration is a
        contraction and converges to the unique equilibrium.
        """
        p = self.c + self.mu
        for _ in range(max_iter):
            p_old = p.copy()
            for i in range(self.n):
                p[i] = self.best_response(p, i)
            if np.max(np.abs(p - p_old)) < tol:
                return p
        raise RuntimeError("Nash best-response iteration did not converge")

    def monopoly_prices(self) -> np.ndarray:
        """Prices maximizing joint profit sum_i pi_i.

        The first-order conditions reduce to a common markup m for all firms:
            p_i - c_i = m,   where   m (1 - Q(m)) = mu,
        and Q(m) = sum_j q_j(c + m) is total inside-good demand. The left side
        is strictly increasing in m, so the root is unique and bracketed.
        """
        def h(m):
            return m * (1.0 - self.demand(self.c + m).sum()) - self.mu

        hi = 2 * self.mu
        while h(hi) <= 0:
            hi *= 2
        m = brentq(h, 0.0, hi, xtol=1e-14, rtol=1e-14)
        return self.c + m

    # ------------------------------------------------------------------
    # Discrete price grid
    # ------------------------------------------------------------------
    def price_grid(self, m: int = 15, xi: float = 0.1) -> np.ndarray:
        """Calvano et al.'s action set: m equally spaced prices on
        [p_N - xi (p_M - p_N), p_M + xi (p_M - p_N)].

        With asymmetric firms, we span from the lowest Nash price to the
        highest monopoly price so every firm's benchmarks lie inside the grid.
        """
        p_n = self.nash_prices().min()
        p_m = self.monopoly_prices().max()
        span = p_m - p_n
        return np.linspace(p_n - xi * span, p_m + xi * span, m)

    def grid_profits(self, grid: np.ndarray) -> np.ndarray:
        """Profit tensor over all pure action profiles on ``grid``.

        Returns an array of shape (m,) * n + (n,), where entry
        [k_1, ..., k_n, i] is firm i's profit when firm j plays grid[k_j].
        """
        grid = np.asarray(grid, dtype=float)
        mesh = np.stack(np.meshgrid(*([grid] * self.n), indexing="ij"), axis=-1)
        return self.profit(mesh)


# ----------------------------------------------------------------------
# Benchmarks on the discrete grid
# ----------------------------------------------------------------------
def grid_nash_equilibria(env: LogitBertrand, grid: np.ndarray, tol: float = 1e-12) -> list[tuple[int, ...]]:
    """All pure-strategy Nash equilibria of the stage game restricted to ``grid``.

    Returns a list of index tuples (k_1, ..., k_n). Discretization can create
    equilibria that do not exist in the continuous game, so this list may have
    more than one element.
    """
    pi = env.grid_profits(grid)
    is_eq = np.ones(pi.shape[:-1], dtype=bool)
    for i in range(env.n):
        best = pi[..., i].max(axis=i, keepdims=True)
        is_eq &= pi[..., i] >= best - tol
    return [tuple(int(k) for k in idx) for idx in np.argwhere(is_eq)]


def grid_monopoly(env: LogitBertrand, grid: np.ndarray, symmetric: bool = False) -> tuple[int, ...]:
    """Action profile on ``grid`` maximizing joint profit.

    If ``symmetric`` is True, restrict to profiles where all firms charge the
    same grid price.
    """
    pi = env.grid_profits(grid)
    total = pi.sum(axis=-1)
    if symmetric:
        diag = [total[(k,) * env.n] for k in range(len(grid))]
        k = int(np.argmax(diag))
        return (k,) * env.n
    return tuple(int(k) for k in np.unravel_index(np.argmax(total), total.shape))


@dataclass(frozen=True)
class Benchmarks:
    """Competitive and collusive reference points for the profit-gain metric."""

    p_nash: np.ndarray
    p_monopoly: np.ndarray
    pi_nash: np.ndarray
    pi_monopoly: np.ndarray
    q_nash: np.ndarray
    q_monopoly: np.ndarray


def continuous_benchmarks(env: LogitBertrand) -> Benchmarks:
    p_n, p_m = env.nash_prices(), env.monopoly_prices()
    return Benchmarks(
        p_nash=p_n,
        p_monopoly=p_m,
        pi_nash=env.profit(p_n),
        pi_monopoly=env.profit(p_m),
        q_nash=env.demand(p_n),
        q_monopoly=env.demand(p_m),
    )


def grid_benchmarks(env: LogitBertrand, grid: np.ndarray) -> Benchmarks:
    """Benchmarks restricted to ``grid``.

    If there are several grid equilibria, the one with the lowest joint profit
    is used as the competitive benchmark (the most conservative choice for
    measuring collusion). Use ``grid_nash_equilibria`` to inspect all of them.
    """
    grid = np.asarray(grid, dtype=float)
    eqs = grid_nash_equilibria(env, grid)
    if not eqs:
        raise RuntimeError("no pure-strategy Nash equilibrium on this grid")
    eq_prices = [grid[list(e)] for e in eqs]
    p_n = min(eq_prices, key=lambda p: env.profit(p).sum())
    p_m = grid[list(grid_monopoly(env, grid))]
    return Benchmarks(
        p_nash=p_n,
        p_monopoly=p_m,
        pi_nash=env.profit(p_n),
        pi_monopoly=env.profit(p_m),
        q_nash=env.demand(p_n),
        q_monopoly=env.demand(p_m),
    )
