"""Two market makers competing on quoted spreads (Phase 5).

Each period both dealers quote a half-spread ``s_i`` on a tick grid and one
liquidity taker arrives. The best (lowest) quote ``s_b = min(s_0, s_1)`` gets
the order; ties are split at random.

* With probability ``informed_prob`` the taker is informed: she knows the asset
  value will move by ``info_value`` (sign irrelevant, the dealer is always on
  the wrong side) and trades only if ``info_value > s_b``. The dealer who fills
  the order loses ``info_value - s_b``.
* Otherwise the taker is uninformed and trades with probability
  ``exp(-s_b / kappa)`` (elastic liquidity demand). The dealer earns ``s_b``.

This is a Glosten-Milgrom style adverse-selection market with elastic noise
trading. Expected profit of a dealer who wins the order at half-spread s is

    f(s) = (1 - pi) s exp(-s / kappa) - pi max(info_value - s, 0).

Benchmarks (on the continuum of spreads):

* competitive spread ``s_0``: the zero-profit root of f; Bertrand undercutting
  drives continuous-spread competition there, and both dealers earn 0.
* monopoly spread ``s_M``: the maximizer of f (here ``kappa`` when
  ``kappa > info_value``); two colluding dealers split f(s_M).

The profit gain is Delta = pi_i / (f(s_M) / 2), i.e. 0 at the competitive
benchmark and 1 under full collusion, matching the Bertrand normalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar

# Outcome indices in the outcome tables.
INFORMED_0, INFORMED_1, UNINFORMED_0, UNINFORMED_1, NO_TRADE = range(5)


@dataclass(frozen=True)
class MarketMaking:
    informed_prob: float = 0.3
    info_value: float = 1.0
    kappa: float = 2.0
    s_max: float = 2.5

    # ---- grids and stage-game tables ------------------------------------
    def spread_grid(self, tick: float) -> np.ndarray:
        """Half-spreads tick, 2 tick, ..., up to ``s_max``."""
        k = int(np.floor(self.s_max / tick + 1e-9))
        return tick * np.arange(1, k + 1)

    def single_profit(self, s):
        """Expected profit of the dealer who wins the order at half-spread ``s``."""
        s = np.asarray(s, dtype=float)
        pi = self.informed_prob
        return ((1 - pi) * s * np.exp(-s / self.kappa)
                - pi * np.maximum(self.info_value - s, 0.0))

    def volume(self, s):
        """Expected number of uninformed trades per period at best half-spread ``s``."""
        return (1 - self.informed_prob) * np.exp(-np.asarray(s, float) / self.kappa)

    def outcome_tables(self, grid: np.ndarray):
        """Realized profits ``outcomes[o, a0, a1] -> (2,)`` and outcome
        probabilities ``probs[a0, a1, o]`` for the five outcomes."""
        m = grid.size
        s0, s1 = np.meshgrid(grid, grid, indexing="ij")
        sb = np.minimum(s0, s1)
        w0 = np.where(s0 < s1, 1.0, np.where(s0 == s1, 0.5, 0.0))
        w1 = 1.0 - w0
        p_inf = self.informed_prob * (self.info_value > sb)
        p_unf = (1 - self.informed_prob) * np.exp(-sb / self.kappa)

        outcomes = np.zeros((5, m, m, 2))
        outcomes[INFORMED_0, :, :, 0] = sb - self.info_value
        outcomes[INFORMED_1, :, :, 1] = sb - self.info_value
        outcomes[UNINFORMED_0, :, :, 0] = sb
        outcomes[UNINFORMED_1, :, :, 1] = sb
        probs = np.stack([p_inf * w0, p_inf * w1, p_unf * w0, p_unf * w1,
                          1.0 - p_inf - p_unf], axis=-1)
        return outcomes, probs

    def expected_profits(self, grid: np.ndarray) -> np.ndarray:
        """Expected profit table of shape (m, m, 2)."""
        outcomes, probs = self.outcome_tables(grid)
        return np.einsum("oabk,abo->abk", outcomes, probs)

    def kernel_tables(self, grid: np.ndarray):
        """Inputs for :func:`src.agents.match.play`: expected profits, outcome
        tables, outcome CDF, and the reward scaling (lo, span) that maps every
        *realized* profit into [0, 1]."""
        outcomes, probs = self.outcome_tables(grid)
        profits = np.einsum("oabk,abo->abk", outcomes, probs)
        cdf = np.cumsum(probs, axis=-1)
        cdf[..., -1] = 1.0
        lo = min(0.0, float(outcomes.min()))
        span = float(outcomes.max()) - lo
        return profits, outcomes, cdf, lo, span

    # ---- benchmarks -----------------------------------------------------
    def competitive_spread(self) -> float:
        """Zero-profit half-spread (lowest root of f)."""
        hi = min(self.info_value, self.s_max)
        return float(brentq(lambda s: float(self.single_profit(s)), 1e-9, hi))

    def monopoly_spread(self) -> float:
        res = minimize_scalar(lambda s: -float(self.single_profit(s)),
                              bounds=(1e-9, self.s_max), method="bounded",
                              options={"xatol": 1e-10})
        return float(res.x)

    def monopoly_profit_per_firm(self) -> float:
        return float(self.single_profit(self.monopoly_spread())) / 2

    def gain(self, profit):
        """Profit gain relative to (0 = competitive, f(s_M)/2 = collusive)."""
        return np.asarray(profit, float) / self.monopoly_profit_per_firm()


def best_spread_distribution(joint: np.ndarray, grid: np.ndarray):
    """Distribution of the best quote implied by a joint action distribution
    ``joint[a0, a1]`` (returns probabilities over ``grid``)."""
    m = grid.size
    idx = np.minimum.outer(np.arange(m), np.arange(m))
    return np.bincount(idx.ravel(), weights=joint.ravel(), minlength=m)
