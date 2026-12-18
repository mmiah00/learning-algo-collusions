"""Commitment without threats (Arunachaleswaran, Collina, Kannan, Roth & Ziani, 2025).

One firm (the "learner") deploys a learning algorithm. Its rival (the
"committer") plays a fixed mixed strategy D over grid prices: a strategy that
never reacts to anything, and so cannot encode threats. A learner with
vanishing regret facing a stationary rival ends up best-responding to D, so
the committer's long-run problem is a Stackelberg commitment problem:

    max_D  E_{a ~ D}[pi_C(b(D), a)]   where b(D) is the learner's best response to D.

We solve it exactly with one linear program per candidate learner price b
(Conitzer & Sandholm, 2006): maximize the committer's profit over D subject to
b being the learner's best response. ``margin`` requires b to beat every other
price by at least that much (in profit scaled by the grid maximum), so that a
learner strictly prefers it instead of being indifferent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Commitment:
    dist: np.ndarray           # (m,) committer's mixed strategy
    learner_action: int        # learner's best response to dist
    committer_profit: float
    learner_profit: float
    by_action: list            # per learner price b: (committer profit, dist) or None if infeasible


def _payoffs(profits, learner):
    """Return (L, C) with L[b, a] the learner's and C[b, a] the committer's profit
    when the learner charges b and the committer charges a."""
    if learner == 0:
        return profits[:, :, 0], profits[:, :, 1]
    return profits[:, :, 1].T, profits[:, :, 0].T


def stackelberg_commitment(profits, learner: int = 0, margin: float = 0.0) -> Commitment:
    """Committer's optimal mixed commitment against a best-responding learner."""
    L, C = _payoffs(profits, learner)
    m = L.shape[0]
    gap = margin * profits.max()
    by_action, best = [], None
    for b in range(m):
        # For every other price b2: sum_a D(a) (L[b2, a] - L[b, a]) <= -gap
        A = np.array([L[b2] - L[b] for b2 in range(m) if b2 != b])
        res = linprog(-C[b], A_ub=A, b_ub=np.full(m - 1, -gap), A_eq=np.ones((1, m)),
                      b_eq=[1.0], bounds=(0, None), method="highs")
        if res.status != 0:
            by_action.append(None)
            continue
        dist = np.clip(res.x, 0, None)
        dist /= dist.sum()
        value = float(dist @ C[b])
        by_action.append((value, dist))
        if best is None or value > best[0]:
            best = (value, b, dist)
    if best is None:
        raise RuntimeError("no feasible commitment at this margin")
    value, b, dist = best
    return Commitment(dist=dist, learner_action=b, committer_profit=value,
                      learner_profit=float(dist @ L[b]), by_action=by_action)


def learner_best_response(profits, dist, learner: int = 0) -> int:
    """Learner's best response to the committer's mixed strategy (pessimistic tie-break:
    among near-ties, the response worst for the committer)."""
    L, C = _payoffs(profits, learner)
    expected = L @ dist
    ties = np.where(expected >= expected.max() - 1e-12)[0]
    return int(ties[np.argmin(C[ties] @ dist)])


def pure_leadership(profits, learner: int = 0) -> Commitment:
    """Classic price leadership: the committer charges one price."""
    L, C = _payoffs(profits, learner)
    m = L.shape[0]
    best = None
    for a in range(m):
        d = np.zeros(m)
        d[a] = 1.0
        b = learner_best_response(profits, d, learner)
        if best is None or C[b, a] > best[0]:
            best = (C[b, a], b, d)
    value, b, d = best
    return Commitment(dist=d, learner_action=b, committer_profit=float(value),
                      learner_profit=float(L[b] @ d), by_action=[])


def best_two_point(profits, learner: int = 0, weights=None) -> Commitment:
    """Grid search over 'simple' commitments: mixtures of two prices.

    Uses the pessimistic tie-break, so the result is what a committer can
    guarantee without relying on the learner breaking ties in its favor.
    """
    L, C = _payoffs(profits, learner)
    m = L.shape[0]
    weights = np.linspace(0, 1, 101) if weights is None else np.asarray(weights)
    best = None
    for a1 in range(m):
        for a2 in range(a1, m):
            for w in weights:
                d = np.zeros(m)
                d[a1] += w
                d[a2] += 1 - w
                b = learner_best_response(profits, d, learner)
                v = C[b] @ d
                if best is None or v > best[0] + 1e-15:
                    best = (v, b, d)
    value, b, d = best
    return Commitment(dist=d, learner_action=b, committer_profit=float(value),
                      learner_profit=float(L[b] @ d), by_action=[])


def expected_profits(profits, dist0, dist1) -> np.ndarray:
    """Expected profits (2,) when firm 0 plays dist0 and firm 1 plays dist1 independently."""
    return np.array([dist0 @ profits[:, :, i] @ dist1 for i in range(2)])
