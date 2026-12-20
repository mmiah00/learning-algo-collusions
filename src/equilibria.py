"""Coarse correlated and correlated equilibria of the discretized stage game.

If both firms have average external regret at most eps, the empirical
distribution of play is an eps-coarse correlated equilibrium (CCE); with swap
regret at most eps it is an eps-correlated equilibrium (CE). Solving linear
programs over these sets therefore bounds the profit gain that no-regret
learners can sustain on average, as a function of their measured regret.

Regret and eps are in the same scaled units used by the match kernel:
profits divided by ``scale`` (by default the largest profit on the grid; for
stochastic games, the span of realized profits used to scale rewards).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class EquilibriumBound:
    joint_profit: float          # sum of the two firms' expected profits
    profits: np.ndarray          # (2,) expected profits
    distribution: np.ndarray     # (m, m) joint distribution over price pairs


def pure_nash(profits, tol: float = 1e-12) -> list[tuple[int, int]]:
    """All pure Nash equilibria of a two-player stage game given as a payoff
    table of shape (m, m, 2)."""
    best0 = profits[:, :, 0].max(axis=0, keepdims=True)
    best1 = profits[:, :, 1].max(axis=1, keepdims=True)
    is_eq = (profits[:, :, 0] >= best0 - tol) & (profits[:, :, 1] >= best1 - tol)
    return [tuple(int(k) for k in idx) for idx in np.argwhere(is_eq)]


def _constraints(profits, kind, scale=None):
    """Rows of A in A x <= eps, with x the flattened joint distribution.

    Each row is a deviation incentive in *scaled* units; also returns, for
    each row, which firm it belongs to (so per-firm eps can be applied).
    """
    m = profits.shape[0]
    scale = profits.max() if scale is None else scale
    U0, U1 = profits[:, :, 0] / scale, profits[:, :, 1] / scale
    rows, owner = [], []
    if kind == "cce":
        for d in range(m):
            rows.append((U0[d, :][None, :] - U0).ravel())   # firm 0 always plays d instead
            owner.append(0)
            rows.append((U1[:, d][:, None] - U1).ravel())   # firm 1 always plays d instead
            owner.append(1)
    elif kind == "ce":
        for a in range(m):
            for d in range(m):
                if a == d:
                    continue
                r0 = np.zeros((m, m))
                r0[a, :] = U0[d, :] - U0[a, :]   # firm 0 plays d whenever told a
                rows.append(r0.ravel())
                owner.append(0)
                r1 = np.zeros((m, m))
                r1[:, a] = U1[:, d] - U1[:, a]
                rows.append(r1.ravel())
                owner.append(1)
    else:
        raise ValueError("kind must be 'cce' or 'ce'")
    return np.array(rows), np.array(owner)


def extreme_equilibrium(profits, kind="cce", eps=0.0, maximize=True,
                        scale=None, players=(0, 1), weights=(1.0, 1.0)) -> EquilibriumBound:
    """Joint-profit-maximizing (or minimizing) eps-CCE / eps-CE.

    ``eps`` may be a scalar or a pair (eps_0, eps_1). For a CE, eps bounds the
    total swap-regret gain summed over recommendations, matching the per-period
    swap regret reported by the match kernel.

    ``players`` lists the firms whose incentive constraints are imposed and
    ``weights`` the objective's weights on the two firms' profits. The default
    is the joint-profit extreme of the (two-sided) equilibrium set; see
    :func:`one_sided_bound` for the one-sided version.
    """
    m = profits.shape[0]
    eps = np.broadcast_to(np.asarray(eps, dtype=float), (2,))
    w0, w1 = weights
    objective = w0 * profits[:, :, 0] + w1 * profits[:, :, 1]
    if kind == "ce":
        # Swap regret sums the best deviation over recommendations a, so the
        # eps-CE constraint is: for every mapping phi, sum_a gain(a, phi(a)) <= eps.
        # Linearize with auxiliary variables g_{i,a} >= gain(a, d) for all d,
        # sum_a g_{i,a} <= eps_i.
        return _extreme_ce(profits, eps, maximize, scale, players, objective)
    A, owner = _constraints(profits, kind, scale)
    keep = np.isin(owner, players)
    A, owner = A[keep], owner[keep]
    c = -objective.ravel()
    if not maximize:
        c = -c
    res = linprog(c, A_ub=A, b_ub=eps[owner], A_eq=np.ones((1, m * m)), b_eq=[1.0],
                  bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return _bound(profits, res.x[: m * m])


def _extreme_ce(profits, eps, maximize, scale=None, players=(0, 1), objective=None):
    m = profits.shape[0]
    scale = profits.max() if scale is None else scale
    U = [profits[:, :, 0] / scale, profits[:, :, 1].T / scale]  # U[i][own, rival]
    n_x = m * m
    n_g = 2 * m
    rows, rhs = [], []
    for i in players:
        for a in range(m):
            for d in range(m):
                if a == d:
                    continue
                gain = np.zeros((m, m))  # indexed [own, rival] for firm i
                gain[a, :] = U[i][d, :] - U[i][a, :]
                gx = gain if i == 0 else gain.T  # back to [a0, a1] layout
                row = np.zeros(n_x + n_g)
                row[:n_x] = gx.ravel()
                row[n_x + i * m + a] = -1.0      # gain(a, d) <= g_{i,a}
                rows.append(row)
                rhs.append(0.0)
        row = np.zeros(n_x + n_g)
        row[n_x + i * m: n_x + (i + 1) * m] = 1.0  # sum_a g_{i,a} <= eps_i
        rows.append(row)
        rhs.append(eps[i])
    c = np.zeros(n_x + n_g)
    if objective is None:
        objective = profits[:, :, 0] + profits[:, :, 1]
    c[:n_x] = -objective.ravel()
    if not maximize:
        c[:n_x] *= -1
    A_eq = np.zeros((1, n_x + n_g))
    A_eq[0, :n_x] = 1.0
    bounds = [(0, None)] * n_x + [(0, None)] * n_g
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=A_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return _bound(profits, res.x[:n_x])


def _bound(profits, x):
    m = profits.shape[0]
    dist = np.clip(x, 0, None).reshape(m, m)
    dist /= dist.sum()
    pi = np.array([(dist * profits[:, :, 0]).sum(), (dist * profits[:, :, 1]).sum()])
    return EquilibriumBound(joint_profit=float(pi.sum()), profits=pi, distribution=dist)


def one_sided_bound(profits, learner, kind="ce", eps=0.0, scale=None) -> EquilibriumBound:
    """Most the *other* firm can earn against a learner whose own regret is at most eps.

    Only the learner's incentive constraints are imposed (its external regret
    for ``kind="cce"``, its swap regret for ``kind="ce"``); the rival may play
    anything, adaptively. With ``kind="ce"`` and eps = 0 this is the rival's
    Stackelberg commitment value (with ties broken in its favor), so against a
    no-swap-regret learner no strategy earns more than committing does (Deng,
    Schneider & Sivan, 2019). Against a no-external-regret learner the rival
    can sometimes earn more, which ``kind="cce"`` measures.
    """
    other = 1 - learner
    weights = tuple(1.0 if i == other else 0.0 for i in range(2))
    eps_pair = np.zeros(2)
    eps_pair[learner] = eps
    return extreme_equilibrium(profits, kind, eps_pair, True, scale, players=(learner,),
                               weights=weights)


def max_gain_frontier(profits, pi_nash, pi_monopoly, eps_values, kind="cce", scale=None):
    """Largest average profit gain attainable in any eps-CCE (or eps-CE), per eps."""
    from src.metrics import profit_gain

    out = []
    for e in eps_values:
        b = extreme_equilibrium(profits, kind=kind, eps=e, maximize=True, scale=scale)
        out.append(float(profit_gain(b.profits, pi_nash, pi_monopoly).mean()))
    return np.array(out)
