"""A regulator's collusion test based on measured regret (Phase 6).

The regulator observes the prices both firms charged over some window and
knows (or has estimated) the demand model, so it can compute what each firm
would have earned at every other price. From that it computes each firm's
per-period external regret (best fixed price in hindsight) and swap regret
(best price-by-price replacement), as proposed by Hartline, Long & Zhang
(2024). Both depend on play only through the window's *joint* distribution of
price pairs ``J[a0, a1]``:

    M_i[a, b] = sum_r J_i[a, r] u_i(b, r)        (J_i indexed [own, rival])
    external regret_i = max_b sum_a M_i[a, b] - sum_a M_i[a, a]
    swap regret_i     = sum_a max_b M_i[a, b] - sum_a M_i[a, a]

so the test can be recomputed under any (possibly misspecified) payoff table
without re-simulating. Regret is shift-invariant, so only the profit scale
matters; here it is expressed in units of ``scale`` (e.g. per-firm monopoly
profit).
"""

from __future__ import annotations

import numpy as np

from src.equilibria import extreme_equilibrium


def regret_from_joint(J: np.ndarray, profits: np.ndarray, scale: float = 1.0):
    """Per-period external and swap regret of both firms, each (2,), when the
    empirical joint distribution of play is ``J`` (m x m, sums to 1)."""
    U = [profits[:, :, 0] / scale, profits[:, :, 1].T / scale]   # U[i][own, rival]
    Js = [J, J.T]
    ext = np.empty(2)
    swap = np.empty(2)
    for i in range(2):
        M = Js[i] @ U[i].T            # M[a, b] = sum_r J_i[a, r] U_i[b, r]
        earned = np.trace(M)
        ext[i] = M.sum(axis=0).max() - earned
        swap[i] = M.max(axis=1).sum() - earned
    return ext, swap


def regret_batch(J: np.ndarray, profits: np.ndarray, scale: float = 1.0):
    """Vectorized :func:`regret_from_joint` for J of shape (n, m, m); returns
    external and swap regret arrays of shape (n, 2)."""
    U0 = profits[:, :, 0] / scale                 # [own a0, rival a1]
    U1 = profits[:, :, 1].T / scale               # [own a1, rival a0]
    M0 = np.einsum("nar,br->nab", J, U0)
    M1 = np.einsum("nra,br->nab", J, U1)
    ext = np.empty((J.shape[0], 2))
    swap = np.empty((J.shape[0], 2))
    for i, M in enumerate([M0, M1]):
        earned = np.einsum("naa->n", M)
        ext[:, i] = M.sum(axis=1).max(axis=1) - earned
        swap[:, i] = M.max(axis=2).sum(axis=1) - earned
    return ext, swap


def joint_from_actions(actions: np.ndarray, m: int) -> np.ndarray:
    """Empirical joint distribution of an (T, 2) array of grid indices."""
    J = np.zeros((m, m))
    np.add.at(J, (actions[:, 0], actions[:, 1]), 1.0)
    return J / len(actions)


def regret_frontier(profits, gain, eps_values, kind="ce", scale=1.0):
    """Largest average profit gain over all eps-CE (or eps-CCE) for each eps,
    with eps in units of ``scale`` and ``gain`` mapping a profit pair to gains.
    Any session whose two firms both have regret <= eps lies below it."""
    return np.array([float(np.mean(gain(extreme_equilibrium(
        profits, kind, e, True, scale=scale).profits))) for e in eps_values])


def min_regret_for_gain(frontier_eps, frontier_gain, target):
    """Smallest eps on a (monotone) frontier at which ``target`` gain becomes
    attainable: a session with average gain ``target`` must have at least one
    firm with regret >= this value. Linear interpolation; 0 below the
    frontier's start."""
    g = np.maximum.accumulate(np.asarray(frontier_gain, float))
    return np.interp(target, g, frontier_eps, left=0.0, right=np.inf)


def roc_curve(scores, labels):
    """ROC of the rule "flag if score >= threshold" over all thresholds.

    Returns (fpr, tpr, thresholds, auc). Ties are handled by moving to the
    next distinct score in one step, so AUC equals the probability that a
    random positive scores above a random negative (ties count one half)."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    distinct = np.r_[np.where(np.diff(s) != 0)[0], s.size - 1]
    tp = np.cumsum(y)[distinct]
    fp = np.cumsum(~y)[distinct]
    P, N = max(y.sum(), 1), max((~y).sum(), 1)
    tpr = np.r_[0.0, tp / P]
    fpr = np.r_[0.0, fp / N]
    thresholds = np.r_[np.inf, s[distinct]]
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, thresholds, auc


def confusion(scores, labels, threshold):
    """True/false positive rates of "flag if score > threshold"."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    flag = scores > threshold
    return {"tpr": float(flag[labels].mean()) if labels.any() else float("nan"),
            "fpr": float(flag[~labels].mean()) if (~labels).any() else float("nan"),
            "n_pos": int(labels.sum()), "n_neg": int((~labels).sum())}
