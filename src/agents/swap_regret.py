"""No-swap-regret learning via the Blum-Mansour (2007) reduction.

The firm runs m copies of Hedge, one per grid price. Copy j proposes a
distribution q_j. The firm plays the stationary distribution p of the
row-stochastic matrix Q with rows q_j (p = p Q), then feeds copy j the reward
vector scaled by p_j. If every copy has external regret R, the firm's swap
regret is at most m R.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.agents.hedge import softmax


def default_eta(T: int, m: int) -> float:
    """Each copy sees rewards scaled by p_j <= 1; use the Hedge rate for horizon T."""
    return float(np.sqrt(8.0 * np.log(m) / T))


@njit(cache=True)
def stationary(Q, out):
    """Stationary distribution of a positive row-stochastic matrix (p Q = p, sum p = 1)."""
    m = Q.shape[0]
    A = Q.T - np.eye(m)
    A[m - 1, :] = 1.0
    b = np.zeros(m)
    b[m - 1] = 1.0
    x = np.linalg.solve(A, b)
    total = 0.0
    for a in range(m):
        out[a] = max(x[a], 0.0)  # clip rounding noise
        total += out[a]
    for a in range(m):
        out[a] /= total


@njit(cache=True)
def distribution(scores, eta, Q, out):
    """Play distribution from the copies' cumulative rewards ``scores`` (m x m)."""
    m = scores.shape[0]
    for j in range(m):
        softmax(scores[j], eta, Q[j])
    stationary(Q, out)


@njit(cache=True)
def update(scores, p, rewards):
    m = scores.shape[0]
    for j in range(m):
        for a in range(m):
            scores[j, a] += p[j] * rewards[a]
