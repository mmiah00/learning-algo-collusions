"""Exp3 (bandit feedback): the firm observes only its own realized profit.

Uses the loss-based importance-weighted estimator (Lattimore & Szepesvari,
Bandit Algorithms, Ch. 11), which keeps estimates bounded above:

    X_hat_a = 1 - 1{A_t = a} (1 - X_t) / P_t(a),

and plays P_t(a) proportional to exp(eta * sum_s X_hat_a(s)).
"""

from __future__ import annotations

import numpy as np
from numba import njit


def default_eta(T: int, m: int) -> float:
    """eta = sqrt(2 ln m / (m T)), giving expected regret <= sqrt(2 T m ln m)."""
    return float(np.sqrt(2.0 * np.log(m) / (m * T)))


@njit(cache=True)
def update(estimates, p, action, reward):
    for a in range(estimates.size):
        estimates[a] += 1.0
    estimates[action] -= (1.0 - reward) / p[action]
