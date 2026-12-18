"""Hedge / multiplicative weights (full-information feedback).

Each period the firm computes the profit every grid price *would* have earned
against the rival's realized price (this requires knowing the demand model),
adds it to a running total, and plays price a with probability proportional
to exp(eta * total_a). Rewards are profits scaled into [0, 1].
"""

from __future__ import annotations

import numpy as np
from numba import njit


def default_eta(T: int, m: int) -> float:
    """Learning rate minimizing the standard regret bound ln(m)/eta + eta T / 8."""
    return float(np.sqrt(8.0 * np.log(m) / T))


@njit(cache=True)
def softmax(scores, eta, out):
    """out[a] proportional to exp(eta * scores[a]), computed stably."""
    top = scores[0]
    for a in range(1, scores.size):
        if scores[a] > top:
            top = scores[a]
    total = 0.0
    for a in range(scores.size):
        out[a] = np.exp(eta * (scores[a] - top))
        total += out[a]
    for a in range(scores.size):
        out[a] /= total


@njit(cache=True)
def sample(p):
    """Draw an index from distribution ``p`` using one uniform draw."""
    u = np.random.random()
    acc = 0.0
    for a in range(p.size - 1):
        acc += p[a]
        if u < acc:
            return a
    return p.size - 1
