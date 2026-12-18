"""Follow the Perturbed Leader (Kalai & Vempala, 2005), full information.

Each period the firm plays argmax_a (sum of past rewards of a + U_a), with
fresh perturbations U_a ~ Uniform[0, scale]. With scale = sqrt(m T) the
expected regret is O(sqrt(m T)).
"""

from __future__ import annotations

import numpy as np
from numba import njit


def default_scale(T: int, m: int) -> float:
    return float(np.sqrt(m * T))


@njit(cache=True)
def act(scores, scale):
    best = 0
    best_val = -np.inf
    for a in range(scores.size):
        v = scores[a] + scale * np.random.random()
        if v > best_val:
            best_val = v
            best = a
    return best
