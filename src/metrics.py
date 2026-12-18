"""Outcome metrics for the collusion experiments."""

from __future__ import annotations

import numpy as np


def profit_gain(profit, pi_nash, pi_monopoly):
    """Calvano et al.'s normalized profit gain

        Delta = (pi - pi_Nash) / (pi_monopoly - pi_Nash),

    so 0 is the competitive (one-shot Nash) outcome and 1 is full collusion
    (joint-profit maximization). Values can fall below 0 or above 1.

    Broadcasts over arrays, so ``profit`` can be per-firm, per-session, or a
    time series as long as the benchmarks broadcast against it.
    """
    profit = np.asarray(profit, dtype=float)
    pi_nash = np.asarray(pi_nash, dtype=float)
    pi_monopoly = np.asarray(pi_monopoly, dtype=float)
    denom = pi_monopoly - pi_nash
    if np.any(denom <= 0):
        raise ValueError("pi_monopoly must exceed pi_nash")
    return (profit - pi_nash) / denom
