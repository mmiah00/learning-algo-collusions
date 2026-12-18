"""Q-learning pricing agents (Calvano, Calzolari, Denicolò & Pastorello, AER 2020).

Each of two firms runs independent tabular Q-learning:

* State: last period's pair of grid prices (one-period memory), encoded as
  s = a_1 * m + a_2, so there are m^2 states.
* Exploration: epsilon-greedy with epsilon_t = exp(-beta * t).
* Update after each period, for the action a_i actually taken in state s:
      Q_i(s, a_i) <- (1 - alpha) Q_i(s, a_i) + alpha [pi_i + delta max_a Q_i(s', a)]
* Initialization: Q_i(s, a_i) is the discounted payoff of a_i when the rival
  randomizes uniformly, sum_{a_j} pi_i(a_i, a_j) / ((1 - delta) m), for every s.
* Convergence: stop when neither agent's greedy action has changed in any
  state for ``conv_periods`` consecutive periods (100,000 in the paper), or
  after ``max_periods``.

The kernels are compiled with Numba. Each session seeds the RNG at its own
start, so results are reproducible regardless of how sessions are scheduled
across threads.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def initial_q(profits: np.ndarray, delta: float) -> np.ndarray:
    """Calvano et al.'s Q initialization. ``profits`` has shape (m, m, 2)."""
    m = profits.shape[0]
    n_states = m * m
    q = np.empty((2, n_states, m))
    for a in range(m):
        v0 = 0.0
        v1 = 0.0
        for b in range(m):
            v0 += profits[a, b, 0]  # firm 0 plays a, rival plays b
            v1 += profits[b, a, 1]  # firm 1 plays a, rival plays b
        v0 /= (1.0 - delta) * m
        v1 /= (1.0 - delta) * m
        for s in range(n_states):
            q[0, s, a] = v0
            q[1, s, a] = v1
    return q


@njit(cache=True)
def run_session(profits, alpha, beta, delta, conv_periods, max_periods, seed):
    """Run one learning session until convergence.

    Parameters
    ----------
    profits : (m, m, 2) array, profits[a_0, a_1, i] is firm i's stage profit
    alpha, beta, delta : learning rate, exploration decay, discount factor
    conv_periods : periods of unchanged greedy strategies needed to stop
    max_periods : hard cap on session length
    seed : RNG seed for this session

    Returns
    -------
    q : (2, m^2, m) final Q-matrices
    greedy : (2, m^2) greedy actions at termination
    state : state at termination
    t : number of periods run
    converged : whether the convergence criterion was met
    """
    np.random.seed(seed)
    m = profits.shape[0]
    n_states = m * m
    q = initial_q(profits, delta)

    greedy = np.empty((2, n_states), dtype=np.int64)
    for i in range(2):
        for s in range(n_states):
            greedy[i, s] = np.argmax(q[i, s])

    s = np.random.randint(0, n_states)
    act = np.empty(2, dtype=np.int64)
    streak = 0
    t = 0
    converged = False
    while t < max_periods:
        eps = np.exp(-beta * t)
        for i in range(2):
            if np.random.random() < eps:
                act[i] = np.random.randint(0, m)
            else:
                act[i] = greedy[i, s]
        s_next = act[0] * m + act[1]

        stable = True
        for i in range(2):
            best_next = q[i, s_next, 0]
            for a in range(1, m):
                if q[i, s_next, a] > best_next:
                    best_next = q[i, s_next, a]
            a_i = act[i]
            q[i, s, a_i] = (1.0 - alpha) * q[i, s, a_i] + alpha * (
                profits[act[0], act[1], i] + delta * best_next
            )
            g = np.argmax(q[i, s])
            if g != greedy[i, s]:
                greedy[i, s] = g
                stable = False

        streak = streak + 1 if stable else 0
        s = s_next
        t += 1
        if streak >= conv_periods:
            converged = True
            break
    return q, greedy, s, t, converged


@njit(cache=True, parallel=True)
def run_sessions(profits, alpha, beta, delta, conv_periods, max_periods, seeds):
    """Run many independent sessions in parallel.

    ``alpha``, ``beta``, ``delta`` and ``seeds`` are arrays of length
    n_sessions, so a single call can sweep a parameter grid. Only greedy
    strategies are returned (the Q-matrices are large and not needed for the
    analysis); use ``run_session`` directly to inspect Q.
    """
    n = seeds.shape[0]
    m = profits.shape[0]
    greedy = np.empty((n, 2, m * m), dtype=np.int64)
    state = np.empty(n, dtype=np.int64)
    periods = np.empty(n, dtype=np.int64)
    converged = np.empty(n, dtype=np.bool_)
    for k in prange(n):
        _, g, s, t, c = run_session(profits, alpha[k], beta[k], delta[k],
                                    conv_periods, max_periods, seeds[k])
        greedy[k] = g
        state[k] = s
        periods[k] = t
        converged[k] = c
    return greedy, state, periods, converged
