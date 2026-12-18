"""One compiled loop in which any two learning algorithms play the repeated pricing game.

Algorithm codes (``types``):
    QLEARNING  Calvano et al. Q-learning     params = (alpha, beta, delta, -)
    HEDGE      full-information Hedge        params = (eta, -, -, -)
    EXP3       bandit Exp3                   params = (eta, -, -, -)
    SWAP       Blum-Mansour no-swap-regret   params = (eta, -, -, -)
    FTPL       follow the perturbed leader   params = (scale, -, -, -)
    STATIC     fixed mixed strategy          distribution in ``static_dist``

Regret is measured for every agent the same way, from realized play: the
reward of price b in period t is firm i's profit had it charged b while the
rival charged what it actually charged, divided by the largest profit on the
grid so rewards lie in [0, 1]. External regret compares realized reward with
the best fixed price in hindsight; swap regret with the best mapping from each
price actually charged to a replacement price. Both are reported per period.

Stochastic stage games (market making, Phase 5) are supported through outcome
tables: ``outcomes[o, a0, a1]`` is the realized profit pair in outcome ``o``
and ``cdf[a0, a1]`` the cumulative outcome probabilities. ``profits`` is then
the *expected* profit table. Bandit-feedback learners (Q-learning, Exp3) learn
from realized profits; full-information learners (Hedge, swap-regret, FTPL)
receive the expected counterfactual profits, and regret and profits are
measured from the expected table. Rewards are mapped to [0, 1] by
``(profit - lo) / span``. With a single outcome no extra random numbers are
drawn, so deterministic games reproduce exactly.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from src.agents import exp3, ftpl, swap_regret
from src.agents.hedge import sample, softmax
from src.agents.qlearning import initial_q

QLEARNING, HEDGE, EXP3, SWAP, FTPL, STATIC = 0, 1, 2, 3, 4, 5
NAMES = {QLEARNING: "Q-learning", HEDGE: "Hedge", EXP3: "Exp3", SWAP: "Swap-regret",
         FTPL: "FTPL", STATIC: "Static"}


@njit(cache=True)
def _swap_regret(M):
    total = 0.0
    for a in range(M.shape[0]):
        best = M[a, 0]
        for b in range(1, M.shape[1]):
            if M[a, b] > best:
                best = M[a, b]
        total += best - M[a, a]
    return total


@njit(cache=True)
def play(profits, outcomes, cdf, lo, span, types, params, static_dist, T, window, n_blocks,
         seed, record):
    """Play T periods between agents of the given types.

    For Q-learners ``params[k, 3]`` (if positive) is the number of consecutive
    periods with an unchanged greedy strategy that counts as convergence; the
    first period at which that happens is reported (the run does not stop).

    Returns
    -------
    profit_full, profit_window : (2,) average (expected) profits
    price_window : (2,) average grid-price index over the last ``window`` periods
    freq_window : (2, m) action frequencies over the last ``window`` periods
    ext_full, swap_full, ext_window, swap_window : (2,) per-period regrets
    blocks : (n_blocks, 2) average price index in consecutive blocks of periods
    actions : (T, 2) if ``record`` else (0, 2)
    joint_window : (m, m) joint action frequencies over the last ``window`` periods
    conv_time : (2,) convergence period of each Q-learner, -1 if none
    """
    np.random.seed(seed)
    m = profits.shape[0]
    n_states = m * m
    K = outcomes.shape[0]

    # Algorithm state (allocated for every type; each agent uses its own part).
    q = np.zeros((2, n_states, m))
    greedy = np.zeros((2, n_states), dtype=np.int64)
    scores = np.zeros((2, m))          # Hedge / Exp3 / FTPL cumulative (estimated) rewards
    bm = np.zeros((2, m, m))           # Blum-Mansour copies' cumulative rewards
    Qbuf = np.zeros((m, m))
    p = np.zeros((2, m))
    for k in range(2):
        if types[k] == QLEARNING:
            q0 = initial_q(profits, params[k, 2])
            q[k] = q0[k]
            for s in range(n_states):
                greedy[k, s] = np.argmax(q[k, s])

    # Measurement accumulators.
    cum_r = np.zeros((2, m))
    earned = np.zeros(2)
    M = np.zeros((2, m, m))
    cum_r_w = np.zeros((2, m))
    earned_w = np.zeros(2)
    M_w = np.zeros((2, m, m))
    profit_full = np.zeros(2)
    profit_window = np.zeros(2)
    price_window = np.zeros(2)
    freq_window = np.zeros((2, m))
    blocks = np.zeros((n_blocks, 2))
    block_len = T // n_blocks
    actions = np.zeros((T if record else 0, 2), dtype=np.int64)
    joint_window = np.zeros((m, m))
    conv_time = np.full(2, -1, dtype=np.int64)
    streak = np.zeros(2, dtype=np.int64)
    realized = np.zeros(2)

    act = np.zeros(2, dtype=np.int64)
    r = np.zeros((2, m))
    s = np.random.randint(0, n_states)  # initial state for Q-learners (drawn first, as in run_session)
    w_start = T - window

    for t in range(T):
        # ---- choose prices -------------------------------------------------
        for k in range(2):
            typ = types[k]
            if typ == QLEARNING:
                if np.random.random() < np.exp(-params[k, 1] * t):
                    act[k] = np.random.randint(0, m)
                else:
                    act[k] = greedy[k, s]
            elif typ == HEDGE or typ == EXP3:
                softmax(scores[k], params[k, 0], p[k])
                act[k] = sample(p[k])
            elif typ == SWAP:
                swap_regret.distribution(bm[k], params[k, 0], Qbuf, p[k])
                act[k] = sample(p[k])
            elif typ == FTPL:
                act[k] = ftpl.act(scores[k], params[k, 0])
            else:  # STATIC
                act[k] = sample(static_dist[k])

        a0, a1 = act[0], act[1]
        s_next = a0 * m + a1
        for b in range(m):
            r[0, b] = (profits[b, a1, 0] - lo) / span
            r[1, b] = (profits[a0, b, 1] - lo) / span
        if K == 1:
            realized[0] = outcomes[0, a0, a1, 0]
            realized[1] = outcomes[0, a0, a1, 1]
        else:
            u = np.random.random()
            o = 0
            while o < K - 1 and u >= cdf[a0, a1, o]:
                o += 1
            realized[0] = outcomes[o, a0, a1, 0]
            realized[1] = outcomes[o, a0, a1, 1]

        # ---- learning updates ----------------------------------------------
        for k in range(2):
            typ = types[k]
            if typ == QLEARNING:
                alpha, delta = params[k, 0], params[k, 2]
                best_next = q[k, s_next, 0]
                for b in range(1, m):
                    if q[k, s_next, b] > best_next:
                        best_next = q[k, s_next, b]
                ak = act[k]
                q[k, s, ak] = (1.0 - alpha) * q[k, s, ak] + alpha * (
                    realized[k] + delta * best_next)
                g = np.argmax(q[k, s])
                if g != greedy[k, s]:
                    greedy[k, s] = g
                    streak[k] = 0
                else:
                    streak[k] += 1
                if conv_time[k] < 0 and params[k, 3] > 0 and streak[k] >= params[k, 3]:
                    conv_time[k] = t + 1
            elif typ == HEDGE or typ == FTPL:
                for b in range(m):
                    scores[k, b] += r[k, b]
            elif typ == EXP3:
                exp3.update(scores[k], p[k], act[k], (realized[k] - lo) / span)
            elif typ == SWAP:
                swap_regret.update(bm[k], p[k], r[k])

        # ---- measurement ---------------------------------------------------
        in_window = t >= w_start
        if in_window:
            joint_window[a0, a1] += 1.0
        for k in range(2):
            ak = act[k]
            earned[k] += r[k, ak]
            profit_full[k] += profits[a0, a1, k]
            for b in range(m):
                cum_r[k, b] += r[k, b]
                M[k, ak, b] += r[k, b]
            if in_window:
                earned_w[k] += r[k, ak]
                profit_window[k] += profits[a0, a1, k]
                price_window[k] += ak
                freq_window[k, ak] += 1.0
                for b in range(m):
                    cum_r_w[k, b] += r[k, b]
                    M_w[k, ak, b] += r[k, b]
            blk = min(t // block_len, n_blocks - 1)
            blocks[blk, k] += ak
        if record:
            actions[t, 0] = a0
            actions[t, 1] = a1
        s = s_next

    ext_full = np.zeros(2)
    swap_full = np.zeros(2)
    ext_window = np.zeros(2)
    swap_window = np.zeros(2)
    for k in range(2):
        ext_full[k] = (cum_r[k].max() - earned[k]) / T
        swap_full[k] = _swap_regret(M[k]) / T
        ext_window[k] = (cum_r_w[k].max() - earned_w[k]) / window
        swap_window[k] = _swap_regret(M_w[k]) / window
    profit_full /= T
    profit_window /= window
    price_window /= window
    freq_window /= window
    joint_window /= window
    last = T - block_len * (n_blocks - 1)
    for blk in range(n_blocks):
        blocks[blk] /= (block_len if blk < n_blocks - 1 else last)
    return (profit_full, profit_window, price_window, freq_window,
            ext_full, swap_full, ext_window, swap_window, blocks, actions,
            joint_window, conv_time)


def deterministic_tables(profits):
    """Outcome tables, CDF and reward scaling for a deterministic stage game."""
    m = profits.shape[0]
    lo = min(0.0, float(profits.min()))
    return profits[None], np.ones((m, m, 1)), lo, float(profits.max()) - lo


def run_match(profits, types, params, static_dist, T, window, n_blocks, seed, record):
    """Deterministic-game match; returns the first ten outputs of :func:`play`."""
    outcomes, cdf, lo, span = deterministic_tables(profits)
    return play(profits, outcomes, cdf, lo, span, types, params, static_dist, T, window,
                n_blocks, seed, record)[:10]


def run_matches(profits, types, params, static_dist, T, window, n_blocks, seeds):
    """Deterministic-game matches in parallel; returns the first nine outputs of
    :func:`play_many`."""
    outcomes, cdf, lo, span = deterministic_tables(profits)
    return play_many(profits, outcomes, cdf, lo, span, types, params, static_dist, T, window,
                     n_blocks, seeds)[:9]


@njit(cache=True, parallel=True)
def play_many(profits, outcomes, cdf, lo, span, types, params, static_dist, T, window,
              n_blocks, seeds):
    """Run independent matches in parallel; per-session ``types`` (n, 2),
    ``params`` (n, 2, 4), ``static_dist`` (n, 2, m) and ``seeds`` (n,)."""
    n = seeds.shape[0]
    m = profits.shape[0]
    profit_full = np.zeros((n, 2))
    profit_window = np.zeros((n, 2))
    price_window = np.zeros((n, 2))
    freq_window = np.zeros((n, 2, m))
    ext_full = np.zeros((n, 2))
    swap_full = np.zeros((n, 2))
    ext_window = np.zeros((n, 2))
    swap_window = np.zeros((n, 2))
    blocks = np.zeros((n, n_blocks, 2))
    joint_window = np.zeros((n, m, m))
    conv_time = np.zeros((n, 2), dtype=np.int64)
    for i in prange(n):
        out = play(profits, outcomes, cdf, lo, span, types[i], params[i], static_dist[i], T,
                   window, n_blocks, seeds[i], False)
        profit_full[i] = out[0]
        profit_window[i] = out[1]
        price_window[i] = out[2]
        freq_window[i] = out[3]
        ext_full[i] = out[4]
        swap_full[i] = out[5]
        ext_window[i] = out[6]
        swap_window[i] = out[7]
        blocks[i] = out[8]
        joint_window[i] = out[10]
        conv_time[i] = out[11]
    return (profit_full, profit_window, price_window, freq_window,
            ext_full, swap_full, ext_window, swap_window, blocks, joint_window, conv_time)
