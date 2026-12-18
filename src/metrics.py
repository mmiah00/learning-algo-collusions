"""Outcome metrics for the collusion experiments.

* ``profit_gain``: Calvano et al.'s normalized profit gain.
* Limit cycles and impulse responses of learned one-period-memory strategies.
* Exact best-response checks: is each learned strategy optimal against the
  rival's learned strategy in the infinitely repeated game?

Strategies are "greedy" arrays of shape (2, m^2): greedy[i, s] is firm i's
grid action in state s, where state s = a_0 * m + a_1 encodes last period's
actions.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve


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


# ----------------------------------------------------------------------
# Deterministic play of learned strategies
# ----------------------------------------------------------------------
def decode_state(s: int, m: int) -> tuple[int, int]:
    """State index -> (firm 0 action, firm 1 action) played last period."""
    return divmod(int(s), m)


def next_state(greedy: np.ndarray, s: int, m: int) -> int:
    return int(greedy[0, s]) * m + int(greedy[1, s])


def limit_cycle(greedy: np.ndarray, s0: int, m: int) -> list[int]:
    """States visited on the cycle reached by greedy play from state ``s0``.

    Because the next state is the pair of actions just played, the cycle's
    states are exactly the price pairs charged along the cycle.
    """
    seen: dict[int, int] = {}
    path: list[int] = []
    s = int(s0)
    while s not in seen:
        seen[s] = len(path)
        path.append(s)
        s = next_state(greedy, s, m)
    return path[seen[s]:]


def play_path(greedy, s0, m, horizon, override=None):
    """Actions played for ``horizon`` periods starting from state ``s0``.

    ``override`` optionally fixes the actions in the first period, as a pair
    (a_0, a_1) where ``None`` means "follow the learned strategy".
    Returns an int array of shape (horizon, 2).
    """
    actions = np.empty((horizon, 2), dtype=np.int64)
    s = int(s0)
    for t in range(horizon):
        a = [int(greedy[0, s]), int(greedy[1, s])]
        if t == 0 and override is not None:
            for i in range(2):
                if override[i] is not None:
                    a[i] = int(override[i])
        actions[t] = a
        s = a[0] * m + a[1]
    return actions


def static_best_response(profits: np.ndarray, i: int, rival_action: int) -> int:
    """Firm i's one-shot best response on the grid to the rival's action."""
    if i == 0:
        return int(np.argmax(profits[:, rival_action, 0]))
    return int(np.argmax(profits[rival_action, :, 1]))


def impulse_response(greedy, s_pre, profits, deviator=0, horizon=1000, deviation_action=None):
    """Price response to a one-period forced deviation (Calvano et al., Sec. V.B).

    Starting in state ``s_pre``, the deviating firm is forced to play
    ``deviation_action`` (default: its static best response to what the rival
    plays that period) for one period; afterwards both firms follow their
    learned strategies.

    Returns (deviation_actions, baseline_actions), each of shape (horizon, 2),
    where period 0 is the deviation period and the baseline path is what would
    have happened without the deviation.
    """
    m = profits.shape[0]
    rival = 1 - deviator
    rival_action = int(greedy[rival, s_pre])
    if deviation_action is None:
        deviation_action = static_best_response(profits, deviator, rival_action)
    override = [None, None]
    override[deviator] = deviation_action
    dev = play_path(greedy, s_pre, m, horizon, override=override)
    base = play_path(greedy, s_pre, m, horizon)
    return dev, base


def discounted_sum(x: np.ndarray, delta: float) -> np.ndarray:
    """Discounted sum along axis 0."""
    return np.tensordot(delta ** np.arange(x.shape[0]), x, axes=(0, 0))


# ----------------------------------------------------------------------
# Exact best responses in the repeated game
# ----------------------------------------------------------------------
def best_response_mdp(greedy, profits, i):
    """Rewards and transitions faced by firm i when the rival's strategy is fixed.

    Returns (R, NS), each of shape (m^2, m): R[s, a] is firm i's stage profit
    from action a in state s, and NS[s, a] the resulting next state.
    """
    m = profits.shape[0]
    rival_act = np.asarray(greedy[1 - i], dtype=np.int64)[:, None]  # (S, 1)
    a = np.arange(m)[None, :]                                        # (1, m)
    if i == 0:
        return profits[a, rival_act, 0], a * m + rival_act
    return profits[rival_act, a, 1], rival_act * m + a


def policy_q(R, NS, delta, policy):
    """Action values of following ``policy`` after the first period.

    Solves V = R(s, policy(s)) + delta V(NS(s, policy(s))) exactly, then returns
    Q(s, a) = R(s, a) + delta V(NS(s, a)) and V. ``policy`` has shape (m^2,).
    """
    n_states = R.shape[0]
    states = np.arange(n_states)
    policy = np.asarray(policy, dtype=np.int64)
    # P_pi is a 0/1 matrix with one entry per row; a sparse solve avoids
    # dense multithreaded BLAS, which is much slower at this size.
    P = csr_matrix((np.ones(n_states), (states, NS[states, policy])),
                   shape=(n_states, n_states))
    V = spsolve((identity(n_states, format="csr") - delta * P).tocsc(), R[states, policy])
    return R + delta * V[NS], V


def optimal_q(R, NS, delta, init_policy=None, tol=1e-10, max_iter=1000):
    """Optimal action values of a deterministic MDP, by policy iteration.

    Solves Q*(s, a) = R(s, a) + delta * max_b Q*(NS(s, a), b) exactly.
    """
    states = np.arange(R.shape[0])
    policy = np.argmax(R, axis=1) if init_policy is None else np.asarray(init_policy).copy()
    for _ in range(max_iter):
        Q, _ = policy_q(R, NS, delta, policy)
        # Improvement, keeping the current action on (near-)ties to avoid cycling
        best = Q.max(axis=1)
        keep = Q[states, policy] >= best - tol
        new_policy = np.where(keep, policy, np.argmax(Q, axis=1))
        if np.array_equal(new_policy, policy):
            return Q
        policy = new_policy
    raise RuntimeError("policy iteration did not converge")


def best_response_check(greedy, profits, delta, states=None, tol=1e-8):
    """Is each firm's learned strategy a best response to its rival's?

    Two notions are reported, each restricted to ``states`` (default: all
    states; pass the limit-cycle states to check equilibrium on path):

    Exact best response (what Nash equilibrium of the repeated game requires).
    Against the rival's fixed learned strategy, firm i faces a deterministic
    MDP; we solve it for the optimal value V* and compare with the value V of
    the learned strategy.
      * ``is_br``: V(s) = V*(s) for every s in ``states``
      * ``value_loss``: mean of (V*(s) - V(s)) / V(s), the proportional gain in
        discounted profit a fully informed firm would get by switching to
        its best response (exploitability of the strategy profile)

    One-shot deviation check, as in Calvano et al. (2020, Sec. III.D). Q is
    computed by holding *both* firms at their learned strategies after the
    first period (a linear system), and the learned action is compared with
    the best one-period deviation.
      * ``one_shot_ok``: learned action maximizes this Q in every s in ``states``
      * ``one_shot_q_loss``: mean of (max_a Q(s, a) - Q(s, learned)) / max_a Q(s, a)
        (the paper's "Q-loss")

    The one-shot check is weaker on path: a profitable deviation may need
    several periods, passing through states where the firm's own learned
    strategy is suboptimal. Over all states the two notions coincide.
    """
    m = profits.shape[0]
    states = np.arange(m * m) if states is None else np.asarray(states, dtype=np.int64)
    out = {"is_br": np.zeros(2, dtype=bool), "value_loss": np.zeros(2),
           "one_shot_ok": np.zeros(2, dtype=bool), "one_shot_q_loss": np.zeros(2)}
    for i in range(2):
        R, NS = best_response_mdp(greedy, profits, i)
        policy = np.asarray(greedy[i], dtype=np.int64)
        Q_pi, V_pi = policy_q(R, NS, delta, policy)
        best_pi = Q_pi.max(axis=1)[states]
        own = Q_pi[states, policy[states]]
        out["one_shot_ok"][i] = bool(np.all(own >= best_pi - tol))
        out["one_shot_q_loss"][i] = float(np.mean((best_pi - own) / np.abs(best_pi)))

        V_star = optimal_q(R, NS, delta, init_policy=policy).max(axis=1)[states]
        V = V_pi[states]
        out["is_br"][i] = bool(np.all(V >= V_star - tol))
        out["value_loss"][i] = float(np.mean((V_star - V) / np.abs(V)))
    return out
