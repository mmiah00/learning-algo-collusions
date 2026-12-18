import numpy as np
import pytest

from src.agents.match import EXP3, HEDGE, QLEARNING, play
from src.agents.qlearning import run_session
from src.env.bertrand import LogitBertrand, grid_nash_equilibria
from src.env.market_making import MarketMaking, best_spread_distribution
from src.equilibria import extreme_equilibrium, pure_nash
from src.tournament import run_batch

ENV = MarketMaking()


def test_spread_grid():
    np.testing.assert_allclose(ENV.spread_grid(0.5), [0.5, 1.0, 1.5, 2.0, 2.5])
    assert ENV.spread_grid(0.0625).size == 40


def test_benchmarks():
    s0 = ENV.competitive_spread()
    assert abs(ENV.single_profit(s0)) < 1e-10
    assert 0 < s0 < ENV.info_value
    assert ENV.monopoly_spread() == pytest.approx(ENV.kappa, abs=1e-6)
    assert ENV.gain(ENV.monopoly_profit_per_firm()) == pytest.approx(1.0)


@pytest.mark.parametrize("tick", [0.5, 0.125])
def test_outcome_tables_consistent(tick):
    grid = ENV.spread_grid(tick)
    outcomes, probs = ENV.outcome_tables(grid)
    assert np.all(probs >= -1e-15)
    np.testing.assert_allclose(probs.sum(-1), 1.0)
    P = ENV.expected_profits(grid)
    f = ENV.single_profit(grid)
    m = grid.size
    for a in range(m):
        for b in range(m):
            sb = min(a, b)
            share = np.array([a < b, b < a], float) + (0.5 if a == b else 0.0)
            np.testing.assert_allclose(P[a, b], share * f[sb], atol=1e-14)
    # Realized profits are scaled into [0, 1].
    _, _, cdf, lo, span = ENV.kernel_tables(grid)
    r = (outcomes - lo) / span
    assert r.min() >= 0 and r.max() <= 1 + 1e-12
    np.testing.assert_allclose(cdf[..., -1], 1.0)


def test_pure_nash_matches_bertrand_grid_equilibria():
    env = LogitBertrand.calvano_baseline()
    grid = env.price_grid()
    assert pure_nash(env.grid_profits(grid)) == grid_nash_equilibria(env, grid)


def test_large_tick_supports_wide_spread_equilibrium():
    """With a half-tick of 0.5, undercutting from 1.0 to 0.5 costs more than it
    gains, so (1.0, 1.0) is a stage-game Nash equilibrium (Cartea et al.)."""
    grid = ENV.spread_grid(0.5)
    P = ENV.expected_profits(grid)
    assert (1, 1) in pure_nash(P)


def test_ce_below_cce_at_fine_tick():
    """External regret alone permits much wider spreads than swap regret."""
    grid = ENV.spread_grid(0.125)
    P, _, _, _, span = ENV.kernel_tables(grid)
    cce = ENV.gain(extreme_equilibrium(P, "cce", 0, True, scale=span).profits).mean()
    ce = ENV.gain(extreme_equilibrium(P, "ce", 0, True, scale=span).profits).mean()
    ne = max(ENV.gain(P[a, b]).mean() for a, b in pure_nash(P))
    assert ce == pytest.approx(ne, abs=1e-6)
    assert cce > ce + 0.3


def test_best_spread_distribution():
    grid = ENV.spread_grid(0.5)
    J = np.zeros((5, 5))
    J[1, 3] = 0.5
    J[4, 2] = 0.25
    J[0, 0] = 0.25
    np.testing.assert_allclose(best_spread_distribution(J, grid), [0.25, 0.5, 0.25, 0, 0])


def _tables(tick):
    grid = ENV.spread_grid(tick)
    return grid, ENV.kernel_tables(grid)


def reference_stochastic_qlearning(P, outcomes, cdf, alpha, beta, delta, T, seed):
    """Plain-Python Q-learning on realized profits (same RNG draw order as the kernel)."""
    np.random.seed(seed)
    m = P.shape[0]
    q = np.empty((2, m * m, m))
    for a in range(m):
        q[0, :, a] = P[a, :, 0].sum() / ((1 - delta) * m)
        q[1, :, a] = P[:, a, 1].sum() / ((1 - delta) * m)
    greedy = q.argmax(axis=2)
    s = np.random.randint(0, m * m)
    actions = []
    for t in range(T):
        eps = np.exp(-beta * t)
        act = [np.random.randint(0, m) if np.random.random() < eps else greedy[i, s]
               for i in range(2)]
        u = np.random.random()
        o = int(np.searchsorted(cdf[act[0], act[1]], u, side="right"))
        o = min(o, outcomes.shape[0] - 1)
        s_next = act[0] * m + act[1]
        for i in range(2):
            target = outcomes[o, act[0], act[1], i] + delta * q[i, s_next].max()
            q[i, s, act[i]] = (1 - alpha) * q[i, s, act[i]] + alpha * target
            greedy[i, s] = q[i, s].argmax()
        actions.append(act)
        s = s_next
    return np.array(actions)


def test_stochastic_qlearning_matches_reference():
    grid, (P, O, C, lo, span) = _tables(0.25)
    m = grid.size
    T = 5_000
    params = np.array([[0.15, 5e-4, 0.95, 0], [0.15, 5e-4, 0.95, 0]])
    out = play(P, O, C, lo, span, np.array([QLEARNING, QLEARNING]), params,
               np.full((2, m), 1 / m), T, 500, 10, 11, True)
    ref = reference_stochastic_qlearning(P, O, C, 0.15, 5e-4, 0.95, T, 11)
    np.testing.assert_array_equal(out[9], ref)


def test_stochastic_measurements_use_expected_table():
    grid, (P, O, C, lo, span) = _tables(0.25)
    m = grid.size
    T, W = 4_000, 900
    params = np.array([[0.05, 0, 0, 0], [0.01, 0, 0, 0]])
    out = play(P, O, C, lo, span, np.array([HEDGE, EXP3]), params,
               np.full((2, m), 1 / m), T, W, 10, 4, True)
    pf, pw, _, freq_w, ext, swp, ext_w, swp_w, _, acts, joint, _ = out
    rewards = [(P[:, acts[:, 1], 0].T - lo) / span, (P[acts[:, 0], :, 1] - lo) / span]
    for k in range(2):
        r = rewards[k]
        earned = r[np.arange(T), acts[:, k]]
        np.testing.assert_allclose(ext[k], (r.sum(0).max() - earned.sum()) / T)
        rw, ew = r[-W:], earned[-W:]
        np.testing.assert_allclose(ext_w[k], (rw.sum(0).max() - ew.sum()) / W)
    np.testing.assert_allclose(pf, P[acts[:, 0], acts[:, 1]].mean(0))
    J = np.zeros((m, m))
    np.add.at(J, (acts[-W:, 0], acts[-W:, 1]), 1.0 / W)
    np.testing.assert_allclose(joint, J)
    np.testing.assert_allclose(freq_w[0], J.sum(1))


def test_convergence_time_bounded_by_joint_criterion():
    """Each Q-learner's own stability streak reaches N no later than the joint
    criterion used by run_session (which needs both strategies unchanged)."""
    env = LogitBertrand.calvano_baseline()
    P = env.grid_profits(env.price_grid())
    m = P.shape[0]
    beta, N = 2e-5, 2_000
    _, _, _, t_joint, converged = run_session(P, 0.15, beta, 0.95, N, 3_000_000, 7)
    assert converged
    params = np.array([[0.15, beta, 0.95, N]] * 2)
    out = play(P, P[None], np.ones((m, m, 1)), 0.0, float(P.max()),
               np.array([QLEARNING, QLEARNING]), params, np.full((2, m), 1 / m),
               int(t_joint) + 10, 100, 10, 7, False)
    conv = out[11]
    assert np.all(conv > 0) and conv.max() <= t_joint


def test_run_batch_market_making_hedge_reaches_equilibrium():
    """Two Hedge dealers with the coarsest tick settle on a pure grid equilibrium."""
    from src.tournament import CODES, default_params
    T = 100_000
    p = default_params(CODES["Hedge"], T, 5)
    r = run_batch(ENV, [[HEDGE, HEDGE]] * 4, [[p, p]] * 4, T, T // 10, seed=3, n_blocks=10,
                  tick=0.5)
    grid = ENV.spread_grid(0.5)
    P = ENV.expected_profits(grid)
    ne_gains = [ENV.gain(P[a, b]).mean() for a, b in pure_nash(P)]
    for g in r.gain_window.mean(axis=1):
        assert min(abs(g - v) for v in ne_gains) < 0.03
    assert r.joint_window.shape == (4, 5, 5)
