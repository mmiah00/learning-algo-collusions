import numpy as np
import pytest

from src.agents.qlearning import initial_q, run_session, run_sessions
from src.env.bertrand import LogitBertrand
from src.simulate import QLearningRun, analyze_sessions, run_qlearning


@pytest.fixture(scope="module")
def game():
    env = LogitBertrand.calvano_baseline()
    grid = env.price_grid()
    return env, grid, env.grid_profits(grid)


def reference_session(profits, alpha, beta, delta, conv_periods, max_periods, seed):
    """Plain-Python Q-learning following Calvano et al. step by step.

    Uses NumPy's legacy global RNG, which Numba reproduces exactly, so the
    compiled kernel must match this implementation draw for draw.
    """
    np.random.seed(seed)
    m = profits.shape[0]
    q = np.empty((2, m * m, m))
    for a in range(m):
        q[0, :, a] = profits[a, :, 0].sum() / ((1 - delta) * m)
        q[1, :, a] = profits[:, a, 1].sum() / ((1 - delta) * m)
    greedy = q.argmax(axis=2)
    s = np.random.randint(0, m * m)
    streak, t = 0, 0
    while t < max_periods:
        eps = np.exp(-beta * t)
        act = []
        for i in range(2):
            act.append(np.random.randint(0, m) if np.random.random() < eps else greedy[i, s])
        s_next = act[0] * m + act[1]
        stable = True
        for i in range(2):
            target = profits[act[0], act[1], i] + delta * q[i, s_next].max()
            q[i, s, act[i]] = (1 - alpha) * q[i, s, act[i]] + alpha * target
            g = q[i, s].argmax()
            if g != greedy[i, s]:
                greedy[i, s] = g
                stable = False
        streak = streak + 1 if stable else 0
        s, t = s_next, t + 1
        if streak >= conv_periods:
            return q, greedy, s, t, True
    return q, greedy, s, t, False


def test_initial_q_formula(game):
    _, _, profits = game
    q = initial_q(profits, 0.95)
    assert q.shape == (2, 225, 15)
    np.testing.assert_allclose(q[0, 0], profits[:, :, 0].mean(axis=1) / 0.05)
    np.testing.assert_allclose(q[1, 0], profits[:, :, 1].mean(axis=0) / 0.05)
    np.testing.assert_allclose(q[:, 17], q[:, 0])  # independent of the state


def test_kernel_matches_reference(game):
    _, _, profits = game
    args = (profits, 0.15, 1e-4, 0.95, 10**9, 20_000, 123)
    q, g, s, t, c = run_session(*args)
    q_ref, g_ref, s_ref, t_ref, c_ref = reference_session(*args)
    np.testing.assert_allclose(q, q_ref, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(g, g_ref)
    assert (s, t, c) == (s_ref, t_ref, c_ref)


def test_kernel_matches_reference_through_convergence(game):
    _, _, profits = game
    args = (profits, 0.3, 5e-4, 0.9, 2_000, 10**6, 7)
    q, g, s, t, c = run_session(*args)
    q_ref, g_ref, s_ref, t_ref, c_ref = reference_session(*args)
    assert c and c_ref
    assert (s, t) == (s_ref, t_ref)
    np.testing.assert_array_equal(g, g_ref)
    np.testing.assert_allclose(q, q_ref, rtol=0, atol=1e-10)


def test_convergence_rule(game):
    _, _, profits = game
    _, _, _, t, c = run_session(profits, 0.15, 1e-3, 0.95, 5_000, 10**7, 0)
    assert c
    assert t >= 5_000


def test_max_periods_cap(game):
    _, _, profits = game
    _, _, _, t, c = run_session(profits, 0.15, 1e-9, 0.95, 100_000, 1_000, 0)
    assert not c
    assert t == 1_000


def test_parallel_matches_serial(game):
    _, _, profits = game
    seeds = np.array([3, 1, 4, 1, 5])
    n = seeds.size
    alpha = np.full(n, 0.15)
    beta = np.full(n, 1e-3)
    delta = np.array([0.5, 0.9, 0.7, 0.9, 0.95])  # sessions 1 and 3 share seed and delta
    greedy, state, periods, conv = run_sessions(profits, alpha, beta, delta, 5_000, 10**7, seeds)
    for k in range(n):
        _, g, s, t, c = run_session(profits, alpha[k], beta[k], delta[k], 5_000, 10**7, seeds[k])
        np.testing.assert_array_equal(greedy[k], g)
        assert (state[k], periods[k], conv[k]) == (s, t, c)
    # identical seeds and parameters give identical sessions
    np.testing.assert_array_equal(greedy[1], greedy[3])


def test_run_qlearning_reproducible_and_broadcasts(game, tmp_path):
    env, grid, profits = game
    kw = dict(beta=1e-3, conv_periods=5_000, max_periods=10**7)
    r1 = run_qlearning(env, 6, seed=11, **kw)
    r2 = run_qlearning(env, 6, seed=11, **kw)
    np.testing.assert_array_equal(r1.greedy, r2.greedy)
    np.testing.assert_allclose(r1.grid, grid)
    np.testing.assert_allclose(r1.profits, profits)

    sweep = run_qlearning(env, seed=0, alpha=[0.1, 0.2, 0.3], **kw)
    assert sweep.n == 3
    np.testing.assert_allclose(sweep.alpha, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(sweep.delta, 0.95)

    r1.save(tmp_path / "run.npz")
    loaded = QLearningRun.load(tmp_path / "run.npz")
    np.testing.assert_array_equal(loaded.greedy, r1.greedy)
    assert loaded.conv_periods == 5_000


def test_analyze_sessions_shapes(game):
    env, _, _ = game
    run = run_qlearning(env, 4, seed=2, beta=1e-3, conv_periods=5_000)
    out = analyze_sessions(run, env, plot_horizon=20)
    assert out["gain"].shape == (4,)
    assert out["ir_price"].shape == (4, 21, 2)
    assert np.all(out["cycle_len"] >= 1)
    # before the deviation, the deviation path and the baseline path coincide
    np.testing.assert_allclose(out["ir_price"][:, 0], out["ir_base_price"][:, 0])
