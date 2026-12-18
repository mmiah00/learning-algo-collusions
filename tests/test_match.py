import numpy as np
import pytest

from src.agents import exp3, ftpl, hedge, swap_regret
from src.agents.match import EXP3, FTPL, HEDGE, QLEARNING, STATIC, SWAP, run_match, run_matches
from src.env.bertrand import LogitBertrand
from src.metrics import static_best_response

M = 15


@pytest.fixture(scope="module")
def profits():
    env = LogitBertrand.calvano_baseline()
    return env.grid_profits(env.price_grid())


def params_for(code, T, **kw):
    p = np.zeros(4)
    if code == QLEARNING:
        p[:3] = kw.get("alpha", 0.15), kw.get("beta", 4e-6), kw.get("delta", 0.95)
    elif code in (HEDGE, SWAP):
        p[0] = kw.get("eta", hedge.default_eta(T, M))
    elif code == EXP3:
        p[0] = kw.get("eta", exp3.default_eta(T, M))
    elif code == FTPL:
        p[0] = kw.get("scale", ftpl.default_scale(T, M))
    return p


def play(profits, t0, t1, T, window=None, seed=0, static=None, record=False, **kw):
    types = np.array([t0, t1])
    params = np.stack([params_for(t0, T, **kw), params_for(t1, T, **kw)])
    sd = np.full((2, M), 1.0 / M) if static is None else np.asarray(static, float)
    return run_match(profits, types, params, sd, T, window or T // 10, 10, seed, record)


def point_mass(k):
    d = np.zeros(M)
    d[k] = 1.0
    return d


def reference_qlearning_actions(profits, alpha, beta, delta, T, seed):
    """Plain-Python Calvano Q-learning (same RNG draw order), recording actions."""
    np.random.seed(seed)
    m = profits.shape[0]
    q = np.empty((2, m * m, m))
    for a in range(m):
        q[0, :, a] = profits[a, :, 0].sum() / ((1 - delta) * m)
        q[1, :, a] = profits[:, a, 1].sum() / ((1 - delta) * m)
    greedy = q.argmax(axis=2)
    s = np.random.randint(0, m * m)
    actions = []
    for t in range(T):
        eps = np.exp(-beta * t)
        act = [np.random.randint(0, m) if np.random.random() < eps else greedy[i, s] for i in range(2)]
        s_next = act[0] * m + act[1]
        for i in range(2):
            target = profits[act[0], act[1], i] + delta * q[i, s_next].max()
            q[i, s, act[i]] = (1 - alpha) * q[i, s, act[i]] + alpha * target
            greedy[i, s] = q[i, s].argmax()
        actions.append(act)
        s = s_next
    return np.array(actions)


def test_qlearning_in_match_kernel_matches_reference(profits):
    T = 20_000
    out = play(profits, QLEARNING, QLEARNING, T, seed=5, record=True, beta=1e-4)
    ref = reference_qlearning_actions(profits, 0.15, 1e-4, 0.95, T, seed=5)
    np.testing.assert_array_equal(out[9], ref)


def test_measurements_match_numpy(profits):
    T, W = 3_000, 700
    out = play(profits, HEDGE, EXP3, T, window=W, seed=3, record=True)
    pf, pw, price_w, freq_w, ext, swp, ext_w, swp_w, blocks, acts = out
    scale = profits.max()
    rewards = [profits[:, acts[:, 1], 0].T / scale,   # (T, m): firm 0's reward for each price
               profits[acts[:, 0], :, 1] / scale]     # firm 1
    for k in range(2):
        r = rewards[k]
        earned = r[np.arange(T), acts[:, k]]
        np.testing.assert_allclose(ext[k], (r.sum(0).max() - earned.sum()) / T)
        Msw = np.zeros((M, M))
        np.add.at(Msw, acts[:, k], r)
        np.testing.assert_allclose(swp[k], (Msw.max(1) - np.diag(Msw)).sum() / T)
        rw, ew = r[-W:], earned[-W:]
        np.testing.assert_allclose(ext_w[k], (rw.sum(0).max() - ew.sum()) / W)
        np.testing.assert_allclose(freq_w[k], np.bincount(acts[-W:, k], minlength=M) / W)
        np.testing.assert_allclose(price_w[k], acts[-W:, k].mean())
    realized = profits[acts[:, 0], acts[:, 1]]
    np.testing.assert_allclose(pf, realized.mean(0))
    np.testing.assert_allclose(pw, realized[-W:].mean(0))
    np.testing.assert_allclose(blocks[0], acts[:300].mean(0))


def test_swap_regret_dominates_external_regret(profits):
    out = play(profits, SWAP, FTPL, 5_000, seed=1)
    assert np.all(out[5] >= out[4] - 1e-12)
    assert np.all(out[7] >= out[6] - 1e-12)


def test_stationary_distribution():
    rng = np.random.default_rng(0)
    Q = rng.uniform(0.1, 1, size=(M, M))
    Q /= Q.sum(1, keepdims=True)
    p = np.zeros(M)
    swap_regret.stationary(Q, p)
    np.testing.assert_allclose(p @ Q, p, atol=1e-12)
    np.testing.assert_allclose(p.sum(), 1)


def test_softmax_and_sample():
    p = np.zeros(4)
    hedge.softmax(np.array([0.0, 1.0, 2.0, 1000.0]), 1.0, p)
    assert np.isfinite(p).all() and p[3] > 0.999
    out = play(np.ones((M, M, 2)), STATIC, STATIC, 30_000, window=30_000,
               static=[np.linspace(1, 2, M) / np.linspace(1, 2, M).sum(), point_mass(4)])
    np.testing.assert_allclose(out[3][0], np.linspace(1, 2, M) / np.linspace(1, 2, M).sum(), atol=0.01)
    np.testing.assert_allclose(out[3][1], point_mass(4))


@pytest.mark.parametrize("code", [HEDGE, EXP3, SWAP, FTPL])
def test_learner_finds_best_response_to_fixed_price(profits, code):
    rival = 9
    T = 100_000
    out = play(profits, code, STATIC, T, seed=2, static=[point_mass(0), point_mass(rival)])
    # Profit is flat near the optimum (grid prices 4 and 5 earn within 0.05% of
    # each other here), so the learner may split between near-ties; require its
    # end-of-run play to be near-optimal rather than a point mass.
    reward = profits[:, rival, 0] / profits.max()
    # Bandit feedback learns more slowly (Exp3's bound here is ~0.028 per period).
    tol = 0.01 if code == EXP3 else 0.002
    assert out[3][0] @ reward > reward.max() - tol
    assert out[3][0, static_best_response(profits, 0, rival)] > 0.3
    assert out[4][0] < 0.02                    # small average external regret


def test_hedge_regret_within_theoretical_bound(profits):
    T = 200_000
    out = play(profits, HEDGE, STATIC, T, seed=4, static=[point_mass(0), np.full(M, 1 / M)])
    bound = np.sqrt(np.log(M) / (2 * T))       # expected-regret bound at the default eta
    assert out[4][0] < bound + 3 / np.sqrt(T)  # plus a few standard deviations of sampling noise


def test_swap_learner_has_low_swap_regret_against_mixed_rival(profits):
    T = 200_000
    rng = np.random.default_rng(1)
    d = rng.uniform(size=M)
    out = play(profits, SWAP, STATIC, T, seed=4, static=[point_mass(0), d / d.sum()])
    assert out[5][0] < 0.01


def test_parallel_matches_serial(profits):
    T = 4_000
    types = np.array([[HEDGE, EXP3], [SWAP, FTPL], [QLEARNING, HEDGE]])
    params = np.stack([np.stack([params_for(a, T), params_for(b, T, beta=1e-3)]) for a, b in types])
    sd = np.full((3, 2, M), 1.0 / M)
    seeds = np.array([11, 12, 13])
    par = run_matches(profits, types, params, sd, T, 400, 10, seeds)
    for i in range(3):
        ser = run_match(profits, types[i], params[i], sd[i], T, 400, 10, seeds[i], False)
        for a, b in zip(par, ser[:9]):
            np.testing.assert_array_equal(a[i], b)
