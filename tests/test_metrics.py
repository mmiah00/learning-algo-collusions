import numpy as np
import pytest

from src.env.bertrand import LogitBertrand, grid_monopoly, grid_nash_equilibria
from src.metrics import (
    best_response_check,
    discounted_sum,
    impulse_response,
    limit_cycle,
    optimal_q,
    play_path,
    static_best_response,
)

M = 15


@pytest.fixture(scope="module")
def game():
    env = LogitBertrand.calvano_baseline()
    grid = env.price_grid()
    profits = env.grid_profits(grid)
    k_nash = grid_nash_equilibria(env, grid)[0][0]   # lower grid equilibrium
    k_mono = grid_monopoly(env, grid)[0]
    return profits, k_nash, k_mono


def constant(k0, k1):
    g = np.empty((2, M * M), dtype=np.int64)
    g[0], g[1] = k0, k1
    return g


def grim_trigger(k_coop, k_punish):
    """Cooperate at k_coop iff both cooperated last period; otherwise punish."""
    g = constant(k_punish, k_punish)
    s_coop = k_coop * M + k_coop
    g[:, s_coop] = k_coop
    return g


def test_limit_cycle_fixed_point(game):
    _, _, k_mono = game
    g = constant(k_mono, k_mono)
    assert limit_cycle(g, 0, M) == [k_mono * M + k_mono]


def test_limit_cycle_two_cycle():
    # Firm 0 alternates 3 <-> 5 depending on its own last action; firm 1 copies firm 0.
    g = constant(0, 0)
    for s in range(M * M):
        a0 = s // M
        g[0, s] = 5 if a0 == 3 else 3
        g[1, s] = a0
    cyc = limit_cycle(g, 0, M)
    assert len(cyc) == 2
    assert {divmod(s, M) for s in cyc} == {(3, 5), (5, 3)}


def test_play_path_override():
    g = constant(4, 6)
    path = play_path(g, 0, M, 3, override=(9, None))
    np.testing.assert_array_equal(path, [[9, 6], [4, 6], [4, 6]])


def test_static_best_response(game):
    profits, k_nash, _ = game
    # At a grid Nash equilibrium, each firm's static best response is its own action.
    assert static_best_response(profits, 0, k_nash) == k_nash
    assert static_best_response(profits, 1, k_nash) == k_nash


def test_grim_trigger_impulse_response(game):
    profits, k_nash, k_mono = game
    g = grim_trigger(k_mono, k_nash)
    s_coop = k_mono * M + k_mono
    dev, base = impulse_response(g, s_coop, profits, deviator=0, horizon=50)
    k_dev = static_best_response(profits, 0, k_mono)
    assert dev[0, 0] == k_dev and dev[0, 1] == k_mono
    assert np.all(dev[1:] == k_nash)          # punishment forever
    assert np.all(base == k_mono)             # collusion without deviation
    gain = discounted_sum(profits[dev[:, 0], dev[:, 1], 0] - profits[base[:, 0], base[:, 1], 0], 0.95)
    assert gain < 0


def test_discounted_sum():
    x = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    np.testing.assert_allclose(discounted_sum(x, 0.5), [1.75, 3.5])


def test_optimal_q_matches_value_iteration():
    rng = np.random.default_rng(0)
    S, A, d = 30, 4, 0.9
    R = rng.uniform(size=(S, A))
    NS = rng.integers(0, S, size=(S, A))
    Q = optimal_q(R, NS, d)
    Qv = np.zeros((S, A))
    for _ in range(2000):
        Qv = R + d * Qv.max(axis=1)[NS]
    np.testing.assert_allclose(Q, Qv, atol=1e-9)


def test_constant_nash_is_subgame_perfect(game):
    profits, k_nash, _ = game
    res = best_response_check(constant(k_nash, k_nash), profits, 0.95)
    assert res["is_br"].all() and res["one_shot_ok"].all()
    np.testing.assert_allclose(res["value_loss"], 0, atol=1e-12)
    np.testing.assert_allclose(res["one_shot_q_loss"], 0, atol=1e-12)


def test_constant_monopoly_is_not_an_equilibrium(game):
    profits, _, k_mono = game
    res = best_response_check(constant(k_mono, k_mono), profits, 0.95)
    assert not res["is_br"].any() and not res["one_shot_ok"].any()
    assert np.all(res["value_loss"] > 0)


def test_grim_trigger_is_subgame_perfect_when_patient(game):
    profits, k_nash, k_mono = game
    res = best_response_check(grim_trigger(k_mono, k_nash), profits, 0.95)
    assert res["is_br"].all()


def test_grim_trigger_fails_when_myopic(game):
    profits, k_nash, k_mono = game
    s_coop = k_mono * M + k_mono
    res = best_response_check(grim_trigger(k_mono, k_nash), profits, 0.0, states=[s_coop])
    assert not res["is_br"].any()


def test_one_shot_check_is_weaker_than_exact_best_response(game):
    """Firm 0 holds a high price and 'punishes itself' after any deviation.

    The rival always charges the same price, so the true best response is to
    undercut forever. A single-period deviation looks unprofitable because the
    firm's own learned continuation then plays a very high price for a period,
    but the exact check finds the profitable permanent deviation.
    """
    profits, _, _ = game
    rival, coop = 11, 10
    self_punish = int(np.argmin(profits[:, rival, 0]))
    g = constant(self_punish, rival)
    g[0, coop * M + rival] = coop
    g[0, self_punish * M + rival] = coop
    s = coop * M + rival
    res = best_response_check(g, profits, 0.95, states=[s])
    assert res["one_shot_ok"][0]
    assert not res["is_br"][0]
    # The exploit: charge the static best response to the rival's price forever.
    k_br = static_best_response(profits, 0, rival)
    v_learned = profits[coop, rival, 0] / 0.05
    v_exploit = profits[k_br, rival, 0] / 0.05
    np.testing.assert_allclose(res["value_loss"][0], v_exploit / v_learned - 1, rtol=1e-9)
