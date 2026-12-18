import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from src.env.bertrand import (
    LogitBertrand,
    continuous_benchmarks,
    grid_benchmarks,
    grid_monopoly,
    grid_nash_equilibria,
)
from src.metrics import profit_gain


@pytest.fixture
def env():
    return LogitBertrand.calvano_baseline()


ASYMMETRIC = [
    LogitBertrand(a=[2.0, 2.2], c=[1.0, 1.1]),          # quality/cost asymmetry
    LogitBertrand.calvano_baseline(n=3),                 # three firms
    LogitBertrand(a=[2.0, 2.0], c=[1.0, 1.0], mu=0.05),  # near-homogeneous goods
]


# ----------------------------------------------------------------------
# Demand
# ----------------------------------------------------------------------
def test_demand_shares_valid(env):
    rng = np.random.default_rng(0)
    p = rng.uniform(0.5, 3.0, size=(1000, 2))
    q = env.demand(p)
    assert q.shape == p.shape
    assert np.all(q > 0)
    assert np.all(q.sum(axis=-1) < 1)  # outside good keeps some share


def test_demand_matches_formula(env):
    p = np.array([1.6, 1.8])
    e = np.exp((env.a - p) / env.mu)
    expected = e / (e.sum() + np.exp(env.a0 / env.mu))
    np.testing.assert_allclose(env.demand(p), expected)


def test_demand_stable_at_extreme_prices(env):
    q = env.demand(np.array([-50.0, 50.0]))
    assert np.all(np.isfinite(q))
    np.testing.assert_allclose(q, [1.0, 0.0], atol=1e-12)


# ----------------------------------------------------------------------
# Continuous benchmarks: match Calvano et al. (2020), Section II
# ----------------------------------------------------------------------
def test_baseline_matches_paper(env):
    b = continuous_benchmarks(env)
    np.testing.assert_allclose(b.p_nash, 1.4729, atol=1e-4)
    np.testing.assert_allclose(b.p_monopoly, 1.9250, atol=1e-4)
    np.testing.assert_allclose(b.pi_nash, 0.2229, atol=1e-4)
    np.testing.assert_allclose(b.pi_monopoly, 0.3375, atol=1e-4)


@pytest.mark.parametrize("game", [LogitBertrand.calvano_baseline()] + ASYMMETRIC)
def test_nash_has_no_profitable_deviation(game):
    p_n = game.nash_prices()
    pi_n = game.profit(p_n)
    for i in range(game.n):
        def neg_profit(x):
            p = p_n.copy()
            p[i] = x
            return -game.profit(p)[i]

        res = minimize_scalar(neg_profit, bounds=(game.c[i], game.c[i] + 5), method="bounded",
                              options={"xatol": 1e-10})
        assert -res.fun <= pi_n[i] + 1e-9
        np.testing.assert_allclose(res.x, p_n[i], atol=1e-5)


@pytest.mark.parametrize("game", [LogitBertrand.calvano_baseline()] + ASYMMETRIC)
def test_monopoly_maximizes_joint_profit(game):
    p_m = game.monopoly_prices()
    res = minimize(lambda p: -game.profit(p).sum(), x0=game.c + 0.5, method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000})
    np.testing.assert_allclose(res.x, p_m, atol=1e-4)
    assert game.profit(p_m).sum() >= -res.fun - 1e-12


@pytest.mark.parametrize("game", [LogitBertrand.calvano_baseline()] + ASYMMETRIC)
def test_monopoly_above_nash(game):
    b = continuous_benchmarks(game)
    assert np.all(b.p_monopoly > b.p_nash)
    assert b.pi_monopoly.sum() > b.pi_nash.sum()


def test_monopoly_markups_equal_across_firms():
    game = ASYMMETRIC[0]
    markup = game.monopoly_prices() - game.c
    np.testing.assert_allclose(markup[0], markup[1])


def test_best_response_fixed_point_is_nash(env):
    p_n = env.nash_prices()
    for i in range(env.n):
        np.testing.assert_allclose(env.best_response(p_n, i), p_n[i], atol=1e-10)


def test_best_response_increasing_in_rival_price(env):
    # Prices are strategic complements under logit demand.
    brs = [env.best_response(np.array([1.5, r]), 0) for r in np.linspace(1.3, 2.2, 10)]
    assert np.all(np.diff(brs) > 0)


# ----------------------------------------------------------------------
# Discrete grid
# ----------------------------------------------------------------------
def test_price_grid_matches_paper(env):
    b = continuous_benchmarks(env)
    g = env.price_grid(m=15, xi=0.1)
    span = b.p_monopoly[0] - b.p_nash[0]
    assert g.size == 15
    np.testing.assert_allclose(g[0], b.p_nash[0] - 0.1 * span)
    np.testing.assert_allclose(g[-1], b.p_monopoly[0] + 0.1 * span)
    np.testing.assert_allclose(np.diff(g), np.diff(g)[0])


def test_grid_profits_layout(env):
    g = env.price_grid()
    pi = env.grid_profits(g)
    assert pi.shape == (15, 15, 2)
    np.testing.assert_allclose(pi[3, 7], env.profit(np.array([g[3], g[7]])))
    # symmetry: firm 0's profit at (j, k) equals firm 1's at (k, j)
    np.testing.assert_allclose(pi[..., 0], pi[..., 1].T)


def test_grid_nash_equilibria_baseline(env):
    g = env.price_grid()
    eqs = grid_nash_equilibria(env, g)
    # Discretization creates two symmetric pure equilibria bracketing p_N.
    assert eqs == [(1, 1), (2, 2)]
    p_n = env.nash_prices()[0]
    assert g[1] < p_n < g[2]


def test_grid_nash_equilibria_are_mutual_best_responses(env):
    g = env.price_grid()
    pi = env.grid_profits(g)
    for k0, k1 in grid_nash_equilibria(env, g):
        assert pi[k0, k1, 0] >= pi[:, k1, 0].max() - 1e-12
        assert pi[k0, k1, 1] >= pi[k0, :, 1].max() - 1e-12


def test_grid_monopoly_baseline(env):
    g = env.price_grid()
    assert grid_monopoly(env, g) == (13, 13)
    assert grid_monopoly(env, g, symmetric=True) == (13, 13)


def test_grid_benchmarks_close_to_continuous(env):
    g = env.price_grid()
    cb, gb = continuous_benchmarks(env), grid_benchmarks(env, g)
    step = g[1] - g[0]
    assert np.all(np.abs(gb.p_nash - cb.p_nash) < step)
    assert np.all(np.abs(gb.p_monopoly - cb.p_monopoly) < step)
    # Grid can't beat the continuous joint-profit maximum.
    assert gb.pi_monopoly.sum() <= cb.pi_monopoly.sum() + 1e-12


def test_grid_benchmarks_three_firms():
    game = LogitBertrand.calvano_baseline(n=3)
    g = game.price_grid()
    eqs = grid_nash_equilibria(game, g)
    assert len(eqs) >= 1
    assert all(len(e) == 3 for e in eqs)


# ----------------------------------------------------------------------
# Profit gain
# ----------------------------------------------------------------------
def test_profit_gain_endpoints(env):
    b = continuous_benchmarks(env)
    np.testing.assert_allclose(profit_gain(b.pi_nash, b.pi_nash, b.pi_monopoly), 0.0)
    np.testing.assert_allclose(profit_gain(b.pi_monopoly, b.pi_nash, b.pi_monopoly), 1.0)


def test_profit_gain_broadcasts(env):
    b = continuous_benchmarks(env)
    sessions = np.array([[0.25, 0.30], [0.22, 0.34]])  # (sessions, firms)
    d = profit_gain(sessions, b.pi_nash, b.pi_monopoly)
    assert d.shape == (2, 2)
    np.testing.assert_allclose(d, (sessions - b.pi_nash) / (b.pi_monopoly - b.pi_nash))


def test_profit_gain_rejects_bad_benchmarks():
    with pytest.raises(ValueError):
        profit_gain(0.3, 0.3, 0.2)
