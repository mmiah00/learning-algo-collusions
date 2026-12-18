import numpy as np
import pytest

from src.env.bertrand import LogitBertrand, continuous_benchmarks, grid_nash_equilibria
from src.equilibria import extreme_equilibrium, max_gain_frontier
from src.metrics import profit_gain


@pytest.fixture(scope="module")
def game():
    env = LogitBertrand.calvano_baseline()
    grid = env.price_grid()
    return env, grid, env.grid_profits(grid), continuous_benchmarks(env)


def deviation_gains(profits, dist):
    """Largest per-firm gain from a constant deviation (CCE) and the swap-regret gain (CE)."""
    scale = profits.max()
    U0, U1 = profits[:, :, 0] / scale, profits[:, :, 1] / scale
    v0, v1 = (dist * U0).sum(), (dist * U1).sum()
    cce = [max((dist.sum(0) * U0[d]).sum() for d in range(len(U0))) - v0,
           max((dist.sum(1) * U1[:, d]).sum() for d in range(len(U1))) - v1]
    ce0 = sum(max((dist[a] * (U0[d] - U0[a])).sum() for d in range(len(U0))) for a in range(len(U0)))
    ce1 = sum(max((dist[:, a] * (U1[:, d] - U1[:, a])).sum() for d in range(len(U1)))
              for a in range(len(U1)))
    return np.array(cce), np.array([ce0, ce1])


def test_most_collusive_cce_is_upper_grid_nash(game):
    env, grid, profits, cb = game
    upper = grid_nash_equilibria(env, grid)[-1]
    b = extreme_equilibrium(profits, "cce", maximize=True)
    assert b.distribution[upper] > 1 - 1e-6
    np.testing.assert_allclose(b.profits, profits[upper], atol=1e-9)


def test_least_collusive_cce_is_lower_grid_nash(game):
    env, grid, profits, _ = game
    lower = grid_nash_equilibria(env, grid)[0]
    b = extreme_equilibrium(profits, "cce", maximize=False)
    assert b.distribution[lower] > 1 - 1e-6


@pytest.mark.parametrize("kind", ["cce", "ce"])
@pytest.mark.parametrize("eps", [0.0, 0.01, 0.05])
def test_solution_satisfies_constraints(game, kind, eps):
    _, _, profits, _ = game
    b = extreme_equilibrium(profits, kind, eps=eps)
    cce_gain, ce_gain = deviation_gains(profits, b.distribution)
    assert np.all((cce_gain if kind == "cce" else ce_gain) <= eps + 1e-7)


def test_frontier_monotone_and_ce_inside_cce(game):
    _, _, profits, cb = game
    eps = [0.0, 0.005, 0.02, 0.05]
    cce = max_gain_frontier(profits, cb.pi_nash, cb.pi_monopoly, eps, "cce")
    ce = max_gain_frontier(profits, cb.pi_nash, cb.pi_monopoly, eps, "ce")
    assert np.all(np.diff(cce) >= -1e-9)
    assert np.all(ce <= cce + 1e-7)          # every eps-CE is an eps-CCE


def test_monopoly_requires_large_regret(game):
    _, grid, profits, cb = game
    # Full collusion is an eps-CCE only once eps covers the gain from undercutting.
    gain = max_gain_frontier(profits, cb.pi_nash, cb.pi_monopoly, [0.5], "cce")[0]
    assert gain > 0.99
