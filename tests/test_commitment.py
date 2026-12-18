import numpy as np
import pytest

from src.commitment import (
    best_two_point, expected_profits, learner_best_response, pure_leadership,
    stackelberg_commitment,
)
from src.env.bertrand import LogitBertrand, grid_nash_equilibria


@pytest.fixture(scope="module")
def game():
    env = LogitBertrand.calvano_baseline()
    grid = env.price_grid()
    return env, grid, env.grid_profits(grid)


def test_learner_best_responds_to_commitment(game):
    _, _, P = game
    c = stackelberg_commitment(P, learner=0, margin=5e-4)
    expected = P[:, :, 0] @ c.dist
    assert np.argmax(expected) == c.learner_action
    others = np.delete(expected, c.learner_action)
    assert expected[c.learner_action] - others.max() >= 5e-4 * P.max() - 1e-12
    np.testing.assert_allclose(c.committer_profit, P[c.learner_action, :, 1] @ c.dist)
    np.testing.assert_allclose(c.dist.sum(), 1)


def test_commitment_value_ordering(game):
    env, grid, P = game
    nash_hi = P[grid_nash_equilibria(env, grid)[-1]][1]
    mixed = stackelberg_commitment(P).committer_profit
    pure = pure_leadership(P).committer_profit
    robust = stackelberg_commitment(P, margin=5e-4).committer_profit
    # Mixed commitment weakly beats pure commitment, which beats grid Nash
    # (playing the Nash price is itself a feasible commitment).
    assert mixed >= pure - 1e-12
    assert pure > nash_hi
    assert mixed >= robust - 1e-12


def test_both_firms_beat_nash_under_commitment(game):
    env, grid, P = game
    nash_hi = P[grid_nash_equilibria(env, grid)[-1]]
    c = stackelberg_commitment(P, margin=5e-4)
    assert c.committer_profit > nash_hi[1]
    assert c.learner_profit > nash_hi[0]


def test_two_point_mixture_attains_lp_value(game):
    _, _, P = game
    lp = stackelberg_commitment(P).committer_profit
    simple = best_two_point(P).committer_profit
    assert simple <= lp + 1e-12
    assert simple > lp - 1e-3 * P.max()


def test_large_margin_is_infeasible(game):
    _, _, P = game
    with pytest.raises(RuntimeError):
        stackelberg_commitment(P, margin=0.05)


def test_roles_are_symmetric(game):
    _, _, P = game
    c0 = stackelberg_commitment(P, learner=0)
    c1 = stackelberg_commitment(P, learner=1)
    np.testing.assert_allclose(c0.committer_profit, c1.committer_profit)
    np.testing.assert_allclose(c0.learner_profit, c1.learner_profit)
    assert c0.learner_action == c1.learner_action


def test_pessimistic_tie_break():
    # Learner indifferent between its two actions; committer prefers action 1.
    P = np.zeros((2, 2, 2))
    P[:, :, 0] = 1.0                 # learner always earns 1
    P[0, :, 1], P[1, :, 1] = 0.0, 5.0
    d = np.array([0.5, 0.5])
    assert learner_best_response(P, d, learner=0) == 0   # worst for the committer


def test_expected_profits(game):
    _, _, P = game
    d0, d1 = np.zeros(15), np.zeros(15)
    d0[3], d1[7] = 1.0, 1.0
    np.testing.assert_allclose(expected_profits(P, d0, d1), P[3, 7])
