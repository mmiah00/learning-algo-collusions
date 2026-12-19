import numpy as np
import pytest

from src.agents.match import HEDGE, QLEARNING, run_match
from src.detection import (
    confusion, joint_from_actions, min_regret_for_gain, regret_batch, regret_from_joint,
    regret_frontier, roc_curve,
)
from src.env.bertrand import LogitBertrand, grid_nash_equilibria
from src.equilibria import extreme_equilibrium
from src.tournament import default_params

ENV = LogitBertrand.calvano_baseline()
GRID = ENV.price_grid()
P = ENV.grid_profits(GRID)
M = GRID.size


def test_regret_from_joint_matches_kernel():
    T, W = 20_000, 5_000
    types = np.array([QLEARNING, HEDGE])
    params = np.stack([default_params(QLEARNING, T, M), default_params(HEDGE, T, M)])
    params[0, 1] = 2e-4
    out = run_match(P, types, params, np.full((2, M), 1 / M), T, W, 10, 3, True)
    J = joint_from_actions(out[9][-W:], M)
    ext, swap = regret_from_joint(J, P, P.max())
    np.testing.assert_allclose(ext, out[6], atol=1e-12)
    np.testing.assert_allclose(swap, out[7], atol=1e-12)


def test_batch_matches_single_and_swap_dominates():
    rng = np.random.default_rng(0)
    J = rng.dirichlet(np.ones(M * M) * 0.3, size=20).reshape(20, M, M)
    ext, swap = regret_batch(J, P, 0.3)
    for k in range(20):
        e, s = regret_from_joint(J[k], P, 0.3)
        np.testing.assert_allclose(ext[k], e)
        np.testing.assert_allclose(swap[k], s)
    assert np.all(swap >= ext - 1e-12) and np.all(ext >= -1e-12)


def test_nash_has_zero_regret_and_monopoly_does_not():
    a, b = grid_nash_equilibria(ENV, GRID)[-1]
    J = np.zeros((M, M))
    J[a, b] = 1.0
    ext, swap = regret_from_joint(J, P)
    np.testing.assert_allclose(ext, 0, atol=1e-15)
    np.testing.assert_allclose(swap, 0, atol=1e-15)
    J = np.zeros((M, M))
    J[M - 2, M - 2] = 1.0           # both near monopoly: each would undercut
    ext, swap = regret_from_joint(J, P)
    gain0 = P[:, M - 2, 0].max() - P[M - 2, M - 2, 0]
    np.testing.assert_allclose(ext[0], gain0)
    np.testing.assert_allclose(swap[0], gain0)


def test_regret_is_shift_invariant():
    rng = np.random.default_rng(1)
    J = rng.dirichlet(np.ones(M * M)).reshape(M, M)
    e1, s1 = regret_from_joint(J, P)
    e2, s2 = regret_from_joint(J, P + 7.0)
    np.testing.assert_allclose(e1, e2, atol=1e-12)
    np.testing.assert_allclose(s1, s2, atol=1e-12)


def test_gain_never_exceeds_ce_frontier_at_measured_swap_regret():
    """The core guarantee behind the test: whatever the play, joint profit is
    at most the eps-CE maximum at eps = the larger measured swap regret."""
    rng = np.random.default_rng(2)
    total = lambda pi: pi  # noqa: E731
    for _ in range(25):
        J = rng.dirichlet(np.ones(M * M) * rng.uniform(0.05, 1)).reshape(M, M)
        _, swap = regret_from_joint(J, P)
        best = extreme_equilibrium(P, "ce", swap.max() + 1e-9, True, scale=1.0)
        assert (J[..., None] * P).sum() <= best.joint_profit + 1e-9
        frontier = regret_frontier(P, total, [swap.max() + 1e-9], "ce", 1.0)[0]
        assert frontier == pytest.approx(best.profits.mean())


def test_min_regret_for_gain():
    eps = np.array([0.0, 0.01, 0.02, 0.05])
    gains = np.array([0.1, 0.3, 0.5, 0.9])
    assert min_regret_for_gain(eps, gains, 0.05) == 0.0
    assert min_regret_for_gain(eps, gains, 0.4) == pytest.approx(0.015)
    assert np.isinf(min_regret_for_gain(eps, gains, 0.95))


def test_roc_curve_auc_matches_pairwise_probability():
    rng = np.random.default_rng(3)
    scores = np.round(rng.normal(size=300), 1)          # many ties
    labels = rng.random(300) < 0.4
    labels[scores > 1] = True
    fpr, tpr, thr, auc = roc_curve(scores, labels)
    pos, neg = scores[labels], scores[~labels]
    pairwise = ((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())
    assert auc == pytest.approx(pairwise)
    assert fpr[0] == tpr[0] == 0 and fpr[-1] == tpr[-1] == 1
    assert roc_curve([3, 2, 1, 0], [1, 1, 0, 0])[3] == 1.0
    assert roc_curve([3, 2, 1, 0], [0, 0, 1, 1])[3] == 0.0


def test_confusion():
    c = confusion([0.5, 0.0, 0.2, 0.01], [True, False, True, False], 0.1)
    assert c == {"tpr": 1.0, "fpr": 0.0, "n_pos": 2, "n_neg": 2}
