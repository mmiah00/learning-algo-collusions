import numpy as np
import pytest

from src.env.bertrand import LogitBertrand
from src.tournament import Tournament, best_responses, meta_game_equilibria, run_tournament


def test_meta_game_prisoners_dilemma():
    # "Collude" vs "compete": competing strictly dominates.
    G = np.array([[3.0, 0.0], [5.0, 1.0]])
    eqs = meta_game_equilibria(G)
    assert len(eqs) == 1
    np.testing.assert_allclose(eqs[0][0], [0, 1])
    np.testing.assert_array_equal(best_responses(G), [1, 1])


def test_meta_game_coordination_has_three_equilibria():
    G = np.array([[2.0, 0.0], [0.0, 1.0]])
    eqs = meta_game_equilibria(G)
    assert len(eqs) == 3   # two pure, one mixed


def test_cells_assign_each_firm_to_its_algorithm():
    class R:  # minimal stand-in for MatchResults
        gain_window = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    t = Tournament(algorithms=["A", "B"], results=R(), pair=np.array([[0, 1], [0, 1], [1, 1]]),
                   n_sessions=1)
    G = t._cells(R.gain_window)
    np.testing.assert_allclose(G[0, 1], 0.2)            # A's gain vs B: firm 0 in sessions 0, 1
    np.testing.assert_allclose(G[1, 0], 0.3)            # B's gain vs A: firm 1 in sessions 0, 1
    np.testing.assert_allclose(G[1, 1], 0.55)           # self-play: both firms
    assert np.isnan(G[0, 0])                            # never played


@pytest.mark.parametrize("seed", [0])
def test_small_tournament_runs(seed):
    env = LogitBertrand.calvano_baseline()
    t = run_tournament(env, ["Hedge", "Exp3", "Swap-regret"], n_sessions=2, T=5_000,
                       window=500, seed=seed, n_blocks=10)
    G = t.gain_matrix()
    assert G.shape == (3, 3) and np.isfinite(G).all()
    J = t.joint_gain_matrix()
    np.testing.assert_allclose(J, J.T)
    assert t.results.price_blocks.shape == (12, 10, 2)
    assert np.all(t.regret_matrix("swap") >= t.regret_matrix("ext") - 1e-12)


def test_run_batch_shuffle_preserves_session_results():
    from src.agents.match import run_match
    from src.tournament import CODES, default_params, run_batch
    env = LogitBertrand.calvano_baseline()
    profits = env.grid_profits(env.price_grid())
    T = 3_000
    names = [("Hedge", "Exp3"), ("Swap-regret", "FTPL"), ("Exp3", "Exp3"), ("Hedge", "FTPL")]
    types = np.array([[CODES[a], CODES[b]] for a, b in names])
    params = np.array([[default_params(c, T, 15) for c in row] for row in types])
    res = run_batch(env, types, params, T, 300, seed=9, n_blocks=10)
    seeds = np.random.default_rng(9).integers(0, 2**31 - 1, size=len(types))
    for i in range(len(types)):
        out = run_match(profits, types[i], params[i], np.full((2, 15), 1 / 15), T, 300, 10,
                        seeds[i], False)
        np.testing.assert_array_equal(res.ext_full[i], out[4])
        np.testing.assert_array_equal(res.freq_window[i], out[3])
