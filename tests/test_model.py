import numpy as np
import pandas as pd
import pytest

from gamewell.model import NODES, depth, simulate


@pytest.fixture(scope="module")
def players():
    return simulate(60_000)


def test_same_seed_gives_the_same_players(players):
    pd.testing.assert_frame_equal(players, simulate(60_000))
    assert not players.equals(simulate(60_000, seed=1))


@pytest.mark.parametrize("node", NODES, ids=lambda n: n.name)
def test_values_stay_on_their_scale(players, node):
    x = players[node.name]
    assert x.notna().all() and x.min() >= node.low and x.max() <= node.high
    assert ((x == node.low) | (x == node.high)).mean() < 0.01       # clipping is rare


@pytest.mark.parametrize("strength", [0, 0.5, 1])
def test_population_average_does_not_depend_on_strength(strength):
    df = simulate(60_000, strength)
    for node in NODES:
        assert df[node.name].mean() == pytest.approx(node.base, rel=0.02)


def test_no_effects_means_no_correlations():
    corr = simulate(60_000, 0).select_dtypes("number").drop(columns="parental_supervision").corr().to_numpy()
    assert np.abs(corr[~np.eye(len(corr), dtype=bool)]).max() < 0.02


def test_only_minors_have_supervision(players):
    assert (players["parental_supervision"].notna() == (players["age"] < 18)).all()


def test_every_cause_is_defined_before_its_effect():
    level = depth()
    assert all(level[t.parent] < level[n.name] for n in NODES for t in n.terms)


@pytest.mark.parametrize("arguments", [(0,), (10, -0.1), (10, 1.1)])
def test_wrong_arguments(arguments):
    with pytest.raises(ValueError):
        simulate(*arguments)
