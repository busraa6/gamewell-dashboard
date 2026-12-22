import numpy as np
import pandas as pd
import pytest

from gamewell import stats
from gamewell.model import simulate


@pytest.fixture(scope="module")
def players():
    return simulate(200_000)


@pytest.mark.parametrize("strength", [0.5, 1])
def test_regression_recovers_the_assumed_effects(strength):
    table = stats.recover(simulate(200_000, strength), strength)
    error = (table["estimate"] - table["true"]).abs()
    assert (error <= np.maximum(0.03 * table["true"].abs(), 4 * table["std_error"])).all()


def test_gaming_acts_on_happiness_only_through_sleep_and_addiction(players):
    slope = stats.mediation(players)["slope"]
    assert slope.iloc[0] < -0.1 and abs(slope.iloc[3]) < 0.01


def test_density_matches_the_true_curve():
    x = np.random.default_rng(0).normal(4, 1, 50_000)
    grid, dens = stats.density(x, 0, 10)
    true = np.exp(-(grid - 4) ** 2 / 2) / np.sqrt(2 * np.pi)
    assert dens.sum() * (grid[1] - grid[0]) == pytest.approx(1)
    assert np.abs(dens - true).max() < 0.05 * true.max()


def test_flows_keep_every_player(players):
    happy = stats.level(players["happiness_score"])
    links = stats.flows({"Gender": players["gender"], "Addiction": stats.level(players["addiction_level"]),
                         "Happiness": happy}, happy)
    assert (links.groupby("from")["players"].sum() == len(players)).all()
    last = links[links["to"] == "Happiness"]
    assert (last["to_level"].astype(str) == last["outcome"].astype(str)).all()


def test_binned_matches_a_direct_calculation(players):
    t = stats.binned(players, "night_gaming_ratio", "work_productivity", np.linspace(0, 1, 11))
    part = players[(players["night_gaming_ratio"] > 0.4) & (players["night_gaming_ratio"] <= 0.5)]
    row = t[np.isclose(t["x"], 0.45)].iloc[0]
    assert row["median"] == pytest.approx(part["work_productivity"].median(), abs=1e-3)
    assert row["players"] == len(part) and t["players"].sum() == len(players)


def test_grids_count_every_player(players):
    _, _, counts = stats.grid_count(players, "daily_gaming_hours", "sleep_hours")
    assert counts.sum() == len(players)
    xe, ye = np.linspace(0, 16, 9), np.linspace(2, 12, 6)
    mean, count = stats.grid_mean(players, "daily_gaming_hours", "sleep_hours", "happiness_score", xe, ye)
    assert mean.shape == (5, 8) and np.isnan(mean[count < 30]).all()


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlation_matches_pandas(players, method):
    columns = ["sleep_hours", "stress_level", "happiness_score", "bmi"]
    ours = stats.correlation(players, columns, method).loc[columns, columns]
    theirs = players[columns].astype(float).corr(method)
    np.testing.assert_allclose(ours, theirs, atol=1e-6)
    top = stats.top_pairs(ours, 1).iloc[0]
    assert {top.a, top.b} == {"sleep_hours", "stress_level"}


def test_level_limits():
    assert list(stats.level(pd.Series([0, 4, 4.1, 6, 10]))) == ["Low", "Low", "Mid", "Mid", "High"]
