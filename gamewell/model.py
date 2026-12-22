"""The synthetic population: a structural model with every assumed effect written down once.

Roots are drawn from fixed distributions. Every other variable is a `Node`:

    value = base + strength * sum(coef * (feature - mean(feature))) + noise,   clipped to [low, high]

Features are centred, so `base` is the population average and stays the same when `strength` changes.
With strength 0 all variables are independent; with strength 1 the effects have the size listed here.
The same definitions drive the simulation, the diagram and the coefficient check in the app.
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

GENDERS = ["Female", "Male", "Other"]
AGE_GROUPS = ["13-17", "18-24", "25-34", "35-49", "50-59"]
INCOME_TIERS = ["Low", "Middle", "High"]
INCOME_RANGE = (5_000, 150_000)
_THIRD = (INCOME_RANGE[1] - INCOME_RANGE[0]) / 3
INCOME_CUTS = (INCOME_RANGE[0] + _THIRD, INCOME_RANGE[0] + 2 * _THIRD)


@dataclass(frozen=True)
class Term:
    parent: str                    # the variable the effect comes from
    coef: float
    feature: str | None = None     # name of the transformation, None for the plain variable
    fn: Callable[[pd.DataFrame], np.ndarray] | None = None

    @property
    def label(self) -> str:
        return self.feature or self.parent

    def values(self, df: pd.DataFrame) -> np.ndarray:
        x = self.fn(df) if self.fn else df[self.parent]
        return np.asarray(x, dtype=np.float64)


@dataclass(frozen=True)
class Node:
    name: str
    base: float
    terms: tuple[Term, ...]
    sd: float = 0.0                # additive normal noise
    gamma_shape: float = 0.0       # multiplicative gamma noise with mean 1, for skewed positive variables
    low: float = 0.0
    high: float = 10.0


def _supervision_gap(df):
    """Distance from average supervision; adults have none, so the effect applies to minors only."""
    return (df["parental_supervision"] - 5).fillna(0)


NODES = (
    Node("daily_gaming_hours", 4.0, (
        Term("gender", 0.8, "male", lambda d: d["gender"] == "Male"),
        Term("gender", -0.6, "female", lambda d: d["gender"] == "Female"),
    ), gamma_shape=3, high=16),
    Node("toxic_exposure", 0.35, (
        Term("multiplayer_ratio", 0.2),
        Term("parental_supervision", -0.04, "supervision (minors)", _supervision_gap),
    ), sd=0.1, high=1),
    Node("addiction_level", 4.0, (
        Term("daily_gaming_hours", 0.4),
        Term("age", 2.0, "age 13-17", lambda d: d["age"] < 18),
        Term("age", 1.2, "age 18-24", lambda d: d["age"].between(18, 24)),
        Term("age", 0.6, "age 25-34", lambda d: d["age"].between(25, 34)),
        Term("income", 1.5, "low income", lambda d: d["income"] < INCOME_CUTS[0]),
        Term("income", 0.8, "middle income", lambda d: d["income"].between(*INCOME_CUTS, inclusive="left")),
    ), sd=1.0),
    Node("sleep_hours", 7.0, (
        Term("daily_gaming_hours", -0.25),
        Term("night_gaming_ratio", -2.5),
        Term("caffeine_intake", -0.1),
    ), sd=0.8, low=2, high=12),
    Node("screen_time_total", 8.0, (Term("daily_gaming_hours", 1.0),), sd=1.2, high=20),
    Node("social_interaction_score", 5.8, (
        Term("multiplayer_ratio", 4.0),
        Term("gender", 0.8, "female", lambda d: d["gender"] == "Female"),
    ), sd=1.2),
    Node("loneliness_score", 4.8, (
        Term("multiplayer_ratio", -4.0),
        Term("toxic_exposure", 3.0),
        Term("gender", 0.6, "male", lambda d: d["gender"] == "Male"),
    ), sd=1.2),
    Node("stress_level", 4.8, (Term("addiction_level", 0.4), Term("sleep_hours", -0.5)), sd=1.0),
    Node("anxiety_score", 4.8, (
        Term("stress_level", 0.6),
        Term("toxic_exposure", 3.0),
        Term("caffeine_intake", 0.15),
    ), sd=1.0),
    Node("depression_score", 4.6, (
        Term("addiction_level", 0.4),
        Term("loneliness_score", 0.5),
        Term("exercise_hours", -0.15),
    ), sd=1.0),
    Node("aggression_score", 4.4, (
        Term("toxic_exposure", 3.0),
        Term("stress_level", 0.2),
        Term("multiplayer_ratio", 1.5, "mostly multiplayer", lambda d: d["multiplayer_ratio"] >= 0.5),
    ), sd=1.0),
    Node("happiness_score", 5.6, (
        Term("depression_score", -0.4),
        Term("stress_level", -0.3),
        Term("loneliness_score", -0.2),
        Term("exercise_hours", 0.1),
    ), sd=1.0),
    Node("microtransactions_spending", 260.0, (
        Term("addiction_level", 10.0, "exp(addiction / 2)", lambda d: np.exp(d["addiction_level"] / 2)),
        Term("income", 1.0, "income (thousands)", lambda d: d["income"] / 1000),
    ), gamma_shape=6, high=5000),
    Node("academic_performance", 70.0, (Term("night_gaming_ratio", -30.0), Term("sleep_hours", 1.5)), sd=6, high=100),
    Node("work_productivity", 70.0, (Term("night_gaming_ratio", -36.0), Term("sleep_hours", 1.5)), sd=6, high=100),
    Node("eye_strain_score", 5.0, (Term("screen_time_total", 0.3),), sd=1.2),
    Node("back_pain_score", 4.0, (
        Term("screen_time_total", 0.15),
        Term("exercise_hours", -0.2),
        Term("bmi", 0.08),
    ), sd=1.2),
)
NODE = {n.name: n for n in NODES}


def _roots(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = rng.integers(13, 60, n)
    supervision = np.where(age < 18, rng.integers(0, 11, n), np.nan)
    return pd.DataFrame({
        "age": age.astype(np.int16),
        "gender": pd.Categorical.from_codes(rng.choice(3, n, p=[0.48, 0.48, 0.04]), GENDERS),
        "income": rng.integers(*INCOME_RANGE, n).astype(np.float32),
        "multiplayer_ratio": rng.beta(2, 2, n).astype(np.float32),
        "night_gaming_ratio": rng.beta(2, 2, n).astype(np.float32),
        "violent_games_ratio": rng.beta(2, 3, n).astype(np.float32),
        "mobile_gaming_ratio": rng.beta(2, 2, n).astype(np.float32),
        "parental_supervision": supervision.astype(np.float32),
        "exercise_hours": rng.exponential(2, n).astype(np.float32),
        "caffeine_intake": rng.exponential(2, n).astype(np.float32),
        "bmi": rng.normal(24, 4, n).clip(14, 45).astype(np.float32),
    })


def simulate(n: int = 200_000, strength: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """Draw `n` synthetic players. The same seed gives the same noise at every strength."""
    if n < 1 or not 0 <= strength <= 1:
        raise ValueError("n must be positive and strength between 0 and 1")
    rng = np.random.default_rng(seed)
    df = _roots(n, rng)
    for node in NODES:
        value = np.full(n, node.base)
        for term in node.terms:
            x = term.values(df)
            value += strength * term.coef * (x - x.mean())
        if node.gamma_shape:
            value *= rng.gamma(node.gamma_shape, 1 / node.gamma_shape, n)
        else:
            value += rng.normal(0, node.sd, n)
        df[node.name] = value.clip(node.low, node.high).astype(np.float32)

    df["age_group"] = pd.cut(df["age"], [12, 17, 24, 34, 49, 59], labels=AGE_GROUPS)
    df["income_tier"] = pd.cut(df["income"], [0, *INCOME_CUTS, np.inf], labels=INCOME_TIERS, right=False)
    df["play_style"] = pd.Categorical.from_codes(
        (df["multiplayer_ratio"] >= 0.5).astype(int), ["Mostly solo", "Mostly multiplayer"])
    return df


def depth() -> dict[str, int]:
    """Longest path from a root to each variable: the column it gets in the diagram."""
    level: dict[str, int] = {}
    for node in NODES:
        for term in node.terms:
            level.setdefault(term.parent, 0)
        level[node.name] = 1 + max(level[t.parent] for t in node.terms)
    return level
