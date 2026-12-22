"""Statistics behind the charts. Everything is computed on all selected rows; only summaries reach the browser."""
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import squareform

from .model import NODES

LEVELS = ["Low", "Mid", "High"]


def level(score: pd.Series) -> pd.Series:
    """Bands of a 0-10 score with fixed limits, so they do not move with the filters."""
    return pd.cut(score, [0, 4, 6, 10], labels=LEVELS, include_lowest=True)


def density(x: np.ndarray, low: float, high: float, points: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian kernel density from a histogram: linear in the number of rows, reflected at the scale limits."""
    x = np.asarray(x, dtype=np.float64)
    counts, edges = np.histogram(x, bins=points, range=(low, high))
    step = edges[1] - edges[0]
    q25, q75 = np.percentile(x, [25, 75])
    spread = min(x.std(), (q75 - q25) / 1.34) or x.std() or step
    bandwidth = 0.9 * spread * len(x) ** -0.2
    smooth = gaussian_filter1d(counts.astype(float), max(bandwidth / step, 1.0), mode="reflect")
    return (edges[:-1] + edges[1:]) / 2, smooth / (smooth.sum() * step)


def summary(df: pd.DataFrame, value: str, by: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)[value]
    out = g.quantile([0.25, 0.5, 0.75]).unstack()
    out.columns = ["p25", "median", "p75"]
    out.insert(0, "mean", g.mean())
    out["std"] = g.std()
    out["players"] = g.size()
    return out


def binned(df: pd.DataFrame, x: str, y: str, bins, min_count: int = 50) -> pd.DataFrame:
    """Median and quartiles of y inside bins of x; bins with few players are dropped."""
    edges = np.linspace(df[x].min(), df[x].max(), bins + 1) if np.isscalar(bins) else np.asarray(bins)
    codes = pd.cut(df[x], edges, labels=False, include_lowest=True)
    g = df[y].groupby(codes)
    out = g.quantile([0.25, 0.5, 0.75]).unstack()
    if out.empty:
        return pd.DataFrame(columns=["x", "p25", "median", "p75", "players"])
    out.columns = ["p25", "median", "p75"]
    out["players"] = g.size()
    idx = out.index.astype(int)
    out.insert(0, "x", (edges[idx] + edges[idx + 1]) / 2)
    return out[out["players"] >= min_count].reset_index(drop=True)


def grid_count(df: pd.DataFrame, x: str, y: str, bins=(60, 45)):
    """Players per cell (rows are y)."""
    counts, xe, ye = np.histogram2d(df[x], df[y], bins=bins)
    return (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, counts.T


def grid_mean(df: pd.DataFrame, x: str, y: str, z: str, xe, ye, min_count: int = 30):
    """Mean of z per cell; cells with fewer than `min_count` players are empty."""
    count, _, _ = np.histogram2d(df[x], df[y], bins=(xe, ye))
    total, _, _ = np.histogram2d(df[x], df[y], bins=(xe, ye), weights=df[z])
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count >= min_count)
    return mean.T, count.T


def flows(stages: dict[str, pd.Series], outcome: pd.Series) -> pd.DataFrame:
    """Players on every link between neighbouring stages, split by the outcome band they end in."""
    names = list(stages)
    parts = []
    for a, b in pairwise(names):
        keys = [stages[a].rename("from_level"), stages[b].rename("to_level"), outcome.rename("outcome")]
        n = keys[0].groupby(keys, observed=True).size().rename("players").reset_index()
        n.insert(0, "from", a)
        n.insert(2, "to", b)
        parts.append(n)
    links = pd.concat(parts, ignore_index=True)
    return links[links["players"] > 0].reset_index(drop=True)


def correlation(df: pd.DataFrame, features: list[str], method: str = "pearson", cluster: bool = True) -> pd.DataFrame:
    """Correlation matrix, optionally ordered so that related variables sit next to each other."""
    data = df[features].rank() if method == "spearman" else df[features]
    corr = pd.DataFrame(np.corrcoef(data.to_numpy(np.float64), rowvar=False), features, features).fillna(0)
    if cluster and len(features) > 2:
        distance = (1 - corr.abs()).to_numpy(copy=True)
        np.fill_diagonal(distance, 0)
        order = leaves_list(linkage(squareform(distance, checks=False), "average", optimal_ordering=True))
        corr = corr.iloc[order, order]
    return corr


def top_pairs(corr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    i, j = np.triu_indices(len(corr), 1)
    pairs = pd.DataFrame({"a": corr.index[i], "b": corr.columns[j], "r": corr.to_numpy()[i, j]})
    return pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def ols(columns: list[np.ndarray], y) -> tuple[np.ndarray, np.ndarray]:
    """Slopes and standard errors of a linear regression with an intercept."""
    y = np.asarray(y, dtype=np.float64)
    x = np.column_stack(columns).astype(np.float64)
    x = x - x.mean(axis=0)
    gram = np.linalg.pinv(x.T @ x)
    beta = gram @ (x.T @ (y - y.mean()))
    resid = y - y.mean() - x @ beta
    dof = max(len(y) - x.shape[1] - 1, 1)
    return beta, np.sqrt(np.diag(gram) * (resid @ resid) / dof)


def recover(df: pd.DataFrame, strength: float = 1.0) -> pd.DataFrame:
    """Regress every variable on its causes and compare the slopes with the ones used to generate the data."""
    rows = []
    for node in NODES:
        columns = [t.values(df) for t in node.terms]
        keep = [k for k, c in enumerate(columns) if c.std() > 0]      # a filter can make a feature constant
        if not keep or len(df) < 100:
            continue
        beta, se = ols([columns[k] for k in keep], df[node.name])
        scale = float(df[node.name].std()) or 1.0
        for k, b, s in zip(keep, beta, se):
            unit = columns[k].std() / scale                           # effect in standard deviations
            true = strength * node.terms[k].coef
            rows.append((node.name, node.terms[k].parent, node.terms[k].label, true, b, s, true * unit, b * unit))
    return pd.DataFrame(rows, columns=["variable", "cause", "feature", "true", "estimate", "std_error",
                                       "true_std", "estimate_std"])


def mediation(df: pd.DataFrame) -> pd.DataFrame:
    """Slope of happiness on daily gaming hours while holding different variables fixed."""
    gender = [np.asarray(df["gender"] == g, float) for g in ("Male", "Female")]
    gender = [g for g in gender if g.std() > 0]
    steps = {
        "Gaming hours alone": [],
        "Sleep held fixed": ["sleep_hours"],
        "Addiction held fixed": ["addiction_level"],
        "Sleep and addiction held fixed": ["sleep_hours", "addiction_level"],
    }
    rows = []
    for name, controls in steps.items():
        beta, se = ols([df["daily_gaming_hours"], *gender, *(df[c] for c in controls)], df["happiness_score"])
        rows.append((name, beta[0], se[0]))
    return pd.DataFrame(rows, columns=["model", "slope", "std_error"])
