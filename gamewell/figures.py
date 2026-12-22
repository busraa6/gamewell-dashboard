"""Static Seaborn figures for reports: python -m gamewell.figures [output folder]"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

from .model import simulate
from .stats import level
from .theme import GENDER, LABELS, short

matplotlib.use("Agg")


def ridgeline(df: pd.DataFrame, out: Path):
    """Happiness by addiction band and gender, as overlapping small multiples."""
    d = df.assign(band=level(df["addiction_level"]).astype(str) + " addiction")
    d = d[d["gender"] != "Other"].sample(40_000, random_state=0)
    d["gender"] = d["gender"].cat.remove_unused_categories()
    grid = sns.displot(d, x="happiness_score", hue="gender", row="band", kind="kde", fill=True, alpha=0.45,
                       row_order=[f"{x} addiction" for x in ("Low", "Mid", "High")], common_norm=False,
                       palette={g: GENDER[g] for g in ("Female", "Male")}, height=1.7, aspect=4.4, clip=(0, 10))
    grid.set_titles("")
    grid.set_titles("{row_name}", loc="left", weight="bold")
    grid.set(xlabel="Happiness", ylabel="", yticks=[], xlim=(0, 10))
    grid.despine(left=True)
    grid.legend.set_title("")
    grid.savefig(out / "ridgeline.png", dpi=150)


def joint(df: pd.DataFrame, out: Path):
    """Gaming against sleep: hexagonal bins with the marginal distributions."""
    grid = sns.jointplot(df, x="daily_gaming_hours", y="sleep_hours", kind="hex", height=6, color="#257de0",
                         joint_kws=dict(cmap="Blues", gridsize=45, bins="log", mincnt=1, linewidths=0.1),
                         marginal_kws=dict(bins=60, color="#257de0"))
    grid.set_axis_labels(LABELS["daily_gaming_hours"], LABELS["sleep_hours"])
    grid.savefig(out / "joint.png", dpi=150)


def cluster(df: pd.DataFrame, out: Path):
    """Clustered correlation matrix with dendrograms."""
    columns = ["daily_gaming_hours", "addiction_level", "microtransactions_spending", "night_gaming_ratio",
               "multiplayer_ratio", "toxic_exposure", "sleep_hours", "exercise_hours", "stress_level",
               "anxiety_score", "depression_score", "loneliness_score", "aggression_score", "happiness_score",
               "work_productivity"]
    corr = df[columns].astype(float).corr().rename(index=short, columns=short)
    text = corr.map(lambda r: f"{r:.1f}" if abs(r) >= 0.1 else "")
    grid = sns.clustermap(corr, cmap=sns.diverging_palette(14, 250, s=85, l=50, as_cmap=True), vmin=-1, vmax=1,
                          annot=text, fmt="", annot_kws=dict(size=8), linewidths=1, figsize=(8.6, 8.6),
                          dendrogram_ratio=0.12, cbar_pos=(0.02, 0.9, 0.03, 0.09))
    grid.savefig(out / "clustermap.png", dpi=150)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans", rc={"axes.edgecolor": "#b8c0ca"})
    df = simulate()
    for draw in (ridgeline, joint, cluster):
        draw(df, out)


if __name__ == "__main__":
    main()
