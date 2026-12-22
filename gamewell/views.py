"""The pages of the app. Every page answers one question and offers the numbers behind its charts."""
import numpy as np
import pandas as pd
import streamlit as st

from . import charts, stats
from . import theme as th
from .model import AGE_GROUPS, NODE, NODES
from .theme import label, short

SCORES = ["happiness_score", "depression_score", "anxiety_score", "stress_level", "loneliness_score",
          "aggression_score", "addiction_level", "social_interaction_score"]
GROUPS = {
    "Mental health": ["happiness_score", "depression_score", "anxiety_score", "stress_level", "loneliness_score",
                      "aggression_score"],
    "Gaming": ["daily_gaming_hours", "addiction_level", "multiplayer_ratio", "night_gaming_ratio",
               "violent_games_ratio", "mobile_gaming_ratio", "microtransactions_spending"],
    "Body": ["sleep_hours", "exercise_hours", "caffeine_intake", "bmi", "screen_time_total", "eye_strain_score",
             "back_pain_score"],
    "Social": ["social_interaction_score", "toxic_exposure"],
    "Performance": ["academic_performance", "work_productivity"],
    "Background": ["age", "income"],
}
NUMERIC = [c for group in GROUPS.values() for c in group]


def data() -> pd.DataFrame:
    return st.session_state["players"]


def show(fig, table: pd.DataFrame | None = None, name: str = "Numbers behind the chart"):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, theme=None)
    if table is not None:
        with st.expander(name):
            st.dataframe(table, width="stretch")


def header(title: str, question: str):
    st.title(title)
    st.markdown(question)
    st.caption("Synthetic data: the effects on this page are assumptions of the data model, "
               "not findings about real players.")


def score_range(name: str) -> tuple[float, float]:
    node = NODE[name]
    return (node.low, node.high)


def ridge_block(df, value: str, by: str, colours: dict):
    table = stats.summary(df, value, by)
    limits = score_range(value)
    curves = {g: stats.density(df.loc[df[by] == g, value], *limits) for g in table.index if table.at[g, "players"] > 1}
    show(charts.ridges(curves, table, colours, value), table.round(2))
    return table


def overview():
    df = data()
    header("Overview", "How do players move from gender to addiction, depression and happiness?")
    for col, (name, text) in zip(st.columns(5), {
        "daily_gaming_hours": "{:.1f} h", "sleep_hours": "{:.1f} h", "addiction_level": "{:.1f} / 10",
        "depression_score": "{:.1f} / 10", "happiness_score": "{:.1f} / 10",
    }.items()):
        titles = {"daily_gaming_hours": "Gaming per day", "sleep_hours": "Sleep per night"}
        col.metric(titles.get(name, short(name)), text.format(df[name].mean()), border=True)

    happiness = stats.level(df["happiness_score"])
    links = stats.flows({"Gender": df["gender"], "Addiction": stats.level(df["addiction_level"]),
                         "Depression": stats.level(df["depression_score"]), "Happiness": happiness}, happiness)
    low = happiness == "Low"
    addiction = stats.level(df["addiction_level"])
    risk = 100 * low.groupby(addiction, observed=True).mean()
    if {"Low", "High"} <= set(risk.index):
        st.markdown(f"**{risk['High']:.0f}%** of the players with high addiction end in the low happiness band, "
                    f"against **{risk['Low']:.0f}%** of those with low addiction.")
    show(charts.sankey(links, {"High": th.POSITIVE, "Mid": "#7d8da0", "Low": th.NEGATIVE}), links)
    st.caption("Bands: low 0 to 4, mid 4 to 6, high 6 to 10. Colour follows the happiness band a player ends in.")


def distributions():
    df = data()
    header("Distributions", "How are the scores spread inside each group of players?")
    a, b = st.columns(2)
    value = a.selectbox("Score", SCORES, format_func=label)
    by = b.selectbox("Group by", ["addiction band", "gender", "age_group", "income_tier", "play_style"],
                     format_func=label)
    if by == "addiction band":
        df = df.assign(**{by: pd.cut(df["addiction_level"], [0, 2.5, 5, 7.5, 10], include_lowest=True,
                                     labels=["0 - 2.5", "2.5 - 5", "5 - 7.5", "7.5 - 10"])})
    names = list(df[by].cat.categories)
    colours = {"gender": th.GENDER, "play_style": th.STYLE}.get(
        by, dict(zip(names, th.ORDINAL if len(names) == 5 else th.ORDINAL[1:])))
    ridge_block(df, value, by, colours)
    st.caption("Dot: median. Thick line: middle 50% of the players.")


def relationships():
    df = data()
    header("Relationships", "How do two variables move together across all selected players?")
    a, b = st.columns(2)
    x = a.selectbox("Horizontal axis", NUMERIC, NUMERIC.index("daily_gaming_hours"), format_func=label)
    y = b.selectbox("Vertical axis", NUMERIC, NUMERIC.index("sleep_hours"), format_func=label)
    if x == y:
        st.info("Choose two different variables.")
        return
    pair = df[[x, y]].astype("float64")
    pearson = pair.corr().iloc[0, 1]
    spearman = pair.rank().corr().iloc[0, 1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Pearson r", f"{pearson:.3f}", border=True)
    c2.metric("Spearman rank correlation", f"{spearman:.3f}", border=True)
    c3.metric("Players in the chart", f"{len(df):,}", border=True)
    trend = stats.binned(df, x, y, 24)
    show(charts.density(*stats.grid_count(df, x, y), trend, x, y), trend.round(2))
    st.caption("Brighter cells hold more players (square-root scale). Every selected player is counted; "
               "the browser receives only the 60 × 45 grid.")


def correlations():
    df = data()
    header("Correlations", "Which variables belong together?")
    a, b = st.columns([3, 1])
    groups = a.multiselect("Variable groups", list(GROUPS), ["Mental health", "Gaming", "Body"])
    method = b.segmented_control("Method", ["pearson", "spearman"], default="pearson", required=True,
                                 format_func=str.title)
    features = [c for g in groups for c in GROUPS[g] if df[c].std() > 0]
    if len(features) < 2:
        st.info("Choose at least one group of variables.")
        return
    corr = stats.correlation(df, features, method)
    show(charts.correlation(corr))
    st.caption("Ordered by hierarchical clustering on 1 - |r|. Values below 0.10 are not printed.")
    st.subheader("Strongest pairs")
    pairs = stats.top_pairs(corr)
    pairs["a"], pairs["b"] = pairs["a"].map(short), pairs["b"].map(short)
    st.dataframe(pairs.rename(columns={"a": "Variable", "b": "Variable ", "r": "Correlation"}).round(3),
                 hide_index=True, width="stretch")


def social():
    df = data()
    header("Social play", "Are multiplayer players less lonely, and what does toxic exposure do to that?")
    a, b = st.columns(2)
    with a:
        st.subheader("Loneliness")
        lonely = ridge_block(df, "loneliness_score", "play_style", th.STYLE)
    with b:
        st.subheader("Aggression")
        ridge_block(df, "aggression_score", "play_style", th.STYLE)
    if len(lonely) == 2:
        m = lonely["median"]
        st.markdown(f"Median loneliness is **{m['Mostly multiplayer']:.1f}** for mostly multiplayer players and "
                    f"**{m['Mostly solo']:.1f}** for mostly solo players.")
    st.subheader("Loneliness against toxic exposure")
    tables = {g: stats.binned(part, "toxic_exposure", "loneliness_score", np.linspace(0, 1, 13))
              for g, part in df.groupby("play_style", observed=True)}
    show(charts.trends(tables, th.STYLE, "toxic_exposure", "Loneliness"), pd.concat(tables).round(2))


def health():
    df = data()
    header("Sleep and health", "Does gaming lower happiness directly, or through sleep and addiction?")
    xe, ye = np.linspace(0, 14, 15), np.linspace(3, 11, 17)
    mean, count = stats.grid_mean(df, "daily_gaming_hours", "sleep_hours", "happiness_score", xe, ye)
    st.subheader("Mean happiness by gaming and sleep")
    if np.isfinite(mean).any():
        show(charts.mean_grid(xe, ye, mean, count, "daily_gaming_hours", "sleep_hours", "happiness_score"))
    st.caption("Cells with fewer than 30 players are left empty.")

    st.subheader("What remains of the gaming effect when other variables are held fixed")
    table = stats.mediation(df)
    show(charts.slopes(table, "Change in happiness per extra hour of gaming a day"), table.round(4))
    st.markdown(f"One more hour of gaming a day goes with **{th.signed(table.slope.iloc[0], 2)}** happiness points. Among "
                f"players with the same sleep and addiction level the difference is "
                f"**{th.signed(table.slope.iloc[-1], 2)}**: in this model gaming acts only through those two variables. "
                "Every regression also holds gender fixed.")


def demographics():
    df = data()
    header("Demographics", "Which groups have the highest scores?")
    a, b = st.columns(2)
    value = a.selectbox("Score", SCORES, SCORES.index("addiction_level"), format_func=label)
    by = b.segmented_control("Compare age groups by", ["income_tier", "gender"], default="income_tier", required=True,
                             format_func=label)
    g = df.groupby([by, "age_group"], observed=True)[value]
    mean, count = g.mean().unstack(), g.size().unstack().fillna(0).astype(int)
    if by == "income_tier":
        mean, count = mean.iloc[::-1], count.iloc[::-1]
    top, bottom = g.mean().idxmax(), g.mean().idxmin()
    show(charts.cohorts(mean, count, "age_group", by, value), stats.summary(
        df.assign(cohort=df[by].astype(str) + ", " + df["age_group"].astype(str)), value, "cohort").round(2))
    st.markdown(f"Highest mean {short(value).lower()}: **{g.mean().max():.1f}** ({label(by).lower()} {top[0].lower()}, "
                f"age {top[1]}). Lowest: **{g.mean().min():.1f}** ({label(by).lower()} {bottom[0].lower()}, "
                f"age {bottom[1]}).")


def spending():
    df = data()
    header("Spending", "How does monthly in-game spending grow with the addiction level?")
    levels = np.arange(0, 11)
    tables = {}
    for q, name in ((0.5, "Median player"), (0.9, "90th percentile")):
        codes = pd.cut(df["addiction_level"], levels, labels=False, include_lowest=True)
        s = df["microtransactions_spending"].groupby(codes).agg([lambda v, q=q: v.quantile(q), "size"])
        s.columns = ["median", "players"]
        s = s[s["players"] >= 50]
        tables[name] = pd.DataFrame({"x": s.index + 0.5, "p25": s["median"], "median": s["median"],
                                     "p75": s["median"], "players": s["players"]})
    colours = dict(zip(tables, th.CATEGORY))
    fig = charts.trends(tables, colours, "addiction_level", label("microtransactions_spending"), 460)
    show(fig, pd.concat(tables)[["x", "median", "players"]].rename(columns={"median": "spending"}).round(1))

    order = np.sort(df["microtransactions_spending"].to_numpy(np.float64))[::-1]
    share = 100 * order[:max(len(order) // 10, 1)].sum() / order.sum()
    a, b, c = st.columns(3)
    a.metric("Median spending", f"{np.median(order):,.0f}", border=True)
    b.metric("Mean spending", f"{order.mean():,.0f}", border=True)
    c.metric("Share paid by the top 10%", f"{share:.0f}%", border=True)
    st.caption("The model makes spending grow with exp(addiction / 2) and, more weakly, with income.")


def performance():
    df = data()
    header("Night gaming", "How do academic performance and work productivity change with playing at night?")
    names = {"academic_performance": "Academic performance", "work_productivity": "Work productivity"}
    tables = {n: stats.binned(df, "night_gaming_ratio", c, np.linspace(0, 1, 11)) for c, n in names.items()}
    show(charts.trends(tables, dict(zip(tables, th.CATEGORY)), "night_gaming_ratio", "Score (0 to 100)", 480),
         pd.concat(tables).round(2))
    quarter = pd.cut(df["night_gaming_ratio"], [0, 0.25, 0.75, 1], labels=["low", "mid", "high"], include_lowest=True)
    m = df.groupby(quarter, observed=True)[list(names)].mean()
    if {"low", "high"} <= set(m.index):
        d = m.loc["low"] - m.loc["high"]
        st.markdown(f"Players who play less than a quarter of their time at night score "
                    f"**{d.iloc[0]:.0f}** points higher in academic performance and **{d.iloc[1]:.0f}** points higher "
                    "in work productivity than players above three quarters.")


def minors():
    df = data()
    header("Players under 18", "Does parental supervision lower toxic exposure, and does that reach aggression?")
    young = df[df["age"] < 18]
    if len(young) < 200:
        st.info("The current filters leave fewer than 200 players under 18.")
        return
    young = young.assign(supervision=pd.cut(young["parental_supervision"], [-1, 3, 6, 10],
                                            labels=["Low (0-3)", "Medium (4-6)", "High (7-10)"]))
    colours = dict(zip(young["supervision"].cat.categories, th.ORDINAL[1:4]))
    a, b = st.columns(2)
    with a:
        st.subheader("Toxic exposure")
        exposure = ridge_block(young, "toxic_exposure", "supervision", colours)
    with b:
        st.subheader("Aggression")
        aggression = ridge_block(young, "aggression_score", "supervision", colours)
    if len(exposure) == 3:
        st.markdown(f"From low to high supervision, median toxic exposure moves from "
                    f"**{exposure['median'].iloc[0]:.2f}** to **{exposure['median'].iloc[2]:.2f}** and median aggression "
                    f"from **{aggression['median'].iloc[0]:.1f}** to **{aggression['median'].iloc[2]:.1f}**. "
                    "Supervision has no direct effect on aggression in the model; it works through exposure.")
    st.caption(f"{len(young):,} players aged {AGE_GROUPS[0].replace('-', ' to ')}.")


def data_model():
    df = data()
    header("Data model", "Which effects were assumed, and can they be found again in the data?")
    strength = st.session_state["strength"]
    effects = stats.recover(df, strength)
    names = [n.name for n in NODES]
    focus = st.selectbox("Highlight a variable", [None, *names], names.index("happiness_score") + 1,
                         format_func=lambda n: "All variables" if n is None else short(n))
    show(charts.diagram(effects, focus))
    st.caption("Causes stand to the left of their effects. Width: size of the direct effect in standard deviations. "
               "With a variable highlighted, only the paths into and out of it are coloured.")

    st.subheader("Coefficients recovered from the data")
    st.markdown("Each variable is regressed on its direct causes. Points on the diagonal mean that the regression "
                "returns the coefficient used to generate the data.")
    table = effects[["variable", "feature", "true", "estimate", "std_error"]].copy()
    table["variable"], table["feature"] = table["variable"].map(short), table["feature"].map(short)
    show(charts.recovery(effects), table.round(3), "All coefficients")


SECTIONS = {
    "Explore": [("Overview", overview, ":material/account_tree:"),
                ("Distributions", distributions, ":material/area_chart:"),
                ("Relationships", relationships, ":material/grain:"),
                ("Correlations", correlations, ":material/grid_on:")],
    "Questions": [("Social play", social, ":material/groups:"),
                  ("Sleep and health", health, ":material/bedtime:"),
                  ("Demographics", demographics, ":material/diversity_3:"),
                  ("Spending", spending, ":material/payments:"),
                  ("Night gaming", performance, ":material/dark_mode:"),
                  ("Players under 18", minors, ":material/shield_person:")],
    "Method": [("Data model", data_model, ":material/schema:")],
}
