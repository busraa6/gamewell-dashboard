"""Plotly figures. Each function takes the summaries from `stats` and never the raw rows."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import theme as th
from .model import NODE, depth
from .theme import label, layout, rgba, short


def sankey(links: pd.DataFrame, colours: dict[str, str]) -> go.Figure:
    """Parallel sets: every link is split by the outcome band the players end in."""
    stages = list(dict.fromkeys([*links["from"], *links["to"]]))
    order = {"Female": 0, "Male": 1, "Other": 2, "High": 0, "Mid": 1, "Low": 2}
    nodes = sorted({*zip(links["from"], links["from_level"]), *zip(links["to"], links["to_level"])},
                   key=lambda k: (stages.index(k[0]), order[k[1]]))
    index = {k: i for i, k in enumerate(nodes)}
    total = links.loc[links["from"] == stages[0], "players"].sum()
    fig = go.Figure(go.Sankey(
        arrangement="fixed", textfont=dict(color=th.INK, size=14, shadow="none"),
        node=dict(
            label=[k[1] if k[0] == stages[0] else f"{k[1]} {k[0].lower()}" for k in nodes],
            x=[0.001 + 0.998 * stages.index(k[0]) / (len(stages) - 1) for k in nodes],
            y=_stack(links, nodes, stages), color="#c3cfdc", pad=18, thickness=12, line_width=0,
            hovertemplate="%{label}: %{value:,} players<extra></extra>"),
        link=dict(
            source=[index[k] for k in zip(links["from"], links["from_level"])],
            target=[index[k] for k in zip(links["to"], links["to_level"])],
            value=links["players"], color=[rgba(colours[o], 0.55) for o in links["outcome"]],
            customdata=np.stack([links["outcome"].astype(str), 100 * links["players"] / total], axis=1),
            hovertemplate="%{source.label} → %{target.label}<br>ending in %{customdata[0]} happiness: "
                          "%{value:,} players (%{customdata[1]:.1f}%)<extra></extra>")))
    for name, colour in colours.items():                       # a Sankey has no legend of its own
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{name} happiness",
                                 marker=dict(size=11, symbol="square", color=colour)))
    layout(fig, 540, legend=True)
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", font=dict(size=13, color=th.INK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _stack(links, nodes, stages):
    """Vertical centre of every node when each stage is stacked in a fixed order."""
    size = {}
    for level_name, stage in (("from_level", "from"), ("to_level", "to")):
        for key, n in links.groupby([stage, level_name], observed=True)["players"].sum().items():
            size[key] = max(size.get(key, 0), n)
    y = []
    for stage in stages:
        members = [k for k in nodes if k[0] == stage]
        total, top = sum(size[k] for k in members), 0.0
        gap = 0.04
        room = 1 - gap * (len(members) - 1)
        for k in members:
            share = room * size[k] / total
            y.append(min(max(top + share / 2, 0.001), 0.999))
            top += share + gap
    return y


def ridges(curves: dict[str, tuple], table: pd.DataFrame, colours: dict[str, str], x: str) -> go.Figure:
    """One density per group with the median and the middle 50% of the players."""
    fig = go.Figure()
    peak = max(d.max() for _, d in curves.values())
    names = list(curves)
    for i, name in enumerate(reversed(names)):
        grid, dens = curves[name]
        row, colour = table.loc[name], colours[name]
        height = 0.82 * dens / peak
        fig.add_trace(go.Scatter(
            x=np.r_[grid, grid[::-1]], y=np.r_[i + height, np.full(len(grid), i)], fill="toself",
            mode="lines", line=dict(color=colour, width=1.5), fillcolor=rgba(colour, 0.4), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[row.p25, row.p75], y=[i, i], mode="lines", hoverinfo="skip",
                                 line=dict(color=th.INK, width=5)))
        fig.add_trace(go.Scatter(
            x=[row["median"]], y=[i], mode="markers+text", text=f"{row['median']:.2f}", textposition="bottom center",
            textfont_color=th.INK, marker=dict(size=12, color=th.INK, line=dict(color=th.PANEL, width=2)),
            hovertemplate=f"<b>{name}</b><br>median {row['median']:.2f}, mean {row['mean']:.2f}<br>"
                          f"middle 50%: {row.p25:.2f} to {row.p75:.2f}<br>{int(row.players):,} players<extra></extra>"))
    layout(fig, 90 + 105 * len(names), label(x))
    fig.update_yaxes(tickvals=list(range(len(names))), ticktext=names[::-1], range=[-0.3, len(names) - 0.05],
                     showgrid=False, tickfont=dict(color=th.INK, size=13))
    return fig


def density(xc, yc, counts, trend: pd.DataFrame, x: str, y: str) -> go.Figure:
    """Players per cell on a square-root colour scale, with the median of y along x."""
    share = 100 * counts / counts.sum()
    fig = go.Figure(go.Heatmap(
        x=xc, y=yc, z=np.sqrt(share), customdata=counts, colorscale=th.SEQUENTIAL, showscale=False,
        hovertemplate=f"{short(x)} %{{x:.2f}}<br>{short(y)} %{{y:.2f}}<br>%{{customdata:,.0f}} players<extra></extra>"))
    for column, dash in (("p25", "dot"), ("p75", "dot"), ("median", "solid")):
        fig.add_trace(go.Scatter(
            x=trend["x"], y=trend[column], mode="lines", name={"median": "Median"}.get(column, "Middle 50%"),
            showlegend=column != "p75", line=dict(color="#ffb454", width=3 if dash == "solid" else 1.5, dash=dash),
            hovertemplate=f"{column} %{{y:.2f}}<extra></extra>"))
    return layout(fig, 500, label(x), label(y), legend=True)


def trends(tables: dict[str, pd.DataFrame], colours: dict[str, str], x: str, y: str, height: int = 420) -> go.Figure:
    """Median lines with a band for the middle 50%."""
    fig = go.Figure()
    for name, t in tables.items():
        fig.add_trace(go.Scatter(x=np.r_[t["x"], t["x"][::-1]], y=np.r_[t["p75"], t["p25"][::-1]], fill="toself",
                                 line_width=0, fillcolor=rgba(colours[name], 0.16), hoverinfo="skip",
                                 showlegend=False))
    for name, t in tables.items():
        fig.add_trace(go.Scatter(
            x=t["x"], y=t["median"], name=name, mode="lines+markers", line=dict(color=colours[name], width=2.5),
            marker_size=7, customdata=t[["p25", "p75", "players"]],
            hovertemplate=f"<b>{name}</b> at %{{x:.2f}}<br>median %{{y:.2f}} (%{{customdata[0]:.2f}} to "
                          "%{customdata[1]:.2f})<br>%{customdata[2]:,} players<extra></extra>"))
    return layout(fig, height, label(x), y, legend=len(tables) > 1)


def correlation(corr: pd.DataFrame) -> go.Figure:
    names = [short(c) for c in corr.columns]
    z = corr.to_numpy()
    fig = go.Figure(go.Heatmap(
        x=names, y=names, z=z, zmin=-1, zmax=1, colorscale=th.DIVERGING, xgap=1, ygap=1,
        text=np.where(np.abs(z) >= 0.1, np.char.mod("%.2f", z), "") if len(z) <= 22 else None,
        texttemplate="%{text}" if len(z) <= 22 else None, textfont_color=th.INK,   # default size: hidden when it does not fit
        colorbar=dict(title="r", thickness=10, outlinewidth=0, tickvals=[-1, -0.5, 0, 0.5, 1]),
        hovertemplate="%{y} and %{x}<br>r = %{z:.3f}<extra></extra>"))
    layout(fig, max(420, 150 + 27 * len(z)))
    fig.update_xaxes(showgrid=False, tickangle=-45)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def _limits(score: str) -> tuple[float, float]:
    """Fixed colour limits around the population average, so weak differences also look weak."""
    return NODE[score].base - 2, NODE[score].base + 2


def mean_grid(xe, ye, mean, count, x: str, y: str, z: str) -> go.Figure:
    low, high = _limits(z)
    fig = go.Figure(go.Heatmap(
        x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, z=mean, customdata=count, colorscale=th.MEAN_SCALE,
        zmin=low, zmax=high, xgap=1, ygap=1, hoverongaps=False,
        colorbar=dict(title=f"Mean {short(z).lower()}", thickness=10, outlinewidth=0),
        hovertemplate=f"{short(x)} %{{x:.2f}}<br>{short(y)} %{{y:.2f}}<br>mean {short(z).lower()} %{{z:.2f}}<br>"
                      "%{customdata:,} players<extra></extra>"))
    layout(fig, 470, label(x), label(y))
    return fig


def cohorts(mean: pd.DataFrame, count: pd.DataFrame, x: str, y: str, z: str) -> go.Figure:
    values = mean.to_numpy(float)
    low, high = _limits(z)
    fig = go.Figure(go.Heatmap(
        x=[str(c) for c in mean.columns], y=[str(i) for i in mean.index], z=values, customdata=count,
        colorscale=th.MEAN_SCALE, zmin=low, zmax=high, xgap=3, ygap=3, showscale=False, hoverongaps=False,
        hovertemplate=f"%{{y}}, %{{x}}<br>mean {short(z).lower()} %{{z:.2f}}<br>%{{customdata:,}} players"
                      "<extra></extra>"))
    for i, row in enumerate(mean.index):
        for j, column in enumerate(mean.columns):
            v = values[i, j]
            if np.isfinite(v):
                dark = v > low + 0.65 * (high - low)
                fig.add_annotation(x=str(column), y=str(row), showarrow=False,
                                   text=f"<b>{v:.1f}</b><br><span style='font-size:11px'>n={count.iloc[i, j]:,}</span>",
                                   font=dict(size=17, color="#0b1119" if dark else "#ffffff"))
    layout(fig, 130 + 85 * len(mean), label(x), label(y))
    fig.update_xaxes(showgrid=False, type="category")
    fig.update_yaxes(showgrid=False, type="category", autorange="reversed")
    return fig


def slopes(table: pd.DataFrame, x: str) -> go.Figure:
    """Dot plot of regression slopes with 95% intervals."""
    fig = go.Figure(go.Scatter(
        x=table["slope"], y=table["model"], mode="markers+text", text=[th.signed(v, 3) for v in table["slope"]],
        textposition="top center", textfont=dict(color=th.INK), marker=dict(size=13, color=th.CATEGORY[0]),
        error_x=dict(array=1.96 * table["std_error"], color=th.INK, thickness=1.5),
        hovertemplate="%{y}<br>slope %{x:.4f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=th.MUTED, width=1))
    layout(fig, 330, x)
    fig.update_yaxes(range=[len(table) - 0.5, -0.7], showgrid=False, tickfont=dict(color=th.INK))
    fig.update_xaxes(rangemode="tozero")
    return fig


def recovery(table: pd.DataFrame) -> go.Figure:
    """Assumed effect against the one estimated from the rows, both in standard deviations."""
    span = 1.08 * max(table[["true_std", "estimate_std"]].abs().max().max(), 0.05)
    fig = go.Figure(go.Scatter(x=[-span, span], y=[-span, span], mode="lines", hoverinfo="skip",
                               line=dict(color=th.MUTED, width=1)))
    fig.add_trace(go.Scatter(
        x=table["true_std"], y=table["estimate_std"], mode="markers",
        marker=dict(size=10, color=th.CATEGORY[0], line=dict(color=th.PANEL, width=1)),
        customdata=np.stack([table["feature"].map(label), table["variable"].map(short), table["true"],
                             table["estimate"], table["std_error"]], axis=1),
        hovertemplate="<b>%{customdata[0]} → %{customdata[1]}</b><br>assumed %{customdata[2]:.3f}<br>"
                      "estimated %{customdata[3]:.3f} ± %{customdata[4]:.3f}<extra></extra>"))
    return layout(fig, 440, "Assumed effect (standard deviations)", "Estimated effect")


EDGE = {"Raises": th.POSITIVE, "Lowers": th.NEGATIVE, "Differs by group": "#9fb0c3"}


def diagram(effects: pd.DataFrame, focus: str | None = None) -> go.Figure:
    """The causal diagram. Causes stand left of their effects; line width is the size of the effect."""
    level = depth()
    edges = effects.groupby(["cause", "variable"], sort=False)["true_std"].agg(
        [lambda s: s.loc[s.abs().idxmax()], "size"]).reset_index()
    edges.columns = ["cause", "variable", "effect", "terms"]
    by_group = {(a, b) for a, b, n in zip(edges["cause"], edges["variable"], edges["terms"])
                if a == "gender" or n > 1}                     # no single sign: the effect depends on the group
    layers = [[n for n in level if level[n] == k] for k in range(max(level.values()) + 1)]
    links = list(zip(edges["cause"], edges["variable"]))
    pos = _positions(layers, links)
    active = _connected(links, focus) if focus else set(links)

    fig = go.Figure()
    for (a, b), effect in sorted(zip(links, edges["effect"]), key=lambda e: e[0] in active):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        t = np.linspace(0, 1, 24)
        ease = 3 * t ** 2 - 2 * t ** 3
        on = (a, b) in active
        kind = "Differs by group" if (a, b) in by_group else "Raises" if effect > 0 else "Lowers"
        colour = EDGE[kind] if on else "#1c2735"
        fig.add_trace(go.Scatter(x=x0 + (x1 - x0) * t, y=y0 + (y1 - y0) * ease, mode="lines", hoverinfo="skip",
                                 line=dict(color=colour, width=1 + 7 * abs(effect) if on else 1),
                                 opacity=0.8 if on else 1))
        if on:                                                 # invisible points that carry the tooltip
            fig.add_trace(go.Scatter(
                x=(x0 + (x1 - x0) * t)[6:20:3], y=(y0 + (y1 - y0) * ease)[6:20:3], mode="markers",
                marker=dict(size=14, color="rgba(0,0,0,0)"),
                hovertemplate=f"<b>{short(a)} → {short(b)}</b><br>{kind.lower()}, "
                              f"{abs(effect):.2f} standard deviations<extra></extra>"))
    lit = {n for e in active for n in e} | {focus}
    fig.add_trace(go.Scatter(
        x=[p[0] for p in pos.values()], y=[p[1] for p in pos.values()], mode="markers+text",
        text=[short(n) for n in pos], textposition="top center", hoverinfo="skip", cliponaxis=False,
        textfont=dict(size=12.5, color=[th.INK if n in lit else th.NEUTRAL for n in pos]),
        marker=dict(size=[17 if n == focus else 11 for n in pos], line=dict(color=th.PANEL, width=2),
                    color=[th.ACCENT if n == focus else "#c3cfdc" if n in lit else th.NEUTRAL for n in pos])))
    for name, colour in EDGE.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, showlegend=True,
                                 line=dict(color=colour, width=4)))
    fig.for_each_trace(lambda t: t.update(showlegend=False) if t.name not in EDGE else None)
    layout(fig, 640, legend=True)
    fig.update_xaxes(visible=False, range=[-0.35, len(layers) - 0.65])
    fig.update_yaxes(visible=False, range=[-0.05, 1.08])
    return fig


def _positions(layers, links):
    """Order each layer by the average position of its neighbours to reduce crossings."""
    y = {n: (i + 0.5) / len(layer) for layer in layers for i, n in enumerate(layer)}
    for _ in range(30):
        for layer in layers:
            def centre(n):
                near = [y[a] for a, b in links if b == n] + [y[b] for a, b in links if a == n]
                return sum(near) / len(near) if near else y[n]
            for i, n in enumerate(sorted(layer, key=centre)):
                y[n] = (i + 0.5) / len(layer)
    return {n: (k, y[n]) for k, layer in enumerate(layers) for n in layer}


def _connected(links, focus):
    """Edges on a path that leads into or out of the chosen variable."""
    active = set()
    for source, target in ((0, 1), (1, 0)):
        frontier, seen = {focus}, set()
        while frontier:
            step = {e for e in links if e[source] in frontier}
            active |= step
            seen |= frontier
            frontier = {e[target] for e in step} - seen
    return active
