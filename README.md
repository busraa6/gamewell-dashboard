# GameWell

An interactive dashboard on gaming habits and well-being, built with Streamlit and Plotly. Eleven pages show how
gaming time, sleep, addiction, social play and spending relate to mental health scores, for any selection of up
to 500,000 players.

- Course project of YZV 475E Data Visualization, Istanbul Technical University (spring 2026), with Ahsen Beyza
  Özkul; this version dates from December 2026.
- **Data: synthetic.** The app generates its own population from a causal model written in
  [gamewell/model.py](gamewell/model.py). The patterns in the charts are assumptions of that model, **not
  findings about real players**. The variables follow the
  [Gaming and Mental Health](https://www.kaggle.com/datasets/sharmajicoder/gaming-and-mental-health) dataset on
  Kaggle, which is synthetic too; none of its rows are used here.

![Overview page: flow of players from gender to addiction, depression and happiness](docs/overview.png)

## Visualization techniques

| Technique | Where it is used |
|---|---|
| Sankey diagram (parallel sets) | Gender → addiction → depression → happiness, every link split by the happiness band the players end in |
| Ridgeline plots | Score distributions by group, from a kernel density with median and middle 50% |
| 2D density with a trend | Any two variables, with the median and quartiles along the horizontal axis |
| Clustered correlation heatmap | Pearson or Spearman, ordered by hierarchical clustering |
| Heatmaps of group means | Happiness by gaming and sleep; scores by age and income or gender |
| Trend lines with quartile bands | Loneliness by toxic exposure, performance by night gaming |
| Coefficient plot | Regression slopes with 95% intervals: what is left of an effect when other variables are held fixed |
| Causal diagram | 26 variables in layers; choosing one highlights the paths into and out of it |
| Static figures in Seaborn | `displot`, `jointplot` and `clustermap` for reports |
| Overplotting and speed | Charts are computed on all selected rows in NumPy and pandas and only the summaries reach the browser: at most 70 kB per chart for 200,000 players |
| Colour | Palette checked for colour-vision deficiency and contrast on the dark background; fixed colour limits, so weak differences look weak |
| Tests | 93 pytest tests, including every page run headlessly under five filter settings; GitHub Actions on Python 3.11 and 3.13 |

## The data model

![Causal diagram with the paths that lead to happiness](docs/data_model.png)

Eleven variables, such as age, gender, income and the share of multiplayer games, are drawn from fixed
distributions. The other 17 are linear in their causes, plus random noise:

```text
value = base + strength * sum(coefficient * (cause - mean(cause))) + noise
```

Causes are centred, so `base` is the population average whatever the strength. A cause can also be a step or a
curve, for example an age group or `exp(addiction / 2)` for spending. All 44 coefficients stand in one list,
which drives the simulation, the diagram and the check below.

**Effect strength.** A slider scales every assumed effect. At 0% all variables are independent and the patterns
disappear, which shows what each chart looks like when there is nothing to find:

![Happiness by addiction band while the effect strength moves between 100% and 0%](docs/effect_strength.gif)

**Coefficient check.** The Data model page regresses each variable on its direct causes and compares the slopes
with the coefficients used to generate the data. With 200,000 players all 44 are within 3%. The small remaining
error comes from sampling and from clipping values at the ends of their scales.

## Direct and indirect effects

![Sleep and health page: mean happiness by gaming and sleep, and regression slopes](docs/health.png)

In the model gaming does not change happiness directly; it lowers sleep and raises addiction, and those two act
through stress and depression. The regressions on the Sleep and health page find this structure:

| Held fixed (besides gender) | Change in happiness per extra hour of gaming a day |
|---|---|
| Nothing else | -0.149 |
| Sleep | -0.110 |
| Addiction | -0.039 |
| Sleep and addiction | -0.001 (95% interval -0.004 to 0.003) |

## Pages

| Page | Question |
|---|---|
| Overview | How do players move from gender to addiction, depression and happiness? |
| Distributions | How are the scores spread inside each group? |
| Relationships | How do two variables move together? |
| Correlations | Which variables belong together? |
| Social play | Are multiplayer players less lonely, and what does toxic exposure do to that? |
| Sleep and health | Does gaming lower happiness directly, or through sleep and addiction? |
| Demographics | Which age, income and gender groups have the highest scores? |
| Spending | How does in-game spending grow with the addiction level? |
| Night gaming | How do academic performance and work productivity change with playing at night? |
| Players under 18 | Does parental supervision lower toxic exposure, and does that reach aggression? |
| Data model | Which effects were assumed, and can they be found again in the data? |

Filters for gender, age and gaming hours apply to every page, and most charts have a table with their numbers.

![Correlations page: clustered heatmap](docs/correlations.png)

## Static figures

`python -m gamewell.figures` draws three Seaborn figures from the same data into `docs/figures`.

| Ridgeline | Joint distribution | Clustered correlations |
|---|---|---|
| ![Happiness by addiction band and gender](docs/figures/ridgeline.png) | ![Gaming against sleep](docs/figures/joint.png) | ![Correlation matrix with dendrograms](docs/figures/clustermap.png) |

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

No download is needed; 200,000 players are generated in under a second. The population can also be used on its
own:

```python
from gamewell.model import simulate

players = simulate(n=200_000, strength=1.0, seed=42)   # a pandas DataFrame
```

Tests and static figures need the development requirements:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Repository layout

```text
app.py               navigation, filters and the shared population
gamewell/
  model.py           variables, assumed effects and the simulation
  stats.py           densities, binned quantiles, correlations, regressions
  charts.py          Plotly figures
  views.py           the eleven pages
  theme.py           colours, labels and the shared chart layout
  figures.py         static Seaborn figures
tests/               pytest suite
docs/                screenshots and figures
```

## Authors

- Büşra Şahin ([busraa6](https://github.com/busraa6))
- Ahsen Beyza Özkul

## License

MIT, see [LICENSE](LICENSE).
