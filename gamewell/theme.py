"""Colours, labels and the shared Plotly layout."""
import plotly.graph_objects as go

SURFACE, PANEL, GRID = "#0b1119", "#0f1620", "#233041"
INK, MUTED = "#e8eef5", "#93a4b8"
ACCENT = "#2ad4b4"                                   # interface only, never a data series
CATEGORY = ["#338ced", "#e76624", "#00a888"]         # validated for colour-vision deficiency on PANEL
ORDINAL = ["#1757ac", "#257de0", "#519ced", "#84b9f3", "#cce3fd"]
SEQUENTIAL = [[0, "#0f1620"], [0.02, "#0e3d7e"], [0.35, "#257de0"], [0.7, "#84b9f3"], [1, "#e6f1fe"]]
MEAN_SCALE = [[0, "#0e3d7e"], [0.5, "#338ced"], [1, "#e6f1fe"]]
NEUTRAL, NEGATIVE, POSITIVE = "#5b6b7e", "#eb6263", "#338ced"
DIVERGING = [[0, "#ec4647"], [0.5, "#26303d"], [1, "#338ced"]]
GENDER = {"Female": CATEGORY[0], "Male": CATEGORY[1], "Other": CATEGORY[2]}
STYLE = {"Mostly solo": CATEGORY[0], "Mostly multiplayer": CATEGORY[1]}

LABELS = {
    "age": "Age", "gender": "Gender", "income": "Household income",
    "daily_gaming_hours": "Gaming (hours/day)", "multiplayer_ratio": "Multiplayer share",
    "night_gaming_ratio": "Night gaming share", "violent_games_ratio": "Violent games share",
    "mobile_gaming_ratio": "Mobile gaming share", "parental_supervision": "Parental supervision",
    "exercise_hours": "Exercise (hours/week)", "caffeine_intake": "Caffeine (cups/day)", "bmi": "Body mass index",
    "toxic_exposure": "Toxic exposure", "addiction_level": "Addiction level", "sleep_hours": "Sleep (hours/night)",
    "screen_time_total": "Screen time (hours/day)", "social_interaction_score": "Social interaction",
    "loneliness_score": "Loneliness", "stress_level": "Stress", "anxiety_score": "Anxiety",
    "depression_score": "Depression", "aggression_score": "Aggression", "happiness_score": "Happiness",
    "microtransactions_spending": "In-game spending (per month)", "academic_performance": "Academic performance",
    "work_productivity": "Work productivity", "eye_strain_score": "Eye strain", "back_pain_score": "Back pain",
    "age_group": "Age group", "income_tier": "Income", "play_style": "Play style",
}


def label(name: str) -> str:
    return LABELS.get(name, name[:1].upper() + name[1:])


def short(name: str) -> str:
    return label(name).split(" (")[0]


def signed(value: float, digits: int) -> str:
    """A number with its sign, and a plain zero when it rounds to zero."""
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def rgba(colour: str, alpha: float) -> str:
    return "rgba({},{},{},{})".format(*(int(colour[i:i + 2], 16) for i in (1, 3, 5)), alpha)


def layout(fig: go.Figure, height: int = 440, x: str = "", y: str = "", legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL, showlegend=legend,
        font=dict(family="Source Sans, Source Sans Pro, sans-serif", size=14, color=MUTED),
        margin=dict(l=10, r=16, t=40 if legend else 12, b=10),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font_color=INK),
        hoverlabel=dict(bgcolor="#182230", bordercolor=GRID, font=dict(color=INK, size=13)),
    )
    axis = dict(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True, title_font_color=INK)
    fig.update_xaxes(title_text=x, **axis)
    fig.update_yaxes(title_text=y, **axis)
    return fig
