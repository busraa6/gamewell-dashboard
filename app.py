"""GameWell: an interactive dashboard on gaming habits and well-being, built on a synthetic population."""
import streamlit as st

from gamewell import views
from gamewell.model import GENDERS, simulate

ROWS = [50_000, 100_000, 200_000, 500_000]
MIN_PLAYERS = 500

st.set_page_config(page_title="GameWell", page_icon=":material/stadia_controller:", layout="wide")


@st.cache_resource(max_entries=6, show_spinner="Simulating players")
def population(rows: int, strength: float):
    """One shared copy for all sessions; the pages only read it."""
    return simulate(rows, strength)


pages = {section: [st.Page(fn, title=title, icon=icon, url_path=fn.__name__, default=fn is views.overview)
                   for title, fn, icon in items]
         for section, items in views.SECTIONS.items()}
page = st.navigation(pages)
st.logo("docs/logo.svg", size="large")

with st.sidebar:
    st.header("Players")
    genders = st.pills("Gender", GENDERS, selection_mode="multi", default=GENDERS)
    ages = st.slider("Age", 13, 59, (13, 59))
    hours = st.slider("Gaming (hours/day)", 0, 16, (0, 16))
    st.header("Simulation")
    strength = st.slider("Effect strength", 0, 100, 100, 10, format="%d%%",
                         help="Scales every assumed effect. At 0% all variables are independent and every pattern "
                              "in the charts disappears.") / 100
    rows = st.select_slider("Simulated players", ROWS, 200_000, format_func=lambda n: f"{n:,}")

everyone = population(rows, strength)
players = everyone[everyone["gender"].isin(genders) & everyone["age"].between(*ages)
                   & everyone["daily_gaming_hours"].between(*hours)]
st.session_state["players"], st.session_state["strength"] = players, strength

with st.sidebar:
    st.caption(f"{len(players):,} of {rows:,} players selected")
    st.caption("[Source code](https://github.com/busraa6/gamewell-dashboard)")

if len(players) < MIN_PLAYERS:
    st.warning(f"Only {len(players):,} players match the filters. Widen them to at least {MIN_PLAYERS}.")
    st.stop()
page.run()
