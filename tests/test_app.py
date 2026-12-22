"""Runs every page of the app headlessly, with default settings and at the edges of the filters."""
import pytest
from streamlit.testing.v1 import AppTest

from gamewell import views

PAGES = [fn for items in views.SECTIONS.values() for _, fn, _ in items]


def run(page, **state):
    """One page on a small population, without the sidebar of app.py."""
    def script(name, rows, strength, query):
        import streamlit as st

        from gamewell import views
        from gamewell.model import simulate
        df = simulate(rows, strength)
        st.session_state["players"] = df.query(query) if query else df
        st.session_state["strength"] = strength
        getattr(views, name)()

    args = {"rows": 20_000, "strength": 1.0, "query": None, **state}
    app = AppTest.from_function(script, args=(page.__name__, args["rows"], args["strength"], args["query"]),
                                default_timeout=60)
    return app.run()


@pytest.mark.parametrize("page", PAGES, ids=lambda f: f.__name__)
@pytest.mark.parametrize("state", [
    {},
    {"strength": 0.0},
    {"query": "gender == 'Other'"},
    {"query": "age < 18 and gender == 'Female'", "rows": 40_000},
    {"query": "age > 40 and daily_gaming_hours > 9"},
], ids=["default", "no effects", "one gender", "minors", "older heavy players"])
def test_page_runs(page, state):
    app = run(page, **state)
    assert not app.exception
    assert app.title[0].value


def test_whole_app_and_too_narrow_filter():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception and app.title[0].value == "Overview"
    app.slider[1].set_value((16, 16)).run()
    app.slider[0].set_value((59, 59)).run()
    assert not app.exception and "match the filters" in app.warning[0].value
