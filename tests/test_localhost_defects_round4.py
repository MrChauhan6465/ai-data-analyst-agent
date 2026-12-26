"""Localhost defect round 4: Q&A unsupported fallback, stale DB state,
demo DB label/preview mismatch, Indian grouping chart axes, future
insights showing every forecast month."""
import os

import pandas as pd

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


def _sales():
    from src.analyzer import clean
    from src.sample_data import make_sample_sales
    return clean(make_sample_sales())


def _weather():
    from src.analyzer import clean
    from src.sample_data import make_sample_weather
    return clean(make_sample_weather())


def test_qa_unsupported_measure_refuses_not_substitutes():
    from src.agent import answer_question
    sales, weather = _sales(), _weather()
    for q in ("total happiness", "average customer satisfaction",
              "median income", "total marketing spend",
              "total website traffic", "total returns",
              "average delivery time", "happiness by region",
              "which region has highest happiness",
              "how many employees", "how many customers"):
        a = answer_question(q, sales)
        assert a.intent.aggregation == "unsupported", (q, a.text)
        assert "15,89" not in a.text and "2,64,907" not in a.text
    for q in ("total happiness", "average order value",
              "total orders", "how many orders"):
        a = answer_question(q, weather)
        assert a.intent.aggregation == "unsupported", (q, a.text)
    # Valid questions still answer.
    assert "Total Sales" in answer_question("total sales", sales).text
    assert answer_question(
        "which product sold most and why", sales
    ).intent.aggregation != "unsupported"
    assert "Chennai" in answer_question(
        "which city has highest average temperature", weather).text


def test_indian_grouping_on_chart_axes_labels_hover():
    from src.charts import _indian_ticks, build_chart
    ticks, text = _indian_ticks([100000.0, 125000.0], zoom=True)
    assert any("1,04,750" in t for t in text), text
    assert not any("104,750" in t for t in text)
    data = pd.DataFrame({"region": ["A", "B"],
                         "value": [1234567.0, 987654.0]})
    fig = build_chart(data, "region", "value", "Bar", currency="₹")
    hover = [str(v) for tr in fig.data for v in (tr.customdata or [])]
    assert any("12,34,567" in h for h in hover), hover
    assert not any("1,234,567" in h for h in hover)
    assert all(":,.0f" not in (tr.hovertemplate or "")
               for tr in fig.data)


def test_future_insights_all_forecast_months():
    from src.dashboard import bullet_insights
    bullets = bullet_insights(_sales(), horizon=12)
    month_lines = [b for b in bullets["future"]
                   if "predicted ~" in b]
    assert len(month_lines) == 12, bullets["future"]


def test_demo_db_label_and_stale_query_cleared():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, at.exception
    # Stale query from a previous database, then load the demo.
    at.text_area(key="db_sql").set_value(
        "SELECT * FROM film").run()
    at.button(key="db_demo").click().run()
    assert not at.exception, at.exception
    assert at.session_state["db_table"] == "sales"
    assert not (at.session_state.get("db_sql") or "").strip()
    assert "synthetic" in at.session_state["db_source_label"]
    at.button(key="db_analyze").click().run()
    assert not at.exception, at.exception
    name = at.session_state["dashboard_name"]
    assert "demo database (synthetic)" in name, name
    assert "table sales" in name, name
    assert "uploaded file" not in name
    # No stale DB state survives into the dashboard session.
    for key in ("db_table", "db_feedback", "db_sql", "db_tables",
                "db_source_label", "db_sqlite_bytes"):
        assert key not in at.session_state, key


def test_db_clear_resets_selection_and_feedback():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.button(key="db_demo").click().run()
    assert at.session_state["db_table"] == "sales"
    at.button(key="db_clear").click().run()
    assert not at.exception, at.exception
    assert "db_table" not in at.session_state
    assert "db_tables" not in at.session_state
    assert "cleared" in at.session_state["db_feedback"]
