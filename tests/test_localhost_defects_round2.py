"""Localhost defect round: forecast/pressure axis scale, blank insight
column, stats headline metric, generic sales copy on Weather, Q&A
currency, A/B persistence, Page-1 state, List-tables feedback/default,
partial-month flag/truncation."""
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


def test_pressure_bar_zoomed_axis_and_precise_labels():
    from src.charts import build_chart
    data = pd.DataFrame({"city": ["Hyderabad", "Chennai"],
                         "value": [1009.71, 1009.61]})
    fig = build_chart(data, "city", "value", "Bar")
    assert fig.layout.yaxis.range[0] > 900  # not zero baseline
    texts = [t for tr in fig.data for t in (tr.text or [])]
    assert any("1,009.7" in str(t) for t in texts), texts
    assert any("zoomed" in (a.text or "") for a in fig.layout.annotations)


def test_forecast_chart_zoom_and_partial_ring():
    from src.charts import build_chart
    data = pd.DataFrame({
        "month": ["2026-11", "2026-12", "2027-01", "2027-02"],
        "actual": [27.0, 28.6, None, None],
        "predicted": [None, None, 31.3, 33.5],
        "lower": [None, None, 29.6, 31.1],
        "upper": [None, None, 33.0, 36.0],
        "partial": [False, True, False, False]})
    fig = build_chart(data, "month",
                      ["actual", "predicted", "lower", "upper"], "Line")
    assert fig.layout.yaxis.range[0] > 15
    names = [tr.name for tr in fig.data]
    assert any("Partial month" in str(n) for n in names), names


def test_flow_bar_keeps_zero_baseline():
    from src.charts import build_chart
    data = pd.DataFrame({"region": ["A", "B"], "value": [100.0, 400.0]})
    fig = build_chart(data, "region", "value", "Bar")
    assert fig.layout.yaxis.range[0] == 0


def test_stats_headline_names_metric():
    from src.analyzer import profile
    from src.stats import stats_summary
    gd = stats_summary(_weather(), profile(_weather()))["group_difference"]
    assert gd["verdict"].startswith(
        "Average Temperature (°C) by City:"), gd["verdict"]


def test_qa_currency_on_money_not_weather():
    from src.agent import answer_question
    a = answer_question("total sales by region", _sales())
    assert "₹" in a.text, a.text
    b = answer_question("which salesperson has highest total sales?",
                        _sales())
    assert "₹" in b.text, b.text
    w = answer_question("which city has highest average temperature?",
                        _weather())
    assert "₹" not in w.text, w.text


def test_partial_flag_and_short_subtitle():
    from src.dashboard import _partial_short, dashboard_plan
    from src.forecast import monthly_series
    df = _sales()
    hist = monthly_series(df, "sales")
    assert "partial" in hist.columns
    plan = dashboard_plan(df)
    subs = [c.get("subtitle") or "" for c in plan["charts"]]
    trend = [s for s in subs if "partial" in s]
    assert trend and all(len(s) < 220 for s in trend), trend
    assert "is a partial month in the data (to" not in " ".join(subs)


def test_weather_dashboard_no_generic_sales_copy_and_ab_persists():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, at.exception
    # Page-1 state clarity + submit disabled with nothing selected.
    assert any("No data submitted yet" in i.value for i in at.info)
    assert at.button(key="submit_btn").disabled
    at.selectbox(key="sample_kind").set_value("Weather sample").run()
    assert not at.button(key="submit_btn").disabled
    at.button(key="submit_btn").click().run()
    assert not at.exception, at.exception
    texts = " ".join([c.value for c in at.caption]
                     + [m.value for m in at.markdown])
    assert "Sum Sales by Region" not in texts
    assert "RFM/cohort:" not in texts
    assert "Email/CRM:" not in texts
    assert "sales, profit, quantity" not in texts
    # Insights columns never blank: all three headings + content.
    assert "What is wrong" in texts and "What to do" in texts
    # A/B result persists across a plain rerun.
    at.button(key="ab_run").click().run()
    assert not at.exception, at.exception
    assert at.session_state["ab_result"]
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["ab_result"]
    assert any(at.session_state["ab_result"] in m.value
               for m in at.markdown)


def test_list_tables_feedback_and_default_selection():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, at.exception
    at.button(key="db_demo").click().run()
    assert not at.exception, at.exception
    assert at.session_state["db_table"] == "sales"
    assert "sales" in at.session_state["db_feedback"]
    assert any("sales" in s.value for s in at.success)
    at.button(key="db_list_sqlite").click().run()
    assert not at.exception, at.exception
    assert at.session_state["db_table"] == "sales"
    assert "Found" in at.session_state["db_feedback"]
