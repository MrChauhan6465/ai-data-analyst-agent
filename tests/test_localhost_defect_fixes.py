import pandas as pd
from src.agent import answer_question, split_question_clauses
from src.charts import build_chart, _wrap_label
from src.customer_analytics import anomaly_alerts
from src.dashboard import dashboard_charts, dashboard_kpis
from src.forecast import forecast, forecast_totals
from src.sample_data import (make_sample_epidemic, make_sample_sales,
                             make_sample_stocks, make_sample_survey,
                             make_sample_weather)

def test_qa_spaced_breakdown_not_measure():
    a = answer_question("which age group has highest satisfaction", make_sample_survey())
    assert "46+" in a.text and "3.66" in a.text

def test_qa_trailing_how_much_not_empty_part():
    assert len(split_question_clauses("Which region has highest total sales and how much?")) == 1
    a = answer_question("Which region has the highest total sales and how much?", make_sample_sales())
    assert "South" in a.text
    assert "question_part" not in a.table.columns

def test_forecast_refusal_and_period_semantics():
    assert "No date column found" in forecast(make_sample_survey())["reason"]
    t = pd.DataFrame({"predicted":[100,110,120],"lower":[90,100,110],"upper":[110,120,130]})
    assert forecast_totals(t,3,"sum")["period_value"] == 330
    assert forecast_totals(t,3,"mean")["period_word"] == "average"
    last = forecast_totals(t,3,"last")
    assert last["period_value"] == 120 and "level" in last["period_word"]

def test_chart_headroom_and_labels():
    fig = build_chart(pd.DataFrame({"x":["A","B"],"value":[100,99]}),"x","value","Bar")
    assert fig.layout.yaxis.range[1] >= 125
    assert "going" in _wrap_label("a very long category name that keeps going and going")

def test_axis_label_short_and_kpi_currency_only_when_stated():
    assert all("source units" not in c["axis_label"] for c in dashboard_charts(make_sample_sales()))
    df = make_sample_sales(); df["currency"] = "INR"
    assert dashboard_kpis(df)[1]["value"].startswith("₹")

def test_partial_month_excluded_from_alerts():
    # Sample is dynamic (ends today); use a fixed partial-month
    # series so the excluded month is deterministic.
    dates = pd.date_range("2026-01-01", "2026-08-20", freq="D")
    df = pd.DataFrame({"date": dates,
                       "new_cases": [100 + (i % 7) for i in range(len(dates))]})
    a = anomaly_alerts(df)
    assert "2026-08" in a["partial_months_excluded"]
    assert "2026-08" not in set(a["table"]["month"]) \
        if len(a["table"]) else True

def test_weather_seasonal_and_stocks_per_symbol():
    w = forecast(make_sample_weather())
    assert "Seasonal profile" in w["model"]
    assert w["forecast"]["predicted"].max() - w["forecast"]["predicted"].min() > 2
    s = forecast(make_sample_stocks())
    assert s["period_word"] == "end-of-period level"
    assert set(s["entity_breakdown"]["symbol"]) == {"ALPHA","BETA","GAMMA"}

def test_entity_canonical_names_and_currency_header():
    df = make_sample_survey().rename(columns={"age_group":"age-group"})
    assert "46+" in answer_question("which age group has highest satisfaction", df).text
    sales = make_sample_sales().rename(columns={"sales":"Sales (₹)"})
    assert dashboard_kpis(sales)[1]["value"].startswith("₹")
