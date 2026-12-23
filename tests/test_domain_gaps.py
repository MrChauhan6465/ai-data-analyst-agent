"""Domain-gap regressions: cumulative anomaly, MAPE>100 forecast
refusal, stock drawdown insight, forecast Close default, custom
mean/latest defaults, weather units, survey NPS explanation and
chart subtitles. Synthetic data only."""
import numpy as np
import pandas as pd

from src.analyzer import clean, latest_value, pretty_label
from src.chart_builder import builder_options, make_chart_spec
from src.customer_analytics import anomaly_alerts
from src.dashboard import bullet_insights, dashboard_charts, dashboard_kpis
from src.domain_analytics import domain_analysis
from src.forecast import forecast, forecast_measures
from src.html_dashboard import export_interactive_html
from src.ml_models import ml_forecast_comparison
from src.sample_data import (make_sample_epidemic, make_sample_stocks,
                             make_sample_survey, make_sample_weather)


def test_cumulative_anomaly_refused_default_is_flow():
    df = clean(make_sample_epidemic())
    refused = anomaly_alerts(df, measure="total_cases")
    assert not refused["ok"]
    assert "cumulative" in refused["reason"].lower()
    assert refused["suggested_measure"] == "new_cases"
    default = anomaly_alerts(df)
    assert default["ok"] and default["measure"] == "new_cases"
    # Epidemic alerts must not use sales/campaign wording.
    actions = " ".join(default["table"]["action"]).lower()
    assert "campaign" not in actions and "pricing" not in actions


def test_forecast_refused_when_backtest_mape_over_100():
    df = clean(make_sample_epidemic())
    fc = forecast(df, horizon=3, measure="new_cases")
    assert not fc["ok"] and fc.get("refused_mape")
    assert fc["backtest"]["mape_pct"] > 100
    assert fc["forecast"] is None
    assert "refused" in fc["reason"].lower()
    ml = ml_forecast_comparison(df, horizon=3, measure="new_cases")
    assert not ml["ok"] and ml.get("refused_mape")
    assert ml["forecast"] is None and not ml["comparison"].empty
    future = " ".join(bullet_insights(df)["future"]).lower()
    assert "refused" in future and "mape" in future


def test_cumulative_forecast_never_below_latest_level():
    df = clean(make_sample_epidemic())
    fc = forecast(df, horizon=3, measure="total_cases")
    assert fc["ok"]
    latest = latest_value(df, "total_cases", entity="state")
    assert (fc["forecast"]["predicted"] >= latest).all()
    assert (fc["forecast"]["lower"] >= latest).all()
    assert "cumulative" in fc["limits"].lower()


def test_stock_deepest_drawdown_insight_and_kpi():
    df = clean(make_sample_stocks())
    dom = domain_analysis(df)
    assert dom["domain"] == "stocks"
    assert dom["kpis"]["deepest_drawdown_symbol"] == "BETA"
    assert dom["kpis"]["max_drawdown_pct"] < -40
    assert "current_drawdown_pct" in dom["kpis"]
    assert "deepest max drawdown" in dom["summary"].lower()
    drawdown = [i for i in dom["insights"]
                if "deepest drawdown" in i["insight"].lower()]
    assert drawdown and "rise from the trough" in drawdown[0]["evidence"]
    cards = dashboard_kpis(df)
    assert any(c["label"] == "Deepest max drawdown" for c in cards)
    wrong = " ".join(bullet_insights(df)["wrong"]).lower()
    assert "deepest drawdown" in wrong
    assert "led period return" not in wrong


def test_forecast_close_is_default_stock_measure():
    df = clean(make_sample_stocks())
    assert forecast_measures(df)[0] == "close"
    fc = forecast(df, horizon=3)  # no measure -> headline Close
    assert fc["ok"] and fc["measure"] == "close"
    assert fc["aggregation"] == "last"


def test_custom_builder_mean_latest_defaults():
    weather = clean(make_sample_weather())
    opts = builder_options(weather)
    assert opts["default_measure"] == "temperature_c"
    assert opts["default_aggregation"] == "mean"
    assert opts["default_aggregations"]["rainfall_mm"] == "mean"
    spec = make_chart_spec(weather, "temperature_c", "city")
    assert spec["aggregation"] == "mean"
    assert spec["title"].startswith("Average Temperature (°C)")
    assert "ranking" in spec["subtitle"]
    assert "share of total" not in spec["subtitle"]

    stocks = clean(make_sample_stocks())
    opts = builder_options(stocks)
    assert opts["default_measure"] == "close"
    assert opts["default_aggregation"] == "last"
    assert opts["default_aggregations"]["volume"] == "sum"
    spec = make_chart_spec(stocks, "close", "symbol")
    assert spec["aggregation"] == "last"
    assert spec["title"].startswith("Latest Close")
    assert "not summed" in spec["subtitle"]

    survey = clean(make_sample_survey())
    spec = make_chart_spec(survey, "satisfaction", "age_group")
    assert spec["aggregation"] == "mean"

    epidemic = clean(make_sample_epidemic())
    spec = make_chart_spec(epidemic, "total_cases", "state")
    assert spec["aggregation"] == "last"
    # Explicit sum on a level is allowed but flagged in the subtitle.
    summed = make_chart_spec(weather, "temperature_c", "city",
                             aggregation="sum")
    assert "sum chosen by you" in summed["subtitle"].lower()


def test_weather_units_everywhere_and_none_invented():
    df = clean(make_sample_weather())
    dom = domain_analysis(df)
    assert dom["kpis"]["temperature_unit"] == "°C"
    assert dom["kpis"]["rainfall_unit"] == "mm"
    assert dom["kpis"]["wind_speed_unit"] == "km/h"
    assert "°C" in dom["summary"] and "mm per record" in dom["summary"]
    assert "km/h" in dom["summary"]
    assert any("°C" in c for c in dom["table"].columns)
    cards = dashboard_kpis(df)
    assert any(c["value"].endswith("°C") for c in cards)
    charts = dashboard_charts(df)
    assert any("Temperature (°C)" in c["title"] for c in charts)
    assert any("Rainfall (mm)" in c["subtitle"] for c in charts)
    assert pretty_label("temperature") == "Temperature"

    bare = df.rename(columns={"temperature_c": "temperature"})
    dom = domain_analysis(bare)
    assert dom["kpis"]["temperature_unit"] == "unit not stated in file"
    assert "unit not stated" in dom["summary"]
    assert "°C" not in dom["summary"]


def test_survey_nps_explained():
    df = clean(make_sample_survey())
    dom = domain_analysis(df)
    kpis = dom["kpis"]
    assert kpis["nps_scale"] == "-100 to +100"
    total = (kpis["nps_promoters_pct"] + kpis["nps_passives_pct"]
             + kpis["nps_detractors_pct"])
    assert total == np.round(total) or abs(total - 100) < 0.2
    summary = dom["summary"].lower()
    assert "-100 to +100" in summary
    assert "passives 7–8" in summary
    assert "not a percent" in summary
    cards = dashboard_kpis(df)
    nps_card = next(c for c in cards
                    if c["label"] == "NPS (-100 to +100)")
    assert "passives (7–8) excluded" in nps_card["help"]
    assert any(c["label"] == "Average NPS response (0–10)"
               for c in cards)


def test_chart_subtitles_dashboard_and_html():
    for maker in (make_sample_stocks, make_sample_weather,
                  make_sample_survey, make_sample_epidemic):
        charts = dashboard_charts(clean(maker()))
        assert charts
        for chart in charts:
            assert chart["subtitle"]
            assert chart["reason"] == chart["subtitle"]
            if chart["aggregation"] in ("mean", "last"):
                assert "share of total" not in chart["subtitle"].lower()
    html = export_interactive_html(clean(make_sample_weather()))
    assert b"subtitle" in html
    assert "Average Temperature (°C) per record".encode() in html
