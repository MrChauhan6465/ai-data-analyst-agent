"""Any-domain regressions: COVID, finance, stocks, weather, IoT, text,
geo, survey, messy real-world files. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from src.agent import answer_question
from src.analyzer import (clean, default_aggregation, latest_value,
                          measure_kind, pick_measure, profile)
from src.chart_builder import builder_options, make_chart_spec
from src.customer_analytics import industry_analytics
from src.dashboard import dashboard_charts, dashboard_kpis
from src.domain_analytics import domain_analysis as domain_analytics
from src.forecast import forecast, measure_aggregation
from src.html_dashboard import export_interactive_html
from src.planner import rule_plan
from src.report import build_report_data, export_excel
from src.sample_data import (make_sample_epidemic, make_sample_stocks,
                             make_sample_survey, make_sample_weather)


def _covid():
    dates = pd.date_range("2021-01-01", periods=400, freq="D")
    frames = []
    for state, base in (("Delhi", 1000), ("Goa", 200)):
        new = np.full(400, base, dtype=float)
        frames.append(pd.DataFrame({
            "date": dates, "state": state, "new_cases": new,
            "new_deaths": new * 0.02, "recovered": new * 0.9,
            "total_cases": np.cumsum(new),
            "total_deaths": np.cumsum(new * 0.02),
            "tests_done": new * 10,
            "positivity_rate_pct": 10.0}))
    return clean(pd.concat(frames))


def _finance():
    rows = []
    balance = 10000
    for month in range(1, 13):
        for cat, typ, amt in (("Salary", "credit", 80000),
                              ("Rent", "debit", 15000),
                              ("Food", "debit", 10000),
                              ("Travel", "debit", 5000)):
            balance += amt if typ == "credit" else -amt
            rows.append({"date": f"2024-{month:02d}-05",
                         "description": cat, "category": cat,
                         "type": typ, "amount": amt,
                         "account": "Savings", "balance": balance})
    return clean(pd.DataFrame(rows))


def _stocks():
    dates = pd.bdate_range("2023-01-02", periods=300)
    close = 100 * np.exp(np.cumsum(
        np.random.default_rng(1).normal(0.001, 0.01, 300)))
    return clean(pd.DataFrame({
        "date": dates, "symbol": "ABC", "open": close * 0.99,
        "high": close * 1.01, "low": close * 0.98, "close": close,
        "volume": 100000}))


def test_measure_semantics():
    df = _covid()
    assert measure_kind(df, "total_cases") == "cumulative"
    assert measure_kind(df, "new_cases") == "flow"
    assert measure_kind(df, "positivity_rate_pct") == "rate"
    assert default_aggregation(df, "total_cases") == "last"
    # Latest per state summed: (400k + 80k), NOT sum of every daily row.
    assert latest_value(df, "total_cases") == pytest.approx(480000)
    assert pick_measure(df) == "new_cases"


def test_covid_domain_kpis_and_qa():
    df = _covid()
    dom = domain_analytics(df)
    assert dom["domain"] == "epidemic"
    assert dom["kpis"]["total_cases_latest"] == pytest.approx(480000)
    assert dom["kpis"]["case_fatality_pct"] == pytest.approx(2.0)
    assert dom["kpis"]["recovery_pct_of_cases"] == pytest.approx(90.0)
    labels = [c["label"] for c in dashboard_kpis(df)]
    assert any("Total Cases" in x for x in labels)
    assert "2.0%" in answer_question("what is the case fatality rate?",
                                      df).text
    assert "peak" in answer_question(
        "when was the peak 7-day average?", df).text.lower()
    assert measure_aggregation(df, "new_cases") == "sum"
    assert measure_aggregation(df, "total_cases") == "last"
    fc = forecast(df, horizon=2, measure="total_cases")
    assert fc["ok"] and fc["aggregation"] == "last"


def test_personal_finance_not_income_plus_spending():
    df = _finance()
    dom = domain_analytics(df)
    assert dom["domain"] == "personal_finance"
    assert dom["kpis"]["income_total"] == pytest.approx(960000)
    assert dom["kpis"]["spending_total"] == pytest.approx(360000)
    assert dom["kpis"]["net_savings"] == pytest.approx(600000)
    assert dom["kpis"]["savings_rate_pct"] == pytest.approx(62.5)
    assert dom["kpis"]["top_spending_category"] == "Rent"
    assert dom["kpis"]["latest_balance"] == pytest.approx(610000)
    assert "62.5%" in answer_question("what is my savings rate?",
                                       df).text
    assert "Rent" in answer_question("where do I spend the most?",
                                     df).text
    titles = [c["title"] for c in dashboard_charts(df)]
    assert not any("Balance by Category" in t for t in titles)


def test_signed_sales_is_not_personal_finance():
    df = clean(pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=50, freq="D"),
        "region": ["North", "South"] * 25,
        "amount": [1000, -200] * 25}))
    assert domain_analytics(df).get("domain") != "personal_finance"


def test_stocks_ohlcv_metrics():
    df = _stocks()
    dom = domain_analytics(df)
    assert dom["domain"] == "stocks"
    row = dom["table"].iloc[0]
    assert row["symbol"] == "ABC"
    assert row["latest_close"] == pytest.approx(df["close"].iloc[-1],
                                                rel=1e-3)
    assert row["volatility_pct_annualised"] > 0
    assert row["max_drawdown_pct"] <= 0
    assert pick_measure(df) == "close"
    assert measure_aggregation(df, "close") == "last"
    assert "volatility" in answer_question(
        "what is the volatility of ABC?", df).text.lower()
    assert "drawdown" in answer_question(
        "what is the max drawdown?", df).text.lower()
    assert "not investment advice" in dom["limits"].lower()


def test_weather_iot_text_geo_survey():
    weather = clean(make_sample_weather(365))
    dom = domain_analytics(weather)
    assert dom["domain"] == "weather"
    assert 20 < dom["kpis"]["avg_temperature"] < 40
    assert pick_measure(weather) == "temperature_c"
    assert "hottest" in answer_question("when was it hottest?",
                                        weather).text.lower()

    rng = np.random.default_rng(2)
    iot = clean(pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=2000, freq="h"),
        "device_id": [f"DEV-{i % 10}" for i in range(2000)],
        "sensor_type": ["temperature", "humidity"] * 1000,
        "reading": rng.normal(50, 10, 2000),
        "battery_pct": rng.uniform(5, 100, 2000),
        "status": ["error"] * 100 + ["warning"] * 200 + ["ok"] * 1700,
        "latitude": 17.4, "longitude": 78.4}))
    dom = domain_analytics(iot)
    assert dom["domain"] == "iot"
    assert dom["kpis"]["error_rate_pct"] == pytest.approx(5.0)
    prof = profile(iot)
    assert "latitude" in prof.geo_cols
    assert "latitude" not in prof.numeric_cols

    text = clean(pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=200, freq="D"),
        "product": ["A", "B"] * 100,
        "rating": [5, 1] * 100,
        "sentiment": ["positive", "negative"] * 100,
        "review_text": ["great fast delivery loved it",
                        "poor slow refund worst"] * 100}))
    dom = domain_analytics(text)
    assert dom["domain"] == "text"
    assert dom["kpis"]["avg_rating"] == pytest.approx(3.0)
    assert dom["kpis"]["sentiment_positive_pct"] == pytest.approx(50.0)
    assert "review_text" in profile(text).text_cols
    assert not any("Review Text" in c["title"]
                   for c in dashboard_charts(text))

    geo = clean(pd.DataFrame({
        "store": [f"S{i}" for i in range(50)],
        "city": ["Hyderabad"] * 50, "state": ["Telangana"] * 50,
        "latitude": np.linspace(17.3, 17.5, 50),
        "longitude": np.linspace(78.4, 78.6, 50),
        "revenue": 10000, "footfall": 100,
        "open_date": pd.date_range("2020-01-01", periods=50, freq="30D")}))
    dom = domain_analytics(geo)
    assert dom["domain"] == "geo"
    assert dom["kpis"]["revenue_total"] == pytest.approx(500000)
    fc = forecast(geo, horizon=3, measure="revenue")
    assert not fc["ok"] and "cohort" in fc["reason"].lower()

    survey = clean(make_sample_survey(1000))
    dom = domain_analytics(survey)
    assert dom["domain"] == "survey"
    assert "nps" in dom["kpis"]
    assert pick_measure(survey) == "satisfaction"
    assert "average" in answer_question(
        "total satisfaction", survey).text.lower()


def test_messy_real_world_parsing():
    df = clean(pd.DataFrame({
        " Order Date ": ["05/01/2024", "06/01/2024", "07/01/2024"],
        "Region": [" north ", "North", "NORTH"],
        "Amount (₹)": ["₹1,200.50", "(500)", "2 lakh"],
        "Qty": ["3 pcs", "two", "4"],
        "Discount %": ["10%", "0.15", "20%"],
        "Customer Email": ["A@EXAMPLE.COM", "a@example.com",
                           "b@example.com"]}))
    assert list(df.columns)[0] == "Order Date"
    assert df["Region"].nunique() == 1
    assert df["Amount (₹)"].tolist() == pytest.approx(
        [1200.50, -500, 200000])
    assert df["Qty"].tolist() == [3, 2, 4]
    assert df["Discount %"].tolist() == pytest.approx([10, 15, 20])
    assert df["Customer Email"].tolist()[0] == "a@example.com"
    iso = clean(pd.DataFrame({"date": ["2024-01-05", "2024-02-05"],
                              "amount": [1, 2]}))
    assert iso["date"].dt.month.tolist() == [1, 2]  # ISO never swapped
    # Day-first: 05/01/2024 is 5 January, not 1 May.
    assert df["Order Date"].iloc[0].month == 1
    assert df["Order Date"].iloc[0].day == 5


def test_samples_detect_and_exports_carry_domain():
    for maker, domain in ((make_sample_epidemic, "epidemic"),
                          (make_sample_stocks, "stocks"),
                          (make_sample_weather, "weather"),
                          (make_sample_survey, "survey")):
        assert domain_analytics(clean(maker()))["domain"] == domain
    df = _covid()
    html = export_interactive_html(df).decode()
    assert "Epidemic" in html
    assert "last" in html  # JS latest-per-entity aggregation
    import io
    sheets = pd.read_excel(io.BytesIO(export_excel(build_report_data(df))),
                           sheet_name=None)
    assert "Domain KPIs" in sheets
    plan = rule_plan("full report with domain analytics", df)
    assert "domain" in [s.tool for s in plan]
    industry = industry_analytics(df)
    assert industry["domain"]["domain"] == "epidemic"


def test_chart_builder_last_aggregation():
    df = _stocks()
    opts = builder_options(df)
    assert "last" in opts["aggregations"]
    chart = make_chart_spec(df, measure="close", breakdown="symbol",
                            aggregation="last")
    assert chart["ok"]
    assert chart["data"]["value"].iloc[0] == pytest.approx(
        df["close"].iloc[-1], rel=1e-3)


def test_domain_cache_not_stale_across_values():
    a = _finance()
    b = _finance()
    b.loc[b["category"] == "Salary", "amount"] = 40000
    assert domain_analytics(a)["kpis"]["income_total"] != \
        domain_analytics(b)["kpis"]["income_total"]
