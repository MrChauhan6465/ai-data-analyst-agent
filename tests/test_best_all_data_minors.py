"""Best-for-all-data minors from localhost review.

1. Stocks trend: per-symbol lines, never a silent mean across symbols.
2. Epidemic: no flow/cumulative near-duplicate charts; alert
   episodes collapsed, severity/priority recency-weighted, top =
   latest actionable (not a historical wave peak).
3. Tickets: more than 2 KPI cards from the data; partial current
   month labelled wherever periods are compared.
4. Currency: ₹ only when stated (currency column/value, header
   symbol, or symbols on cells); samples state INR explicitly;
   user files are never assumed INR.
5. Sample freshness: dynamic ending today / last business day, no
   future actuals, forecast months in the future.
"""
import numpy as np
import pandas as pd
import pytest

from src.analyzer import clean, currency_symbol, period_coverage
from src.chart_builder import make_chart_spec
from src.charts import build_chart
from src.customer_analytics import anomaly_alerts, prioritized_insights
from src.dashboard import dashboard_charts, dashboard_kpis
from src.html_dashboard import export_interactive_html
from src.rca import kpi_drop_rca
from src.sample_data import (make_complex_sales, make_sample_customers,
                             make_sample_epidemic, make_sample_sales,
                             make_sample_stocks, make_sample_tickets,
                             make_sample_weather)

TODAY = pd.Timestamp.today().normalize()


# ---- 1) per-entity trend -------------------------------------------

def test_stocks_trend_one_line_per_symbol():
    df = clean(make_sample_stocks())
    trend = dashboard_charts(df)[0]
    assert trend["y"] == ["ALPHA", "BETA", "GAMMA"]
    assert trend["series_entity"] == "symbol"
    assert "by Symbol" in trend["title"]
    assert "one line per Symbol" in trend["subtitle"]
    assert "not averaged or summed across Symbols" in trend["subtitle"]
    # Each series is that symbol's own latest close, not a mean.
    last = trend["data"].iloc[-1]
    for symbol in ("ALPHA", "BETA", "GAMMA"):
        own = df[df["symbol"] == symbol].sort_values("date")
        assert last[symbol] == pytest.approx(own["close"].iloc[-1],
                                             abs=0.01)
    fig = build_chart(trend["data"], trend["x"], trend["y"], "Line")
    assert {t.name for t in fig.data} == {"ALPHA", "BETA", "GAMMA"}
    fig_area = build_chart(trend["data"], trend["x"], trend["y"], "Area")
    assert all(t.stackgroup is None for t in fig_area.data)


def test_weather_trend_one_line_per_city_and_builder_matches():
    df = clean(make_sample_weather())
    trend = dashboard_charts(df)[0]
    assert set(trend["y"]) == {"Chennai", "Hyderabad"}
    assert "Cities" in trend["subtitle"]
    spec = make_chart_spec(clean(make_sample_stocks()), "close",
                           "date (monthly)", chart_type="Line")
    assert spec["ok"] and spec["y"] == ["ALPHA", "BETA", "GAMMA"]
    assert "one line per Symbol" in spec["subtitle"]


def test_many_entities_single_line_states_mean_across():
    rng = np.random.default_rng(0)
    dates = pd.date_range(end=TODAY, periods=200, freq="D")
    df = pd.DataFrame({
        "date": np.tile(dates, 10),
        "symbol": np.repeat([f"S{i}" for i in range(10)], 200),
        "close": rng.uniform(100, 200, 2000)})
    trend = dashboard_charts(clean(df))[0]
    assert trend["y"] == "value"
    assert "mean across 10 Symbol values" in trend["subtitle"]


def test_flow_trend_states_summed_across_entities():
    trend = dashboard_charts(clean(make_sample_epidemic()))[0]
    assert "summed across 3 State values" in trend["subtitle"]


# ---- 2) epidemic dedupe + alerts ------------------------------------

def test_epidemic_no_flow_cumulative_duplicate_charts():
    titles = [c["title"] for c in
              dashboard_charts(clean(make_sample_epidemic()))]
    assert any("New Deaths" in t for t in titles)
    assert not any("Total Deaths" in t for t in titles)
    assert not any("Total Cases" in t for t in titles)
    assert len(titles) >= 5  # slot reused by another measure


def test_epidemic_alerts_episodes_recency_top_is_latest():
    df = clean(make_sample_epidemic())
    result = anomaly_alerts(df)
    table = result["table"]
    assert result["alert_months"] >= len(table)  # episodes collapsed
    assert len(table) < result["alert_months"]
    # Not a wall of P1s for normal waves.
    assert (table["severity"] == "P1").sum() <= 2
    historical = table[table["age_months"] >= 7]
    assert (historical["severity"] == "P3").all()
    # Top priority is the latest actionable month, not the old peak.
    top = table.iloc[0]
    assert top["age_months"] == 0
    assert table["priority_score"].is_monotonic_decreasing
    assert "Most actionable first" in result["summary"]
    priority = prioritized_insights(df)
    assert "months ago" not in priority["table"].iloc[0]["insight"] \
        or priority["table"].iloc[0]["priority"] != "P1" \
        or "latest month" in priority["summary"]


def test_alert_severity_recent_spike_still_p1():
    months = pd.date_range(end=TODAY.replace(day=1), periods=12,
                           freq="MS")
    df = pd.DataFrame({"date": months,
                       "sales": [1000] * 11 + [3000]})
    table = anomaly_alerts(df)["table"]
    assert table.iloc[0]["severity"] == "P1"
    assert table.iloc[0]["age_months"] == 0


# ---- 3) ticket KPIs + partial label ---------------------------------

def test_ticket_kpis_more_than_two_cards_from_data():
    cards = dashboard_kpis(clean(make_sample_tickets()))
    labels = [c["label"] for c in cards]
    assert len(cards) >= 5
    assert any("failures" in label for label in labels)
    assert any("High priority share" == label for label in labels)
    assert any("Top Category share" == label for label in labels)
    volume = next(c for c in cards if c["label"].startswith("Records in"))
    if TODAY.day / TODAY.days_in_month < 0.95:
        assert "(partial)" in volume["label"]
        assert "partial" in volume["help"]
        assert "Previous month" in volume["help"]


def test_partial_month_labelled_in_rca_and_trend():
    # Fixed historical partial month: Dec to the 20th vs full Nov.
    rng = np.random.default_rng(1)
    rows = []
    for start, days, prob in (("2026-11-01", 30, 0.97),
                              ("2026-12-01", 20, 0.90)):
        rows.append(pd.DataFrame({
            "date": pd.Timestamp(start) + pd.to_timedelta(
                rng.integers(0, days, 500), unit="D"),
            "category": rng.choice(["Billing", "Tariff"], 500),
            "rca_correct": (rng.random(500) < prob).astype(int)}))
    df = clean(pd.concat(rows))
    rca = kpi_drop_rca(df)
    assert rca["cur_month_partial"]
    assert "partial month" in rca["summary"]
    assert "2026-12" in rca["summary"]
    trend = dashboard_charts(df)[0]
    assert "partial month" in trend["subtitle"]
    coverage = period_coverage(df)
    assert coverage["last"]["period"] == "2026-12"
    assert coverage["last"]["days_covered"] == 20


def test_monthly_stamped_data_not_flagged_partial():
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=6, freq="MS"),
        "sales": [100, 110, 105, 120, 130, 125]})
    assert period_coverage(df)["note"] == ""


def test_generic_csat_resolution_kpis():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "date": pd.date_range(end=TODAY, periods=300, freq="D"),
        "category": rng.choice(["A", "B"], 300),
        "sla_met": (rng.random(300) < 0.9).astype(int),
        "csat_score": rng.integers(1, 6, 300),
        "resolution_hours": rng.uniform(1, 48, 300)})
    labels = [c["label"] for c in dashboard_kpis(clean(df))]
    assert any("CSAT" in label for label in labels)
    assert any("Resolution Hours" in label for label in labels)


# ---- 4) currency -----------------------------------------------------

def test_sample_money_kpis_show_rupee_stated_inr():
    for maker in (make_sample_sales, make_sample_customers,
                  make_sample_stocks, make_complex_sales):
        df = maker()
        assert set(df["currency"]) == {"INR"}
    sales_cards = dashboard_kpis(clean(make_sample_sales()))
    total = next(c for c in sales_cards if c["label"] == "Total Sales")
    assert total["value"].startswith("₹")
    margin = next(c for c in sales_cards
                  if c["label"] == "Profit margin")
    assert not margin["value"].startswith("₹")
    customer_cards = dashboard_kpis(clean(make_sample_customers()))
    assert next(c for c in customer_cards
                if c["label"] == "Total Sales")["value"].startswith("₹")


def test_currency_never_assumed_for_user_files():
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=30),
                       "region": ["North"] * 30,
                       "sales": [1000] * 30})
    assert currency_symbol(df) == ""
    total = next(c for c in dashboard_kpis(clean(df))
                 if c["label"] == "Total Sales")
    assert not total["value"].startswith(("₹", "$", "€", "£"))


def test_currency_from_column_header_and_cells():
    base = {"date": pd.date_range("2026-01-01", periods=30),
            "region": ["North"] * 30}
    usd = clean(pd.DataFrame({**base, "sales": [100] * 30,
                              "currency": ["USD"] * 30}))
    assert currency_symbol(usd) == "$"
    header = clean(pd.DataFrame({**base, "Sales (₹)": [100] * 30}))
    assert currency_symbol(header) == "₹"
    cells = clean(pd.DataFrame({**base,
                                "sales": ["₹1,200"] * 30}))
    # Symbol on the cells survives numeric cleaning.
    assert currency_symbol(cells) == "₹"
    total = next(c for c in dashboard_kpis(cells)
                 if c["label"] == "Total Sales")
    assert total["value"].startswith("₹")
    mixed = pd.DataFrame({**base, "sales": [100] * 30,
                          "currency": ["INR", "USD"] * 15})
    assert currency_symbol(mixed) == ""  # no single symbol claimed


# ---- 5) sample freshness ---------------------------------------------

@pytest.mark.parametrize("maker,date_col", [
    (make_sample_sales, "date"),
    (make_sample_customers, "order_date"),
    (make_sample_tickets, "date"),
    (make_sample_epidemic, "date"),
    (make_sample_stocks, "date"),
    (make_sample_weather, "date"),
])
def test_samples_end_current_no_future_actuals(maker, date_col):
    df = maker()
    dates = pd.to_datetime(df[date_col])
    assert dates.max() <= TODAY
    # Current: ends today (stocks: last business day, <=3 days ago).
    assert dates.max() >= TODAY - pd.Timedelta(days=3)


def test_complex_sample_ends_last_full_month():
    # Forecast-benchmark sample: full months only, still dynamic.
    dates = pd.to_datetime(make_complex_sales()["date"])
    assert dates.max() <= TODAY
    assert dates.max() >= TODAY - pd.Timedelta(days=31)
    assert dates.max().day == dates.max().days_in_month
    assert dates.dt.to_period("M").nunique() == 60


def test_sample_forecast_months_are_future():
    from src.forecast import forecast
    for maker, measure in ((make_sample_weather, "temperature_c"),
                           (make_sample_stocks, "close"),
                           (make_sample_sales, "sales")):
        result = forecast(clean(maker()), horizon=3, measure=measure)
        if result.get("ok"):
            first = pd.Period(result["forecast"]["month"].iloc[0],
                              freq="M")
            assert first > pd.Period(TODAY, freq="M")


def test_weather_seasonality_follows_calendar():
    df = make_sample_weather(days=730)
    df["month"] = pd.to_datetime(df["date"]).dt.month
    by_month = df.groupby("month")["temperature_c"].mean()
    assert by_month.loc[4] > by_month.loc[12]  # hot Apr, cooler Dec


def test_ticket_sample_prev_full_current_partial():
    df = make_sample_tickets()
    months = pd.to_datetime(df["date"]).dt.to_period("M")
    assert months.nunique() == 2
    assert months.max() == pd.Period(TODAY, freq="M")
    prev = df[months == months.min()]
    assert pd.to_datetime(prev["date"]).dt.day.max() >= 28


def test_html_export_series_currency_and_ticket_kpis():
    stocks_html = export_interactive_html(
        clean(make_sample_stocks())).decode()
    assert '"seriesEntity": "symbol"' in stocks_html
    assert "one line per Symbol" in stocks_html
    sales_html = export_interactive_html(
        clean(make_sample_sales())).decode()
    assert '"currencySymbol": "₹"' in sales_html
    ticket_html = export_interactive_html(
        clean(make_sample_tickets())).decode()
    assert "failures" in ticket_html
    assert "High priority share" in ticket_html
