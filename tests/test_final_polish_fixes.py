"""Remaining localhost-review fixes (2026-12-23 final polish)."""
import pandas as pd
import pytest

from src.agent import answer_question
from src.charts import build_chart
from src.forecast import forecast
from src.ml_models import ml_forecast_comparison
from src.privacy import clear_derived
from src.sample_data import (make_sample_customers, make_sample_sales,
                             make_sample_stocks, make_sample_survey)


def test_stocks_headline_reconciles_per_symbol():
    fc = forecast(make_sample_stocks(), horizon=3, measure="close")
    assert fc["ok"]
    eb = fc["entity_breakdown"]
    assert set(eb["symbol"]) == {"ALPHA", "BETA", "GAMMA"}
    assert "_preds" not in eb.columns
    # Headline end level / average = mean of per-symbol rows.
    assert fc["total_predicted"] == pytest.approx(
        eb["forecast_end_level"].mean(), abs=2)
    assert fc["average_predicted"] == pytest.approx(
        eb["forecast_average"].mean(), abs=2)
    note = fc["aggregation_note"]
    assert "mean across 3 symbol" in note
    for name in ("ALPHA", "BETA", "GAMMA"):
        assert name in note
    assert "reconciles" in note


def test_stale_qa_cleared_on_dataset_switch():
    state = {"qa_answer": object(), "qa_dataset_id": ("old", None),
             "agent_run": object(), "agent_dataset_id": ("old", None),
             "dashboard_df": object(), "dashboard_name": "old"}
    clear_derived(state)
    assert "qa_answer" not in state
    assert "agent_run" not in state
    assert "qa_dataset_id" not in state
    assert "agent_dataset_id" not in state
    # App source: every sample branch clears derived + guard exists.
    app = open("app.py", encoding="utf-8").read()
    for kind in ("Epidemic", "Stocks", "Weather", "Survey"):
        branch = app.split(f'sample_kind.startswith("{kind}")')[1][:200]
        assert "clear_derived" in branch, kind
    assert 'st.session_state.get("qa_dataset_id") != _dataset_id' in app
    assert 'st.session_state.get("agent_dataset_id") != _dataset_id' in app


def test_survey_respondents_no_share_donut():
    ans = answer_question(
        "which age group has highest satisfaction", make_sample_survey())
    assert "respondents" in ans.table.columns
    assert "orders" not in ans.table.columns
    assert "share_pct" not in ans.table.columns
    assert "respondents" in ans.text
    assert ans.chart["purpose"] == "ranking"


def test_sales_evidence_still_orders_and_share():
    ans = answer_question(
        "Which region has the highest total sales and how much?",
        make_sample_sales())
    assert "orders" in ans.table.columns
    assert "share_pct" in ans.table.columns
    assert ans.chart["purpose"] == "share"


def test_tie_is_not_a_winner():
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=18, freq="MS"),
        "sales": [1000] * 18})
    ml = ml_forecast_comparison(df, horizon=3, measure="sales")
    assert ml["tied"] is True
    assert int(ml["comparison"]["winner"].sum()) == 0
    assert ml["comparison"]["tied"].sum() >= 2
    assert "no clear winner" in ml["summary"]
    assert "Seasonal naive" in ml["best_model"]  # simplest selected


def test_sample_forecast_months_are_future():
    today = pd.Timestamp.today().normalize()
    for df, date_col in ((make_sample_sales(), "date"),
                         (make_sample_customers(), "order_date")):
        assert df[date_col].max() >= today.replace(day=1)
        fc = forecast(df, horizon=3, measure="sales")
        assert fc["ok"]
        first = pd.Period(fc["forecast"]["month"].iloc[0], freq="M")
        assert first > pd.Period(today, freq="M")


def test_donut_legend_below_not_side():
    fig = build_chart(
        pd.DataFrame({"region": ["South", "North", "East"],
                      "sales": [420, 300, 200]}),
        "region", "sales", "Donut")
    assert fig.layout.legend.orientation == "h"
    assert fig.layout.legend.y < 0
    assert fig.layout.margin.b >= 80
    assert fig.layout.margin.l >= 100 and fig.layout.margin.r >= 100
