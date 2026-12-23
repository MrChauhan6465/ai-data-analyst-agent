"""Forecast any numeric measure, 12-month/next-year horizon, what-if.

Covers: Sales/Profit/Quantity selector (generic names), ANY numeric
measure on any dataset (sessions/temperature/conversion rate...),
rate measures averaged not summed, horizon capped at 12, Q&A
"profit next year" etc., planner measure+horizon, and what-if inputs
(hypothetical future month values / new data rows, driver overrides).
"""
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.agent import answer_question
from src.analyzer import clean
from src.forecast import (forecast, forecast_measures,
                          measure_aggregation, monthly_series,
                          parse_forecast_horizon)
from src.planner import run_agent
from src.sample_data import make_sample_sales


def generic_df(months=36, seed=7):
    """Non-sales dataset: sessions / conversion rate / temperature."""
    rng = np.random.default_rng(seed)
    starts = pd.date_range("2023-01-01", periods=months, freq="MS")
    marketing = 1000 + np.arange(months) * 50 + rng.normal(0, 50, months)
    rows = []
    for i, month in enumerate(starts):
        for day in range(10):
            rows.append({
                "date": month + pd.Timedelta(days=day),
                "sessions": int(500 + marketing[i] * 0.5
                                + rng.normal(0, 20)),
                "conversion_rate": float(np.clip(
                    3 + 0.01 * i + rng.normal(0, 0.2), 0, 100)),
                "temperature": float(25 + 5 * np.sin(i / 12 * 2 * np.pi)
                                     + rng.normal(0, 1)),
                "marketing_spend": float(marketing[i] / 10),
            })
    return pd.DataFrame(rows)


class TestForecastMeasures(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_sales_profit_quantity_first_then_any_numeric(self):
        self.assertEqual(forecast_measures(self.df)[:3],
                         ["sales", "profit", "quantity"])

    def test_any_dataset_any_numeric_measure(self):
        df = generic_df()
        measures = forecast_measures(df)
        for col in ("sessions", "conversion_rate", "temperature",
                    "marketing_spend"):
            self.assertIn(col, measures)
        for measure in measures:
            fc = forecast(df, horizon=12, measure=measure)
            self.assertTrue(fc["ok"], measure)
            self.assertEqual(len(fc["forecast"]), 12)
            self.assertIsNotNone(fc["total_predicted"])

    def test_rate_measures_averaged_not_summed(self):
        df = generic_df()
        self.assertEqual(measure_aggregation(df, "conversion_rate"),
                         "mean")
        self.assertEqual(measure_aggregation(df, "temperature"), "mean")
        self.assertEqual(measure_aggregation(df, "sessions"), "sum")
        hist = monthly_series(df, "temperature")
        # Monthly mean temperature ~25, never a 10-row sum ~250.
        self.assertTrue((hist["value"] < 60).all())
        fc = forecast(df, horizon=12, measure="temperature")
        self.assertEqual(fc["aggregation"], "mean")
        self.assertLess(fc["total_predicted"], 60)  # average, not sum

    def test_each_canonical_measure_forecasts_12_months(self):
        for measure in ("sales", "profit", "quantity"):
            fc = forecast(self.df, horizon=12, measure=measure)
            self.assertTrue(fc["ok"], measure)
            self.assertEqual(fc["measure"], measure)
            self.assertEqual(len(fc["forecast"]), 12)
            self.assertAlmostEqual(
                fc["total_predicted"],
                float(fc["forecast"]["predicted"].sum()), places=6)
            self.assertIn("next year", fc["period_label"])

    def test_horizon_capped_at_12(self):
        fc = forecast(self.df, horizon=24, measure="profit")
        self.assertEqual(fc["horizon"], 12)
        self.assertEqual(len(fc["forecast"]), 12)
        self.assertEqual(parse_forecast_horizon("next year"), 12)
        self.assertEqual(parse_forecast_horizon("next 24 months"), 12)
        self.assertEqual(parse_forecast_horizon("next month"), 1)
        self.assertEqual(parse_forecast_horizon("next 6 months"), 6)

    def test_negative_profit_not_clipped_to_zero(self):
        months = pd.date_range("2025-01-01", periods=7, freq="MS")
        df = pd.DataFrame({"date": months,
                           "profit": [100, 50, 0, -50, -100, -150, -200],
                           "sales": [1000] * 7})
        fc = forecast(df, horizon=3, measure="profit")
        self.assertTrue(fc["ok"])
        self.assertTrue((fc["forecast"]["predicted"] < 0).all())

    def test_percent_measure_bounded_and_decimal(self):
        df = generic_df()
        fc = forecast(df, horizon=12, measure="conversion_rate")
        self.assertTrue((fc["forecast"]["predicted"] <= 100).all())
        self.assertTrue((fc["forecast"]["predicted"] >= 0).all())
        # Decimals kept: a ~3.4% rate must not round to 3 or 4.
        self.assertTrue(any(abs(v - round(v)) > 0.01
                            for v in fc["forecast"]["predicted"]))


class TestForecastQa(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_profit_next_year(self):
        ans = answer_question("profit next year", self.df)
        self.assertEqual(ans.intent.measure, "profit")
        self.assertEqual(len(ans.table), 12)
        self.assertIn("Profit predicted total", ans.bullets[0])
        self.assertIn("next year", ans.bullets[0])

    def test_quantity_next_12_months(self):
        ans = answer_question("predict quantity next 12 months", self.df)
        self.assertEqual(ans.intent.measure, "quantity")
        self.assertEqual(len(ans.table), 12)

    def test_sales_next_month_is_one_month(self):
        ans = answer_question("sales next month", self.df)
        self.assertEqual(ans.intent.measure, "sales")
        self.assertEqual(len(ans.table), 1)

    def test_hindi_next_year_profit(self):
        ans = answer_question("agle saal munafa kitna hoga", self.df)
        self.assertEqual(ans.intent.measure, "profit")
        self.assertEqual(len(ans.table), 12)

    def test_any_measure_qa_generic_dataset(self):
        df = generic_df()
        ans = answer_question("predict temperature next year", df)
        self.assertEqual(ans.intent.measure, "temperature")
        self.assertEqual(len(ans.table), 12)
        self.assertIn("average", ans.bullets[0])

    def test_planner_goal_measure_and_horizon(self):
        run = run_agent("predict profit next year", self.df)
        step = next(s for s in run.plan if s.tool == "ml_forecast")
        self.assertEqual(step.params["horizon"], 12)
        self.assertEqual(step.params["measure"], "profit")
        self.assertIn("Profit", run.final_answer)
        self.assertIn("next year", run.final_answer)


class TestWhatIf(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())
        self.last_month = forecast(self.df, horizon=1)["history"][
            "month"].iloc[-1]
        self.next_label = (self.last_month
                           + pd.offsets.MonthBegin(1)).strftime("%Y-%m")

    def test_hypothetical_month_shifts_forecast(self):
        fc = forecast(self.df, horizon=3, measure="sales",
                      hypothetical={self.next_label: 99_999_999})
        self.assertTrue(fc["ok"])
        self.assertEqual(fc["forecast"]["month"].iloc[0],
                         (self.last_month
                          + pd.offsets.MonthBegin(2)).strftime("%Y-%m"))
        self.assertEqual(len(fc["hypothetical"]), 1)
        self.assertIn("What-if scenario", fc["limits"])

    def test_hypothetical_new_data_rows(self):
        rows = pd.DataFrame({
            "date": [self.last_month + pd.offsets.MonthBegin(1)],
            "sales": [5_000_000], "profit": [500_000],
            "quantity": [100], "salesperson": ["Rahul Sharma"],
            "region": ["North"], "product": ["Laptop"]})
        fc = forecast(self.df, horizon=3, measure="profit",
                      hypothetical=rows)
        self.assertTrue(fc["ok"])
        self.assertEqual(float(fc["hypothetical"]["value"].iloc[0]),
                         500_000)

    def test_hypothetical_past_or_gap_month_refused(self):
        fc = forecast(self.df, horizon=3,
                      hypothetical={"2020-01": 5})
        self.assertFalse(fc["ok"])
        self.assertIn("consecutive", fc["reason"])

    def test_driver_override_changes_driver_model_forecast(self):
        df = clean(pd.read_csv(os.path.join(
            os.path.dirname(__file__), "..", "data",
            "sample_complex_sales.csv")))
        base = forecast(df, horizon=6, measure="sales")
        what = forecast(df, horizon=6, measure="sales",
                        driver_overrides={
                            "marketing_spend": float(
                                df["marketing_spend"].max() * 5)})
        self.assertTrue(what["ok"])
        self.assertNotAlmostEqual(base["total_predicted"],
                                  what["total_predicted"], places=0)
        self.assertIn("What-if driver override", what["limits"])

    def test_unknown_driver_override_reported_ignored(self):
        df = clean(pd.read_csv(os.path.join(
            os.path.dirname(__file__), "..", "data",
            "sample_complex_sales.csv")))
        fc = forecast(df, horizon=3, measure="sales",
                      driver_overrides={"not_a_driver": 123})
        self.assertTrue(fc["ok"])
        self.assertIn("ignored", fc["limits"])


class TestForecastUi(unittest.TestCase):
    def test_selector_any_measure_slider_12_whatif(self):
        from streamlit.testing.v1 import AppTest
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        at = AppTest.from_file(app_path, default_timeout=120)
        at.session_state["dashboard_df"] = clean(make_sample_sales())
        at.session_state["dashboard_name"] = "Synthetic sales sample"
        at.session_state["page"] = "dashboard"
        at.run()
        self.assertFalse(at.exception, at.exception)
        selector = next(s for s in at.selectbox
                        if s.label == "Forecast measure")
        self.assertEqual(list(selector.options),
                         ["Sales", "Profit", "Quantity"])
        slider = next(s for s in at.slider
                      if "Forecast months" in s.label)
        self.assertEqual(slider.max, 12)
        # Switch measure + horizon to next year, page still renders.
        selector.set_value("profit")
        slider.set_value(12)
        at.run()
        self.assertFalse(at.exception, at.exception)
        metric_labels = [m.label for m in at.metric]
        self.assertTrue(any("Profit predicted total" in label
                            and "next year" in label
                            for label in metric_labels), metric_labels)


if __name__ == "__main__":
    unittest.main()
