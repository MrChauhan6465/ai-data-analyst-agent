"""Driver features (lagged, no leakage) + LLM free-form Q&A fallback."""
import io
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.agent import Intent
from src.analyzer import clean
from src.llm_qa import answer_question_smart, parse_llm_intent
from src.ml_models import (_training_matrix, detect_drivers,
                           ml_forecast_comparison, monthly_drivers)
from src.sample_data import make_complex_sales, make_sample_sales


class TestDriverFeatures(unittest.TestCase):
    def test_detects_drivers_not_outcomes(self):
        df = clean(make_complex_sales(months=24, seed=42))
        drivers = detect_drivers(df, "sales")
        for expected in ("marketing_spend", "discount_pct", "price_index",
                         "competitor_pressure", "temperature", "holiday_flag"):
            self.assertIn(expected, drivers)
        self.assertNotIn("sales", drivers)
        self.assertNotIn("profit", drivers)  # outcome, would leak

    def test_no_drivers_in_simple_sample(self):
        df = clean(make_sample_sales())
        self.assertEqual(detect_drivers(df, "sales"), [])
        result = ml_forecast_comparison(df, horizon=3)
        self.assertTrue(result["ok"], result.get("reason"))
        self.assertEqual(result["drivers_used"], [])

    def test_training_matrix_uses_lagged_driver_only(self):
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        months = [1, 2, 3, 4, 5]
        driver = {"marketing_spend": [100.0, 200.0, 300.0, 400.0, 500.0]}
        X, y = _training_matrix(values, months, driver)
        # Row predicting month index 3 (value 40) must carry driver of
        # month index 2 (=300), never same-month driver (=400).
        self.assertEqual(X[0][-1], 300.0)
        self.assertEqual(X[1][-1], 400.0)
        self.assertEqual(list(y), [40.0, 50.0])

    def test_monthly_drivers_aligned_and_aggregated(self):
        df = clean(make_complex_sales(months=24, seed=42))
        # Dynamic sample window: derive history months from the data.
        hist_months = pd.date_range(
            df["date"].min().replace(day=1) + pd.offsets.MonthEnd(0),
            periods=24, freq="ME")
        series = monthly_drivers(df, ["marketing_spend", "discount_pct"],
                                 hist_months)
        self.assertEqual(len(series["marketing_spend"]), 24)
        self.assertEqual(len(series["discount_pct"]), 24)
        self.assertTrue(all(v > 0 for v in series["marketing_spend"]))

    def test_complex_forecast_uses_drivers_and_beats_old_winner(self):
        df = clean(make_complex_sales(months=60, seed=42))
        result = ml_forecast_comparison(df, horizon=3, measure="sales")
        self.assertTrue(result["ok"], result.get("reason"))
        self.assertIn("marketing_spend", result["drivers_used"])
        self.assertIn("lagged", result["limits"])
        self.assertIn("carried forward", result["limits"])
        # With lagged drivers the winner must beat the old no-driver
        # complex winner (Ridge 8.99% MAPE) on the same backtest.
        self.assertLess(result["best_mape_pct"], 8.99)
        self.assertEqual(len(result["forecast"]), 3)


class TestLlmQa(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_parse_llm_intent_validates_columns_and_values(self):
        intent = parse_llm_intent(
            '{"aggregation":"sum","measure":"sales",'
            '"filters":{"salesperson":"Rahul"},"group_by":null,'
            '"last_n_months":5,"top_n":null,"trend":true}', self.df)
        self.assertIsInstance(intent, Intent)
        self.assertEqual(intent.filters["salesperson"], "Rahul Sharma")
        self.assertEqual(intent.last_n_months, 5)
        # Hallucinated column / value / aggregation -> rejected (fallback).
        self.assertIsNone(parse_llm_intent(
            '{"aggregation":"sum","measure":"nope"}', self.df))
        self.assertIsNone(parse_llm_intent(
            '{"aggregation":"sum","filters":{"salesperson":"Zzzqqq"}}',
            self.df))
        # Median is a supported aggregation now (tester regressions).
        self.assertIsInstance(parse_llm_intent(
            '{"aggregation":"median","measure":"sales"}', self.df), Intent)
        self.assertIsNone(parse_llm_intent(
            '{"aggregation":"mode","measure":"sales"}', self.df))
        self.assertIsNone(parse_llm_intent("not json", self.df))
        self.assertEqual(parse_llm_intent('{"special":"forecast"}', self.df),
                         "forecast")
        self.assertIsNone(parse_llm_intent('{"special":"hack"}', self.df))

    def test_no_key_falls_back_to_rule_parser(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            ans = answer_question_smart("total sales by region", self.df)
        self.assertEqual(ans.source, "rule")
        self.assertIn("by Region", ans.text)

    def test_llm_path_executes_with_pandas_numbers(self):
        # Mock the HTTP call: LLM returns an Intent JSON; the number in
        # the answer must equal a manual Pandas calculation.
        payload = {"choices": [{"message": {"content": json.dumps({
            "aggregation": "sum", "measure": "sales",
            "filters": {"region": "West"}, "group_by": None,
            "last_n_months": None, "top_n": None, "trend": False})}}]}

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        env = {"LLM_API_KEY": "test-key-not-real"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("src.llm_qa.urllib.request.urlopen",
                           return_value=FakeResponse(
                               json.dumps(payload).encode())):
            ans = answer_question_smart(
                "how much did the western side bring in overall?", self.df)
        expected = float(self.df[self.df["region"] == "West"]["sales"].sum())
        self.assertEqual(ans.source, "llm")
        self.assertIn("3,72,46,200", ans.text)  # Indian grouping

    def test_llm_failure_falls_back_to_rule(self):
        env = {"LLM_API_KEY": "test-key-not-real"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("src.llm_qa.urllib.request.urlopen",
                           side_effect=OSError("network down")):
            ans = answer_question_smart("total sales by region", self.df)
        self.assertEqual(ans.source, "rule")
        self.assertIn("by Region", ans.text)


if __name__ == "__main__":
    unittest.main()
