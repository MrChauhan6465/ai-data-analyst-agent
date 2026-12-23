import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.analyzer import clean
from src.ml_models import ml_forecast_comparison
from src.sample_data import make_complex_sales


class TestComplexSales(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = make_complex_sales(months=60, seed=42)

    def test_complex_data_shape_and_label(self):
        df = self.df
        self.assertEqual(df["date"].dt.to_period("M").nunique(), 60)
        self.assertEqual(set(df["source"]), {"synthetic_complex_sample"})
        self.assertEqual(df["region"].nunique(), 4)
        for col in ("marketing_spend", "discount_pct", "price_index",
                    "competitor_pressure", "temperature", "holiday_flag",
                    "sales", "profit"):
            self.assertIn(col, df.columns)
        self.assertTrue((df["sales"] > 0).all())
        # Deterministic with the same seed.
        again = make_complex_sales(months=60, seed=42)
        pd.testing.assert_frame_equal(df, again)

    def test_complex_leaderboard_all_models(self):
        result = ml_forecast_comparison(clean(self.df), horizon=3,
                                        measure="sales")
        self.assertTrue(result["ok"], result.get("reason"))
        board = result["comparison"]
        self.assertEqual(len(board), 8)  # 7 models + seasonal-naive benchmark
        scored = board.dropna(subset=["backtest_mape_pct"])
        self.assertGreaterEqual(len(scored), 6)  # XGBoost may be skipped
        self.assertEqual(list(scored["backtest_mape_pct"]),
                         sorted(scored["backtest_mape_pct"]))
        self.assertEqual(board.iloc[0]["model"], result["best_model"])
        self.assertEqual(int(board["winner"].sum()), 1)
        # With 60 months the neural net must actually run (not skipped)
        # and beat the naive baseline on this complex pattern.
        mlp = board[board["model"].str.contains("Neural Net")].iloc[0]
        baseline = board[board["model"] == "Baseline trend"].iloc[0]
        self.assertTrue(pd.notna(mlp["backtest_mape_pct"]))
        self.assertLess(mlp["backtest_mape_pct"],
                        baseline["backtest_mape_pct"])


if __name__ == "__main__":
    unittest.main()
