import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.analyzer import clean
from src.data_quality import data_quality
from src.ml_models import anomaly_detection, ml_forecast_comparison
from src.planner import AgentMemory, parse_llm_plan, rule_plan, run_agent
from src.report import build_report_data, export_excel, export_pdf
from src.sample_data import make_sample_sales, make_sample_tickets


class TestPlannerAgent(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_multi_step_goal_combines_tools(self):
        run = run_agent("sales dropping why and predict next 3 months and what to do",
                        self.df, AgentMemory())
        tools = [s.tool for s in run.plan]
        self.assertEqual(tools[0], "profile")
        for expected in ("insight", "recommend", "ml_forecast"):
            self.assertIn(expected, tools)
        self.assertTrue(all(t["status"] == "done" for t in run.trace))
        self.assertIn("Best:", run.final_answer)

    def test_memory_remembers_measure_and_history(self):
        memory = AgentMemory()
        run_agent("total sales by region", self.df, memory)
        run_agent("predict next 3 months", self.df, memory)
        self.assertEqual(len(memory.history), 2)
        self.assertEqual(memory.last_measure, "sales")

    def test_rca_goal_on_ticket_data(self):
        run = run_agent("why did RCA drop and what to do",
                        clean(make_sample_tickets()), AgentMemory())
        self.assertIn("rca", [s.tool for s in run.plan])
        self.assertIn("Billing", run.final_answer)

    def test_report_goal_plan(self):
        tools = [s.tool for s in rule_plan("full analysis report dashboard", self.df)]
        for expected in ("profile", "data_quality", "kpi", "chart", "insight"):
            self.assertIn(expected, tools)

    def test_llm_plan_validation_rejects_unknown_tools(self):
        self.assertIsNone(parse_llm_plan(
            '{"steps":[{"tool":"hack_the_planet","reason":"x"}]}'))
        plan = parse_llm_plan(
            '{"steps":[{"tool":"profile","reason":"a"},{"tool":"kpi","reason":"b"}]}')
        self.assertEqual([s.tool for s in plan], ["profile", "kpi"])
        self.assertIsNone(parse_llm_plan("not json"))


class TestMlAndAnomaly(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_ml_comparison_vs_baseline(self):
        result = ml_forecast_comparison(self.df, horizon=3)
        self.assertTrue(result["ok"], result.get("reason"))
        models = set(result["comparison"]["model"])
        self.assertIn("Baseline trend", models)
        self.assertTrue(any("Random Forest" in m for m in models))
        self.assertTrue(any("Neural Net" in m for m in models))
        scored = result["comparison"].dropna(subset=["backtest_mape_pct"])
        self.assertEqual(result["best_model"],
                         scored.loc[scored["backtest_mape_pct"].idxmin(), "model"])
        self.assertEqual(len(result["forecast"]), 3)

    def test_leaderboard_all_models_sorted_winner_first(self):
        result = ml_forecast_comparison(self.df, horizon=3)
        self.assertTrue(result["ok"], result.get("reason"))
        board = result["comparison"]
        models = set(board["model"])
        for expected in ("Baseline trend", "Linear Regression", "Ridge",
                         "XGBoost (ML)"):
            self.assertIn(expected, models)
        self.assertTrue(any("Random Forest" in m for m in models))
        self.assertTrue(any("Gradient Boosting" in m for m in models))
        self.assertTrue(any("Neural Net" in m for m in models))
        scored = board.dropna(subset=["backtest_mape_pct"])
        # Leaderboard sorted by MAPE ascending, rank 1 is the winner.
        self.assertEqual(list(scored["backtest_mape_pct"]),
                         sorted(scored["backtest_mape_pct"]))
        self.assertEqual(list(scored["rank"]), list(range(1, len(scored) + 1)))
        self.assertEqual(board.iloc[0]["model"], result["best_model"])
        self.assertTrue(bool(board.iloc[0]["winner"]))
        self.assertEqual(int(board["winner"].sum()), 1)
        self.assertIn("backtest_rmse", board.columns)
        # XGBoost either scored or honestly marked skipped (fallback).
        xgb = board[board["model"] == "XGBoost (ML)"].iloc[0]
        if pd.isna(xgb["backtest_mape_pct"]):
            self.assertIn("skipped", xgb["note"])

    def test_xgboost_missing_fallback(self):
        # Simulate xgboost not installed: row skipped, others still scored.
        import builtins
        from unittest import mock
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "xgboost":
                raise ImportError("No module named 'xgboost'")
            return real_import(name, *args, **kwargs)

        import sys
        from src import ml_models as _ml
        _ml._ML_CACHE.clear(); _ml._COMPARISON_CACHE.clear()
        for _m in [m for m in list(sys.modules)
                   if m == "xgboost" or m.startswith("xgboost.")]:
            sys.modules.pop(_m, None)
        with mock.patch("builtins.__import__", side_effect=fake_import):
            result = ml_forecast_comparison(self.df, horizon=3)
        self.assertTrue(result["ok"], result.get("reason"))
        board = result["comparison"]
        xgb = board[board["model"] == "XGBoost (ML)"].iloc[0]
        self.assertTrue(pd.isna(xgb["backtest_mape_pct"]))
        self.assertIn("skipped", xgb["note"])
        self.assertGreaterEqual(
            board["backtest_mape_pct"].notna().sum(), 5)
        self.assertNotEqual(result["best_model"], "XGBoost (ML)")

    def test_ml_honest_on_short_history(self):
        small = self.df[self.df["date"] >= self.df["date"].max() - pd.DateOffset(months=3)]
        self.assertFalse(ml_forecast_comparison(small)["ok"])

    def test_anomaly_detection(self):
        result = anomaly_detection(self.df)
        self.assertTrue(result["ok"], result.get("reason"))
        self.assertGreater(result["anomaly_count"], 0)
        self.assertLessEqual(len(result["table"]), 10)


class TestDataQualityAndReport(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_quality_score_and_issues(self):
        dq = data_quality(self.df)
        self.assertTrue(0 <= dq["score"] <= 100)
        dirty = self.df.copy()
        dirty.loc[dirty.index[:50], "sales"] = None
        dirty = pd.concat([dirty, dirty.head(20)], ignore_index=True)
        dirty_dq = data_quality(dirty)
        self.assertLess(dirty_dq["score"], dq["score"])
        self.assertGreater(dirty_dq["missing_cells"], 0)
        self.assertGreater(dirty_dq["duplicate_rows"], 0)

    def test_export_pdf_and_excel(self):
        run = run_agent("predict next 3 months", self.df, AgentMemory())
        data = build_report_data(self.df, agent_run=run)
        pdf = export_pdf(data)
        excel = export_excel(data)
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertTrue(excel.startswith(b"PK"))  # xlsx is a zip
        self.assertGreater(len(pdf), 3000)
        self.assertGreater(len(excel), 3000)


if __name__ == "__main__":
    unittest.main()
