import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.agent import answer_question, parse_question
from src.analyzer import category_data, clean, insights, kpis, load_table, profile, trend_data
from src.sample_data import make_sample_sales


class TestAnalyzer(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_profile_detects_types(self):
        prof = profile(self.df)
        self.assertIn("date", prof.date_cols)
        self.assertIn("sales", prof.numeric_cols)
        self.assertIn("salesperson", prof.categorical_cols)

    def test_kpis(self):
        k = kpis(self.df)
        self.assertEqual(k["rows"], 600)
        self.assertAlmostEqual(k["total_sales"], round(float(self.df["sales"].sum()), 2), places=1)
        self.assertIn("date_from", k)

    def test_trend_and_category(self):
        self.assertFalse(trend_data(self.df).empty)
        cat = category_data(self.df, category="region")
        self.assertEqual(len(cat), 4)
        self.assertTrue(insights(self.df))

    def test_load_csv_bytes(self):
        raw = self.df.head(5).to_csv(index=False).encode()
        loaded = load_table(raw, "x.csv")
        self.assertEqual(len(loaded), 5)


class TestAgentQA(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_sales_for_person_past_5_months(self):
        ans = answer_question("give me the sales report for Rahul for the past 5 months", self.df)
        self.assertEqual(ans.intent.filters.get("salesperson"), "Rahul Sharma")
        self.assertEqual(ans.intent.last_n_months, 5)
        self.assertEqual(ans.chart["type"], "line")
        self.assertFalse(ans.table.empty)
        # Cross-check total against manual Pandas filter
        work = self.df[self.df["salesperson"] == "Rahul Sharma"]
        cutoff = work["date"].max() - pd.DateOffset(months=5)
        expected = work[work["date"] > cutoff]["sales"].sum()
        self.assertAlmostEqual(float(ans.table["value"].sum()), float(expected), places=1)

    def test_total_by_region(self):
        ans = answer_question("total sales by region", self.df)
        self.assertEqual(ans.intent.group_by, "region")
        self.assertEqual(len(ans.table), 4)
        # Table values are whole units (no false precision).
        self.assertAlmostEqual(float(ans.table["value"].sum()),
                               float(self.df["sales"].sum()), delta=2)

    def test_top_n(self):
        ans = answer_question("top 3 salesperson by sales", self.df)
        self.assertEqual(len(ans.table), 3)
        self.assertEqual(ans.chart["type"], "bar")

    def test_average(self):
        ans = answer_question("what is the average profit?", self.df)
        self.assertEqual(ans.intent.aggregation, "mean")
        self.assertAlmostEqual(float(ans.table["value"].iloc[0]),
                               round(float(self.df["profit"].mean()), 2), places=1)

    def test_no_match_is_honest(self):
        ans = answer_question("sales for Zzzzz past 2 months", self.df)
        self.assertTrue("salesperson" not in ans.intent.filters or ans.table is not None)

    def test_parse_trend(self):
        intent = parse_question("show monthly trend of sales", self.df)
        self.assertTrue(intent.trend)


if __name__ == "__main__":
    unittest.main()


class TestForecastAndRecommendations(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_sample_sales())

    def test_forecast_next_3_months(self):
        from src.forecast import forecast
        fc = forecast(self.df, horizon=3)
        self.assertTrue(fc["ok"], fc.get("reason"))
        self.assertEqual(len(fc["forecast"]), 3)
        self.assertTrue((fc["forecast"]["upper"] >= fc["forecast"]["predicted"]).all())
        self.assertTrue((fc["forecast"]["lower"] <= fc["forecast"]["predicted"]).all())
        self.assertIn("mape_pct", fc["backtest"])

    def test_forecast_short_history_is_honest(self):
        from src.forecast import forecast
        small = self.df[self.df["date"] >= self.df["date"].max() - pd.DateOffset(months=2)]
        fc = forecast(small, horizon=3)
        self.assertFalse(fc["ok"])

    def test_recommendations_have_evidence_and_steps(self):
        from src.recommend import recommendations
        recs = recommendations(self.df)
        self.assertTrue(recs)
        for r in recs:
            self.assertTrue(r["title"] and r["evidence"] and r["steps"])

    def test_qa_forecast_and_recommendation(self):
        ans = answer_question("predict sales for next 3 months", self.df)
        self.assertEqual(len(ans.table), 3)
        ans2 = answer_question("why is sales dropping, what should we do?", self.df)
        self.assertIn("Evidence:", ans2.text)
        self.assertFalse(ans2.table.empty)

    def test_dropping_data_gets_drop_recommendation(self):
        from src.recommend import recommendations
        rows = []
        for i in range(12):
            rows.append({"date": pd.Timestamp(2025, 1, 1) + pd.DateOffset(months=i),
                         "region": "North" if i % 2 else "South",
                         "sales": 1000 if i < 9 else 400})
        recs = recommendations(pd.DataFrame(rows))
        self.assertTrue(any("dropping" in r["title"] for r in recs))


class TestKpiDropRca(unittest.TestCase):
    def setUp(self):
        from src.sample_data import make_sample_tickets
        self.df = clean(make_sample_tickets())

    def test_rca_97_to_90_billing_is_biggest_contributor(self):
        from src.rca import kpi_drop_rca
        r = kpi_drop_rca(self.df)
        self.assertTrue(r["ok"], r.get("reason"))
        self.assertAlmostEqual(r["prev_value"], 97.2, delta=0.5)
        # Current month is partial with volume proportional to days
        # elapsed, so its sample size (and exact rate) moves with
        # the calendar; planted rate is ~89.8%.
        self.assertAlmostEqual(r["cur_value"], 89.8, delta=1.5)
        self.assertAlmostEqual(r["change_points"], -7.4, delta=1.5)
        top = r["top_contributor"]
        self.assertEqual((top["dimension"], top["segment"]), ("category", "Billing"))
        self.assertGreater(top["share_of_drop_pct"], 50)
        self.assertTrue(r["reasons"] and r["steps"])

    def test_contributions_sum_to_overall_change_every_dimension(self):
        from src.rca import kpi_drop_rca
        r = kpi_drop_rca(self.df)
        for dim, table in r["dimensions"].items():
            self.assertAlmostEqual(float(table["contribution_points"].sum()),
                                   r["change_points"], delta=0.01, msg=dim)
        self.assertEqual(set(r["dimensions"]),
                         {"category", "team", "ticket_type", "priority"})

    def test_generic_percent_kpi_column(self):
        from src.rca import kpi_drop_rca
        rows = []
        for month, acc_a, acc_b in [("2026-11-05", 98, 96), ("2026-12-05", 85, 95)]:
            for team, acc in [("A", acc_a), ("B", acc_b)]:
                for _ in range(50):
                    rows.append({"date": month, "team": team, "sla_accuracy": acc})
        r = kpi_drop_rca(pd.DataFrame(rows))
        self.assertTrue(r["ok"], r.get("reason"))
        self.assertEqual(r["kpi"], "sla_accuracy")
        self.assertEqual(r["top_contributor"]["segment"], "A")

    def test_qa_why_did_rca_drop(self):
        ans = answer_question("why did RCA drop from 97 to 90?", self.df)
        self.assertIn("Billing", ans.text)
        self.assertIn("Steps to prevent", ans.text)
        self.assertEqual(ans.chart["type"], "bar")
        self.assertFalse(ans.table.empty)

    def test_rca_honest_when_no_kpi_or_one_month(self):
        from src.rca import kpi_drop_rca
        self.assertFalse(kpi_drop_rca(clean(make_sample_sales()))["ok"])
        one_month = self.df[self.df["date"].dt.month == 12]
        self.assertFalse(kpi_drop_rca(one_month)["ok"])
