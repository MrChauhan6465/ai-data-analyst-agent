"""End-to-end audit regressions (2026-12-21 stakeholder review).

Built from the user's orders.csv shape: List Price / cost price /
Quantity / Discount Percent, no Sales column, ID + postal columns,
junk Ship Mode values. The exported dashboard he sent showed only
Quantity charts; Q&A crashed or answered the wrong measure.
"""
import io
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

import numpy as np
import openpyxl
import pandas as pd

from src.agent import answer_question
from src.analyzer import clean, format_number, profile
from src.dashboard import bullet_insights, dashboard_charts, dashboard_kpis
from src.html_dashboard import export_interactive_html
from src.ml_models import anomaly_detection, detect_drivers
from src.report import build_report_data, export_excel, export_pdf


def orders_df(rows=2400):
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-01-01", periods=730, freq="D")
    cats = rng.choice(["Technology", "Furniture", "Office Supplies"], rows)
    price = np.where(cats == "Technology", 300, np.where(
        cats == "Furniture", 200, 50)) * rng.uniform(0.5, 1.5, rows)
    return clean(pd.DataFrame({
        "Order Id": [f"ORD-{i}" for i in range(rows)],
        "Order Date": rng.choice(dates, rows),
        "Ship Mode": rng.choice(
            ["Standard Class", "First Class", "unknown"], rows,
            p=[0.7, 0.29, 0.01]),
        "Segment": rng.choice(["Consumer", "Corporate", "Home Office"], rows),
        "Country": "United States",
        "City": rng.choice(["New York City", "Los Angeles", "Seattle"], rows),
        "State": rng.choice(["California", "New York", "Texas"], rows),
        "Postal Code": rng.integers(10000, 99999, rows),
        "Region": rng.choice(["West", "East", "Central", "South"], rows),
        "Product Id": [f"P-{i % 50}" for i in range(rows)],
        "Category": cats,
        "Sub Category": rng.choice(["Phones", "Chairs", "Binders"], rows),
        "cost price": price * 0.9,
        "List Price": price,
        "Quantity": rng.integers(1, 6, rows),
        "Discount Percent": rng.choice([0, 2, 5], rows),
    }))


class TestStakeholderDashboard(unittest.TestCase):
    def setUp(self):
        self.df = orders_df()

    def test_ids_are_not_measures(self):
        prof = profile(self.df)
        for col in ("Order Id", "Postal Code", "Product Id"):
            self.assertIn(col, prof.id_cols)
            self.assertNotIn(col, prof.numeric_cols)

    def test_kpi_cards_varied_and_indian_grouping(self):
        labels = [c["label"] for c in dashboard_kpis(self.df)]
        self.assertEqual(labels[:6], ["Orders", "Total Sales*",
                                      "Total Profit*", "Profit margin",
                                      "Avg order value", "Weighted avg discount"])
        self.assertEqual(format_number(11079328), "1,10,79,328")

    def test_charts_varied_measures_no_quantity_only(self):
        charts = dashboard_charts(self.df)
        self.assertEqual(len(charts), 8)
        titles = " | ".join(c["title"] for c in charts)
        for expected in ("Sales* by Category", "Profit* by Category",
                         "Profit margin %", "Weighted avg discount %",
                         "Orders by Segment"):
            self.assertIn(expected, titles)
        self.assertNotIn("Ship Mode", titles)
        measures = {c["measure"] for c in charts}
        self.assertGreaterEqual(len(measures), 3)
        aggregations = {c["aggregation"] for c in charts}
        self.assertTrue({"sum", "ratio", "weighted_mean", "count"} <= aggregations)

    def test_bullets_do_not_headline_trivial_issues(self):
        bullets = bullet_insights(self.df)
        wrong = " ".join(bullets["wrong"]).lower()
        self.assertNotIn("outlier", wrong)
        self.assertNotIn("fix missing", " ".join(bullets["actions"]).lower())


class TestQaRegressions(unittest.TestCase):
    def setUp(self):
        self.df = orders_df()

    def test_discount_does_not_crash_or_sum_percents(self):
        ans = answer_question("discount by category", self.df)
        self.assertIn("Weighted average discount", ans.text)
        self.assertIn("%", ans.text)

    def test_margin_ranking(self):
        ans = answer_question("which segment has highest profit margin?",
                              self.df)
        self.assertIn("margin", ans.text.lower())
        self.assertIn("%", ans.text)

    def test_cities_plural_and_orders_count(self):
        ans = answer_question("top 3 cities by sales", self.df)
        self.assertIn("City", ans.text)
        ans = answer_question("how many orders by ship mode?", self.df)
        self.assertIn("orders", ans.text.lower())
        self.assertNotIn("unknown", ans.text.lower())

    def test_year_filter_and_compare(self):
        total = answer_question("total sales", self.df).text
        y2023 = answer_question("total sales in 2023", self.df).text
        self.assertNotEqual(total, y2023)
        self.assertIn("2023", y2023)
        compare = answer_question("compare sales 2022 vs 2023", self.df)
        self.assertIn("2022", compare.text)
        self.assertIn("2023", compare.text)

    def test_per_order_per_unit(self):
        self.assertIn("order value", answer_question(
            "sales per order by segment", self.df).text.lower())
        self.assertIn("per unit", answer_question(
            "profit per unit by category", self.df).text.lower())

    def test_west_region_no_false_state_filter(self):
        ans = answer_question("sales in West region", self.df)
        self.assertIn("Region = West", ans.text)
        self.assertNotIn("West Virginia", ans.text)

    def test_gibberish_clarifies(self):
        ans = answer_question("what is the weather today?", self.df)
        self.assertIn("could not match", ans.text.lower())

    def test_loss_making_groups(self):
        ans = answer_question("loss making sub categories", self.df)
        self.assertIn("loss", ans.text.lower())


class TestExportsAndModels(unittest.TestCase):
    def setUp(self):
        self.df = orders_df(800)

    def test_html_export_aggregation_specs(self):
        html = export_interactive_html(self.df).decode()
        self.assertIn('"aggregation": "ratio"', html)
        self.assertIn('"aggregation": "weighted_mean"', html)
        self.assertIn('"aggregation": "count"', html)
        self.assertIn("Sales* by Category", html)
        self.assertNotIn('"measure": "Quantity", "groupBy": "Category"',
                         html.replace(" ", ""))

    def test_report_labels_and_sheets(self):
        data = build_report_data(self.df)
        self.assertTrue(export_pdf(data).startswith(b"%PDF"))
        wb = openpyxl.load_workbook(io.BytesIO(export_excel(data)))
        self.assertIn("Dashboard Data", wb.sheetnames)
        self.assertEqual(wb["KPIs"]["A2"].value, "Orders")

    def test_no_leaky_drivers_or_id_anomaly_features(self):
        self.assertEqual(detect_drivers(self.df, "Sales (derived)"), [])
        summary = anomaly_detection(self.df)["summary"]
        self.assertNotIn("Postal Code", summary)
        self.assertNotIn("Order Id", summary)


if __name__ == "__main__":
    unittest.main()
