"""Regression tests from the user's real orders.csv (9,994 rows).

That file has List Price / cost price / Quantity / Discount Percent but
NO sales column. The agent used to pick Quantity as the main measure, so
"total sales" answered 37,873 (units) and the top category by "sales"
was wrong. Sales/Profit must be derived and labelled.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.agent import answer_question
from src.analyzer import clean, insights, pick_measure, profile
from src.dashboard import dashboard_charts, dashboard_kpis
from src.rca import find_kpi_column
from src.recommend import recommendations


def make_orders():
    return pd.DataFrame({
        "Order Date": ["2023-01-05", "2023-01-20", "2023-02-10",
                       "2023-02-15", "2023-03-01", "2023-03-20"],
        "Ship Mode": ["Standard Class", "unknown", "Standard Class",
                      "First Class", "Standard Class", "First Class"],
        "Category": ["Technology", "Office Supplies", "Technology",
                     "Furniture", "Office Supplies", "Technology"],
        "Region": ["West", "East", "West", "South", "East", "West"],
        "cost price": [80, 10, 80, 50, 10, 80],
        "List Price": [100, 20, 100, 60, 20, 100],
        "Quantity": [2, 10, 1, 3, 10, 1],
        "Discount Percent": [10, 0, 0, 0, 0, 0],
    })


class TestDerivedSales(unittest.TestCase):
    def setUp(self):
        self.df = clean(make_orders())

    def test_sales_and_profit_derived(self):
        self.assertIn("Sales (derived)", self.df.columns)
        self.assertIn("Profit (derived)", self.df.columns)
        # 180 + 200 + 100 + 180 + 200 + 100
        self.assertAlmostEqual(self.df["Sales (derived)"].sum(), 960.0)
        # sales - cost*qty: 20+100+20+30+100+20
        self.assertAlmostEqual(self.df["Profit (derived)"].sum(), 290.0)
        self.assertEqual(pick_measure(self.df), "Sales (derived)")

    def test_total_sales_question_uses_money_not_units(self):
        ans = answer_question("total sales", self.df)
        self.assertIn("960", ans.text)
        self.assertNotIn("27.00", ans.text)  # total quantity

    def test_top_category_by_sales_not_quantity(self):
        ans = answer_question("which category sold most and why?", self.df)
        self.assertIn("Office Supplies", ans.text)  # top by money
        self.assertIn("average list price", ans.text)  # not cost price

    def test_most_profitable_uses_profit(self):
        ans = answer_question("which region is most profitable?", self.df)
        self.assertIn("Profit*", ans.text)
        self.assertIn("East", ans.text)

    def test_dashboard_kpis_and_charts_use_sales(self):
        labels = [c["label"] for c in dashboard_kpis(self.df)]
        self.assertTrue(any("Sales*" in label for label in labels))
        self.assertTrue(any("Profit" in label for label in labels))
        titles = [c["title"] for c in dashboard_charts(self.df)]
        self.assertTrue(any("by Category" in t for t in titles))

    def test_insights_disclose_derivation(self):
        self.assertTrue(any("calculated" in line for line in insights(self.df)))

    def test_discount_percent_is_not_a_kpi(self):
        col, _ = find_kpi_column(self.df)
        self.assertNotEqual(col, "Discount Percent")

    def test_no_weakest_junk_or_close_segment(self):
        titles = [r["title"] for r in recommendations(self.df)]
        self.assertFalse(any("unknown" in t for t in titles))
        self.assertFalse(any("Ship Mode" in t for t in titles))

    def test_existing_sales_column_not_overwritten(self):
        df = make_orders()
        df["sales"] = 999
        out = clean(df)
        self.assertNotIn("Sales (derived)", out.columns)
        self.assertEqual(pick_measure(out), "sales")


if __name__ == "__main__":
    unittest.main()
