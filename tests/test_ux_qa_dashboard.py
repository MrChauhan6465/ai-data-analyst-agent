"""Industry-UX upgrade tests: entity Q&A, why-evidence, Hindi/Hinglish,
dashboard chart specs. Covers the exact user-test failures:
- "top 3 salesperson" grouped by product (first categorical column)
- "which product sold most and why?" returned only the grand total
"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.agent import answer_question, normalize_question, parse_question
from src.dashboard import dashboard_charts, dashboard_kpis
from src.planner import AgentMemory, rule_plan, run_agent


def ecommerce_df(rows=500, seed=1):
    """E-commerce shape like the user's test file (order_id first)."""
    random.seed(seed)
    prices = {"Handbag": 3000, "Shoes": 1500, "Watch": 5000}
    data = []
    for i in range(rows):
        product = random.choice(list(prices))
        qty = random.randint(1, 4)
        data.append({
            "date": pd.Timestamp("2026-01-01") + pd.DateOffset(days=i % 180),
            "order_id": f"ORD{i + 1001}",
            "product": product,
            "category": "Fashion",
            "region": random.choice(["North", "South", "East", "West"]),
            "salesperson": random.choice(["Rahul", "Priya", "Amit", "Sneha"]),
            "quantity": qty,
            "price": prices[product],
            "sales": qty * prices[product],
            "profit": qty * prices[product] * 0.2,
            "payment_method": random.choice(["UPI", "Card", "COD"]),
        })
    return pd.DataFrame(data)


class TestEntityQa(unittest.TestCase):
    def setUp(self):
        self.df = ecommerce_df()

    def test_top_3_salesperson_groups_by_salesperson_not_product(self):
        ans = answer_question("top 3 salesperson", self.df)
        self.assertEqual(ans.intent.group_by, "salesperson")
        self.assertEqual(len(ans.table), 3)
        self.assertIn("salesperson", ans.table.columns)
        expected_top = self.df.groupby("salesperson")["sales"].sum().idxmax()
        self.assertEqual(ans.table.iloc[0]["salesperson"], expected_top)
        self.assertIn(expected_top, ans.text)

    def test_top_n_other_entities(self):
        for question, column in [("top 2 region", "region"),
                                 ("top 3 products", "product"),
                                 ("top 2 payment_method", "payment_method"),
                                 ("top 3 seller", "salesperson")]:
            ans = answer_question(question, self.df)
            self.assertEqual(ans.intent.group_by, column, question)

    def test_which_product_sold_most_and_why_gives_evidence(self):
        ans = answer_question("which product sold most and why?", self.df)
        top_product = self.df.groupby("product")["sales"].sum().idxmax()
        self.assertIn(top_product, ans.text)
        self.assertIn("Why (evidence", ans.text)
        self.assertIn("orders", ans.text)
        self.assertIn("share", ans.text)
        self.assertIn("quantity", ans.text)
        # Table ranks products with evidence columns, not a bare total.
        for col in ("product", "orders", "sales", "quantity", "share_pct"):
            self.assertIn(col, ans.table.columns)
        self.assertEqual(ans.table.iloc[0]["product"], top_product)
        # Quantity leader is named too (may differ from sales leader).
        qty_top = self.df.groupby("product")["quantity"].sum().idxmax()
        self.assertIn(qty_top, ans.text)

    def test_worst_region_why(self):
        ans = answer_question("which region is worst and why", self.df)
        worst = self.df.groupby("region")["sales"].sum().idxmin()
        self.assertIn(worst, ans.text)
        self.assertIn("lowest", ans.text)

    def test_general_why_gives_evidence_not_bare_total(self):
        ans = answer_question("why is this happening?", self.df)
        self.assertIn("Why (evidence", ans.text)
        self.assertFalse(ans.table.empty)


class TestHindiHinglish(unittest.TestCase):
    def setUp(self):
        self.df = ecommerce_df()

    def test_normalize_keywords(self):
        q = normalize_question(
            "sabse zyada bikne wala product kaun sa hai aur kyun")
        self.assertIn("most", q)
        self.assertIn("which", q)
        self.assertIn("why", q)

    def test_hinglish_top_product_why(self):
        ans = answer_question(
            "sabse zyada bikne wala product kaun sa hai aur kyun", self.df)
        top_product = self.df.groupby("product")["sales"].sum().idxmax()
        self.assertIn(top_product, ans.text)
        self.assertIn("Why (evidence", ans.text)

    def test_devanagari_question(self):
        ans = answer_question("सबसे ज़्यादा बिकने वाला product कौन सा है और क्यों",
                              self.df)
        top_product = self.df.groupby("product")["sales"].sum().idxmax()
        self.assertIn(top_product, ans.text)

    def test_hinglish_top_salesperson(self):
        ans = answer_question("top 3 salesperson batao", self.df)
        self.assertEqual(ans.intent.group_by, "salesperson")
        self.assertEqual(len(ans.table), 3)

    def test_hindi_goal_plans_same_tools_as_english(self):
        hindi = [s.tool for s in rule_plan(
            "sales gir raha hai, agle 3 mahine ka prediction batao, "
            "kya karna chahiye", self.df)]
        english = [s.tool for s in rule_plan(
            "sales dropping why and predict next 3 months and what to do",
            self.df)]
        self.assertEqual(hindi, english)

    def test_agent_final_answer_has_no_profile_junk(self):
        run = run_agent("top 3 salesperson", self.df, AgentMemory())
        self.assertIn("Salesperson", run.final_answer)
        self.assertNotIn("Numeric:", run.final_answer)
        self.assertNotIn("Main measure", run.final_answer)


class TestDashboardSpecs(unittest.TestCase):
    def setUp(self):
        self.df = ecommerce_df()

    def test_charts_cover_all_breakdowns(self):
        charts = dashboard_charts(self.df)
        titles = " | ".join(c["title"] for c in charts)
        for expected in ("trend", "Product", "Region", "Salesperson",
                         "Payment Method", "Profit", "Quantity"):
            self.assertIn(expected, titles)
        # Identifier columns are never charted as categories.
        self.assertNotIn("order_id", titles)
        self.assertGreaterEqual(len(charts), 7)
        for chart in charts:
            self.assertFalse(chart["data"].empty, chart["title"])
            self.assertIn(chart["x"], chart["data"].columns)

    def test_kpi_cards(self):
        cards = dashboard_kpis(self.df)
        labels = [c["label"] for c in cards]
        self.assertIn("Total Sales", labels)
        self.assertIn("Total Profit", labels)
        self.assertIn("Total Quantity", labels)
        self.assertLessEqual(len(cards), 6)


if __name__ == "__main__":
    unittest.main()
