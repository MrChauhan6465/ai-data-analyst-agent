"""Regression tests from Q&A tester report (generic, any dataset).

Refuse-don't-substitute, binary/percent KPI mean, negation, median,
date range, -wise, unique count, share %, multiword places,
compare-years-asked, forecast None guard.
"""
import unittest

import pandas as pd

from src.agent import answer_question, parse_question, unsupported_reason


def sales_df():
    return pd.DataFrame({
        "date": pd.to_datetime(["2022-01-05", "2022-06-05", "2023-01-05",
                                "2023-06-05", "2023-12-05", "2022-12-05"]),
        "region": ["West", "East", "West", "New York", "West", "East"],
        "state": ["West Virginia", "Ohio", "California", "New York",
                  "California", "Ohio"],
        "city": ["New York City", "Columbus", "Los Angeles",
                 "New York City", "San Francisco", "Columbus"],
        "category": ["Tech", "Tech", "Furniture", "Tech",
                     "Furniture", "Tech"],
        "sales": [100, 200, 300, 400, 500, 600],
        "profit": [10, 20, 30, 40, 50, 60],
        "quantity": [1, 2, 3, 4, 5, 6],
        "customer": ["A", "B", "A", "C", "B", "A"],
    })


def tickets_df():
    return pd.DataFrame({
        "date": pd.to_datetime(["2023-01-01", "2023-01-02",
                                "2023-02-01", "2023-02-02"]),
        "team": ["A", "A", "B", "B"],
        "rca_correct": [1, 0, 1, 1],
        "sla_met": [1, 1, 0, 1],
        "accuracy_pct": [90, 80, 100, 70],
    })


class TestRefuseDontSubstitute(unittest.TestCase):
    def setUp(self):
        self.df = sales_df()

    def test_unsupported_entity_refused(self):
        ans = answer_question("top 3 salesperson", self.df)
        self.assertEqual(ans.intent.aggregation, "unsupported")
        self.assertIn("no 'salesperson' column", ans.text)
        self.assertNotIn("Category", ans.text.split("Breakdowns")[0])

    def test_unsupported_measure_refused(self):
        ans = answer_question("total salary", self.df)
        self.assertIn("no 'salary' measure", ans.text)
        self.assertNotIn("2,100", ans.text)

    def test_unsupported_filter_value_refused(self):
        for q in ("sales for Rahul", "sales in Mumbai",
                  "sales for 'Zzzzz'"):
            ans = answer_question(q, self.df)
            self.assertEqual(ans.intent.aggregation, "unsupported", q)
            self.assertNotIn("2,100", ans.text, q)

    def test_supported_still_answers(self):
        self.assertIsNone(unsupported_reason("total sales by region",
                                             self.df))
        self.assertIn("2,100", answer_question("total sales",
                                               self.df).text)


class TestRateKpiMeanNotSum(unittest.TestCase):
    def setUp(self):
        self.df = tickets_df()

    def test_binary_total_is_percent_mean(self):
        ans = answer_question("total rca_correct", self.df)
        self.assertIn("75.0%", ans.text)

    def test_binary_by_group_is_percent(self):
        ans = answer_question("rca_correct by team", self.df)
        self.assertIn("100.0%", ans.text)
        self.assertNotIn("with 2", ans.text)

    def test_percent_column_not_summed(self):
        ans = answer_question("total accuracy_pct", self.df)
        self.assertIn("85.0%", ans.text)
        self.assertNotIn("340", ans.text)

    def test_accuracy_and_sla_pick_right_column(self):
        self.assertIn("Accuracy", answer_question(
            "accuracy by team", self.df).text)
        self.assertIn("Sla Met", answer_question(
            "sla by team", self.df).text)
        self.assertIn("75.0%", answer_question(
            "total sla_met", self.df).text)

    def test_highest_accuracy_is_average_rate(self):
        ans = answer_question("which team has highest accuracy", self.df)
        self.assertIn("85.0%", ans.text)


class TestNegationMedianWiseUniqueShare(unittest.TestCase):
    def setUp(self):
        self.df = sales_df()

    def test_negation_excludes(self):
        for q in ("total sales excluding West", "sales not in West",
                  "sales other than Tech category"):
            ans = answer_question(q, self.df)
            self.assertIn("excluding", ans.text, q)
        self.assertIn("1,200", answer_question(
            "total sales excluding West", self.df).text)
        intent = parse_question("sales by region excluding West", self.df)
        self.assertEqual(intent.exclude_filters.get("region"), "West")
        self.assertEqual(intent.group_by, "region")

    def test_median(self):
        self.assertIn("350", answer_question("median sales",
                                             self.df).text)
        ans = answer_question("median sales by region", self.df)
        self.assertIn("Median Sales by Region", ans.text)
        self.assertEqual(ans.intent.aggregation, "median")

    def test_wise_grouping(self):
        for q in ("sales region-wise", "region wise sales",
                  "categorywise sales"):
            ans = answer_question(q, self.df)
            self.assertIn("by", ans.text, q)
            self.assertIsNotNone(ans.intent.group_by, q)

    def test_unique_count(self):
        self.assertIn("Unique Customer: 3", answer_question(
            "how many unique customers", self.df).text)
        ans = answer_question("unique customers by region", self.df)
        self.assertEqual(ans.intent.aggregation, "nunique")
        self.assertEqual(ans.intent.distinct_col, "customer")
        self.assertEqual(ans.intent.group_by, "region")
        self.assertIn("Unique City: 4", answer_question(
            "distinct cities", self.df).text)

    def test_share_percent(self):
        ans = answer_question("what percentage of sales is from West",
                              self.df)
        self.assertIn("42.9%", ans.text)
        self.assertIn("900 of 2,100", ans.text)
        ans = answer_question("share of sales by region", self.df)
        self.assertIn("42.9%", ans.text)
        self.assertAlmostEqual(float(ans.table["value"].sum()), 100.0,
                               places=0)


class TestMultiwordPlacesAndDates(unittest.TestCase):
    def setUp(self):
        self.df = sales_df()

    def test_multiword_longest_match_only(self):
        intent = parse_question("sales in New York City", self.df)
        self.assertEqual(intent.filters, {"city": "New York City"})
        intent = parse_question("sales in West Virginia", self.df)
        self.assertEqual(intent.filters, {"state": "West Virginia"})
        intent = parse_question("sales in West region", self.df)
        self.assertEqual(intent.filters, {"region": "West"})

    def test_date_ranges(self):
        for q in ("sales between 2023-01-01 and 2023-06-30",
                  "sales from Jan 2023 to Jun 2023",
                  "sales between January and June 2023"):
            ans = answer_question(q, self.df)
            self.assertIn("700", ans.text, q)
            self.assertEqual(ans.intent.date_from, "2023-01-01", q)
            self.assertEqual(ans.intent.date_to, "2023-06-30", q)

    def test_compare_years_asked(self):
        ans = answer_question("compare sales 2023 vs 2022", self.df)
        self.assertIn("1,200 in 2023", ans.text)
        self.assertIn("900 in 2022", ans.text)
        ans = answer_question("sales in 2022 vs 2023", self.df)
        self.assertIn("900 in 2022", ans.text)

    def test_compare_missing_year_refused(self):
        ans = answer_question("compare 2021 and 2023 sales", self.df)
        self.assertIn("not in this data", ans.text)
        self.assertIn("won't substitute", ans.text)


class TestForecastNoneGuard(unittest.TestCase):
    def test_zero_history_no_nan_or_none_text(self):
        rows = [{"date": pd.Timestamp(2023, 1, 1)
                 + pd.DateOffset(months=i), "sales": 0}
                for i in range(12)]
        ans = answer_question("predict next 3 months",
                              pd.DataFrame(rows))
        self.assertNotIn("nan%", ans.text.lower())
        self.assertNotIn("None%", ans.text)
        self.assertNotIn("None", ans.text)

    def test_forecast_unsupported_measure_refused(self):
        ans = answer_question("predict salary next 3 months", sales_df())
        self.assertEqual(ans.intent.aggregation, "unsupported")


if __name__ == "__main__":
    unittest.main()
