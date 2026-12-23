"""P1/P2 regressions: sub-category margin/share routing, multi-part
compare, Hinglish YoY sign/language, margin donut->bar, year chart,
empty-question stale answer, forecast horizon advice, currency
units, dashboard filters. Generic synthetic data only.
"""
import unittest

import pandas as pd

from src.agent import answer_question
from src.charts import best_fit_chart_type
from src.dashboard import (apply_dashboard_filters, dashboard_charts,
                           dashboard_filter_columns)
from src.forecast import requested_forecast_months


def df():
    rows = []
    for year, mult in ((2022, 1.0), (2023, 1.5)):
        for month in range(1, 13):
            rows.append({
                "date": pd.Timestamp(year, month, 5),
                "category": "Tech", "sub category": "Phones",
                "region": "West", "sales": 100 * mult,
                "profit": 20 * mult, "quantity": 2})
            rows.append({
                "date": pd.Timestamp(year, month, 6),
                "category": "Home", "sub category": "Chairs",
                "region": "East", "sales": 200 * mult,
                "profit": 10 * mult, "quantity": 3})
    return pd.DataFrame(rows)


class TestSubCategoryMarginShare(unittest.TestCase):
    def test_hyphen_sub_category_margin_not_category_share(self):
        ans = answer_question(
            "which sub-category has highest margin share?", df())
        self.assertIn("Phones", ans.text)
        self.assertIn("profit margin", ans.text)
        self.assertNotIn("Share of Sales", ans.text)
        row = ans.table.iloc[0]
        # share_pct is sales share (33.3), not the margin (20.0)
        self.assertAlmostEqual(float(row["share_pct"]), 33.3, places=1)
        self.assertAlmostEqual(float(row["profit_margin_pct"]), 20.0,
                               places=1)

    def test_margin_by_sub_category(self):
        ans = answer_question("profit margin by sub category", df())
        self.assertIn("Phones", ans.text)
        self.assertIn("20.0%", ans.text)


class TestMultiPartCompare(unittest.TestCase):
    def test_sales_and_profit_both_answered(self):
        ans = answer_question("compare sales and profit 2022 vs 2023", df())
        self.assertIn("Sales", ans.text)
        self.assertIn("Profit", ans.text)
        self.assertEqual(len(ans.table), 2)
        self.assertEqual(ans.chart["y"], ["2022", "2023"])

    def test_by_category_both_measures_in_table(self):
        ans = answer_question(
            "compare 2022 and 2023 sales and profit by category", df())
        cols = " ".join(ans.table.columns)
        self.assertIn("Sales 2022", cols)
        self.assertIn("Profit 2023", cols)
        self.assertIn("Profit", ans.text)


class TestHinglishYoY(unittest.TestCase):
    def test_reversed_mention_still_positive_hinglish(self):
        ans = answer_question(
            "2023 me sales kitni badhi 2022 ke mukable?", df())
        self.assertIn("+50.0% badha", ans.text)
        self.assertIn("2022 me", ans.text)

    def test_pichhle_saal_ke_mukable_is_yoy_not_total(self):
        ans = answer_question(
            "pichhle saal ke mukable sales kitna badha?", df())
        self.assertIn("+50.0%", ans.text)
        self.assertNotIn("Total Sales", ans.text)


class TestMarginDonutAndYearChart(unittest.TestCase):
    def test_margin_best_fit_is_bar(self):
        data = pd.DataFrame({"category": ["A", "B", "C"],
                             "value": [20.0, 5.0, 9.0]})
        self.assertEqual(best_fit_chart_type(
            "category", data=data, x="category", y="value",
            purpose="share", value_format="percent"), "Bar")
        self.assertEqual(best_fit_chart_type(
            "category", data=data, x="category",
            y="profit_margin_pct", purpose="share"), "Bar")

    def test_dashboard_margin_chart_defaults_bar(self):
        margin = [c for c in dashboard_charts(df())
                  if "margin" in c["title"].lower()]
        self.assertTrue(margin)
        self.assertEqual(margin[0]["default_chart"], "Bar")

    def test_year_chart_labels_are_text(self):
        ans = answer_question("sales by year", df())
        self.assertEqual(list(ans.chart_table["year"]), ["2022", "2023"])
        self.assertTrue(all(isinstance(y, str)
                            for y in ans.chart_table["year"]))


class TestForecastHorizonAndCurrency(unittest.TestCase):
    def test_requested_months_uncapped(self):
        self.assertEqual(requested_forecast_months("next 24 months"), 24)
        self.assertEqual(requested_forecast_months("next 5 years"), 60)
        self.assertIsNone(requested_forecast_months("predict sales"))

    def test_over_12_months_warns_not_silent_clamp(self):
        ans = answer_question("predict next 24 months sales", df())
        self.assertIn("asked for 24 months", ans.text)
        self.assertIn("capped at 12", ans.text)
        self.assertIn("range", ans.text)

    def test_currency_not_silently_relabelled(self):
        ans = answer_question("total sales in dollars", df())
        self.assertIn("does not specify a currency", ans.text)
        self.assertIn("NOT converted USD", ans.text)

    def test_known_currency_no_conversion_note(self):
        data = df().rename(columns={"sales": "sales_usd"})
        ans = answer_question("total sales in dollars", data)
        self.assertIn("already labels amounts in USD", ans.text)


class TestDashboardFiltersAndEmpty(unittest.TestCase):
    def test_filter_columns_and_apply(self):
        data = df()
        cols = dashboard_filter_columns(data)
        self.assertIn("category", cols)
        out = apply_dashboard_filters(data, {"category": ["Tech"]})
        self.assertEqual(set(out["category"]), {"Tech"})
        out = apply_dashboard_filters(
            data, {}, date_range=("2023-01-01", "2023-12-31"))
        self.assertEqual(out["date"].dt.year.unique().tolist(), [2023])
        # empty selection = all values
        self.assertEqual(len(apply_dashboard_filters(
            data, {"category": []})), len(data))

    def test_empty_question_clarifies(self):
        ans = answer_question("   ", df())
        self.assertEqual(ans.intent.aggregation, "clarification")

    def test_app_clears_stale_on_empty(self):
        with open("app.py") as fh:
            src = fh.read()
        self.assertIn('st.session_state.pop("qa_answer", None)', src)
        self.assertIn('st.session_state.pop("agent_run", None)', src)
        self.assertIn("previous answer cleared", src)
        self.assertIn("apply_dashboard_filters", src)


if __name__ == "__main__":
    unittest.main()
