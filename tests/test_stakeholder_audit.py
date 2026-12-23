"""Stakeholder-audit regressions, generic across domains.

Orders-like, HR, ticket/SLA and plain sales datasets must all get:
single named winner forecast + interval + seasonal-naive benchmark,
YoY with category offsets, materiality-gated claims, definitions,
zero-axis/stable-color charts, donut absolutes, compact KPIs,
column-aware Q&A examples, sentinel-missing handling, actionable
anomalies with IDs.
"""
import unittest

import numpy as np
import pandas as pd

from src.agent import answer_question
from src.analyzer import clean, data_definitions, growth_summary, insights
from src.charts import build_chart, color_map
from src.dashboard import bullet_insights, dashboard_kpis, dashboard_plan, qa_examples
from src.data_quality import data_quality
from src.forecast import forecast
from src.html_dashboard import export_interactive_html
from src.ml_models import SEASONAL_NAIVE, anomaly_detection, ml_forecast_comparison
from src.recommend import recommendations
from src.sample_data import make_sample_sales, make_sample_tickets


def orders_like():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(2400):
        month = i % 24
        date = pd.Timestamp(2022, 1, 1) + pd.offsets.MonthBegin(month) \
            + pd.Timedelta(days=int(rng.integers(0, 27)))
        cat = ["Technology", "Furniture", "Office"][i % 3]
        price = float(rng.integers(100, 5000))
        qty = int(rng.integers(1, 5))
        rows.append({
            "Order Id": f"ORD-{i}", "Order Date": date,
            "Ship Mode": "Not Available" if i % 500 == 0 else "Standard",
            "Region": ["West", "East", "Central", "South"][i % 4],
            "Category": cat, "List Price": price,
            "cost price": price * 0.9, "Quantity": qty,
            "Discount Percent": int(rng.integers(0, 6)),
        })
    return clean(pd.DataFrame(rows))


def hr_like():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(720):
        month = i % 24
        rows.append({
            "Employee Id": f"E-{i}",
            "Join Date": pd.Timestamp(2022, 1, 1)
            + pd.offsets.MonthBegin(month),
            "Department": ["Sales", "Engineering", "Support"][i % 3],
            "Location": ["Pune", "Remote", "Delhi"][i % 3],
            "salary": float(rng.integers(30000, 120000)),
            "performance_score": float(rng.integers(1, 6)),
        })
    return clean(pd.DataFrame(rows))


class TestSingleNamedForecast(unittest.TestCase):
    def test_winner_interval_benchmark_everywhere(self):
        for df in (orders_like(), clean(make_sample_sales())):
            fc = forecast(df, horizon=3)
            self.assertTrue(fc["ok"], fc.get("reason"))
            self.assertTrue(fc["model"])
            self.assertIn("lower", fc["forecast"].columns)
            self.assertIn("upper", fc["forecast"].columns)
            self.assertTrue((fc["forecast"]["lower"]
                             <= fc["forecast"]["predicted"]).all())
            self.assertTrue((fc["forecast"]["upper"]
                             >= fc["forecast"]["predicted"]).all())
            ml = ml_forecast_comparison(df, horizon=3,
                                        measure=fc["measure"])
            self.assertEqual(ml["best_model"], fc["model"])
            self.assertIn(SEASONAL_NAIVE, list(ml["comparison"]["model"]))
            bullets = bullet_insights(df)
            self.assertIn(fc["model"], " ".join(bullets["future"]))
            ans = answer_question("predict next 3 months", df)
            self.assertIn(fc["model"], ans.text)

    def test_forecast_chart_band_connected_to_actuals(self):
        frame = pd.DataFrame({
            "month": ["2023-11", "2023-12", "2024-01"],
            "actual": [100.0, 120.0, None],
            "predicted": [None, None, 130.0],
            "lower": [None, None, 110.0],
            "upper": [None, None, 150.0]})
        fig = build_chart(frame, "month",
                          ["actual", "predicted", "lower", "upper"], "Line")
        names = [t.name for t in fig.data]
        self.assertIn("Prediction interval", names)
        predicted = fig.data[names.index("Predicted")]
        # Bridge point: predicted line starts at last actual (120).
        self.assertIn(120.0, [float(v) for v in predicted.y
                              if v == v])
        self.assertEqual(fig.layout.yaxis.rangemode, "tozero")


class TestGenericStakeholderRules(unittest.TestCase):
    def test_yoy_category_offset_and_definitions(self):
        df = orders_like()
        yoy = growth_summary(df)
        self.assertTrue(yoy["ok"])
        self.assertTrue(yoy["category_offsets"])
        text = " ".join(insights(df))
        self.assertIn("Year-on-year", text)
        self.assertIn("Category offset", text)
        defs = " ".join(data_definitions(df))
        for needle in ("Row grain", "formula", "Currency",
                       "Weighted average discount"):
            self.assertIn(needle, defs)

    def test_sentinel_missing_and_anomaly_ids(self):
        df = orders_like()
        self.assertGreaterEqual(int(df["Ship Mode"].isna().sum()), 4)
        self.assertGreaterEqual(data_quality(df)["missing_cells"], 4)
        anomaly = anomaly_detection(df)
        self.assertTrue(anomaly["ok"])
        self.assertIn("Order Id", anomaly["table"].columns)
        self.assertIn("why_unusual", anomaly["table"].columns)
        self.assertIn("suggested_action", anomaly["table"].columns)

    def test_no_immaterial_margin_or_discount_claims(self):
        df = orders_like()
        titles = " ".join(r["title"] for r in recommendations(df))
        self.assertNotIn("Discount is not the lever", titles)
        self.assertNotIn("Improve Furniture margin", titles)

    def test_kpi_compact_and_qa_examples_column_aware(self):
        df = orders_like()
        cards = dashboard_kpis(df)
        self.assertTrue(all(len(c["value"]) <= 12 for c in cards))
        self.assertTrue(all(c.get("exact") for c in cards))
        examples = " ".join(qa_examples(df)).lower()
        self.assertNotIn("rahul", examples)
        self.assertNotIn("sla", examples)
        self.assertIn("category", examples)

    def test_hr_and_ticket_domains(self):
        hr = hr_like()
        plan = dashboard_plan(hr)
        self.assertTrue(plan["charts"])
        self.assertTrue(plan["definitions"])
        self.assertNotIn("salesperson",
                         " ".join(plan["qa_examples"]).lower())
        tickets = clean(make_sample_tickets())
        examples = " ".join(qa_examples(tickets)).lower()
        # SLA example only because this domain actually has SLA/KPI data
        # or not at all — never a salesperson/Rahul example.
        self.assertNotIn("rahul", examples)
        self.assertNotIn("salesperson", examples)
        self.assertTrue(dashboard_plan(tickets)["charts"])

    def test_chart_colors_order_axis_donut_absolute(self):
        data = pd.DataFrame({"Category": ["B", "A", "C"],
                             "value": [300.0, 200.0, 100.0]})
        bar = build_chart(data, "Category", "value", "Bar")
        self.assertEqual(bar.layout.yaxis.rangemode, "tozero")
        self.assertEqual(list(bar.layout.xaxis.categoryarray),
                         ["B", "A", "C"])
        donut = build_chart(data, "Category", "value", "Donut")
        self.assertIn("300", donut.data[0].text[0])
        self.assertIn("50.0%", donut.data[0].text[0])
        self.assertEqual(color_map(["A", "B"])["A"],
                         color_map(["B", "A", "C"])["A"])

    def test_html_definitions_forecast_weighted(self):
        html = export_interactive_html(orders_like()).decode()
        for needle in ("Definitions", "Forecast (single named model)",
                       "weighted_mean", "Weighted avg discount",
                       "colorFor", "fmtCompact"):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
