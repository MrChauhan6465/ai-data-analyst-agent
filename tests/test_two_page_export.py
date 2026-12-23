"""Two-page flow + best-fit charts + bullet insights + HTML export.

Covers user feedback: Page 1 upload/submit only (no insights), Page 2
dashboard auto-decides KPI/chart count/type, Q&A answer+chart, SLA
guidance, and the main single-file interactive HTML export with
visible filter state for easy distribution.
"""
import os
import sys
import unittest
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

import pandas as pd

from src.agent import answer_question
from src.charts import best_fit_chart_type, default_chart_type
from src.dashboard import bullet_insights, dashboard_charts, dashboard_plan
from src.html_dashboard import export_interactive_html
from tests.test_ux_qa_dashboard import ecommerce_df


def sla_df():
    rows = []
    for month, met_rate in [(1, 0.97), (2, 0.96), (3, 0.90), (4, 0.88)]:
        for i in range(200):
            rows.append({
                "date": pd.Timestamp(2026, month, 1) + pd.DateOffset(days=i % 27),
                "ticket_id": f"T{month}-{i}",
                "category": "Billing" if i % 2 else "Technical",
                "team": "Alpha" if i % 3 else "Beta",
                "sla_met": 1 if i < met_rate * 200 else 0,
                "sales": 100 + i,
            })
    return pd.DataFrame(rows)


class TestBestFitCharts(unittest.TestCase):
    def setUp(self):
        self.df = ecommerce_df()

    def test_share_few_groups_donut_ranking_bar_trend_line(self):
        specs = dashboard_charts(self.df)
        by_title = {c["title"]: c for c in specs}
        region = next(c for c in specs if c["title"].endswith("Sales by Region"))
        payment = next(c for c in specs
                       if c["title"].endswith("Orders by Payment Method"))
        product = next(c for c in specs if "by Product" in c["title"])
        person = next(c for c in specs if "by Salesperson" in c["title"])
        self.assertEqual(region["default_chart"], "Donut")
        self.assertEqual(payment["default_chart"], "Donut")
        self.assertEqual(product["default_chart"], "Bar")
        self.assertEqual(person["default_chart"], "Bar")
        trend = [c for c in dashboard_charts(self.df)
                 if c["kind"] == "trend"][0]
        self.assertEqual(trend["default_chart"], "Line")

    def test_best_fit_direct(self):
        data = pd.DataFrame({"x": ["a", "b", "c"], "value": [1, 2, 3]})
        self.assertEqual(best_fit_chart_type("category", data, "x", "value",
                                             purpose="share"), "Donut")
        self.assertEqual(best_fit_chart_type("category", data, "x", "value",
                                             purpose="ranking"), "Bar")
        many = pd.DataFrame({"x": [f"item-{i}" for i in range(12)],
                             "value": range(12)})
        self.assertEqual(best_fit_chart_type("category", many, "x", "value",
                                             purpose="ranking"),
                         "Horizontal bar")
        # Legacy no-data defaults unchanged.
        self.assertEqual(default_chart_type("category"), "Bar")
        self.assertEqual(default_chart_type("trend"), "Line")

    def test_auto_chart_count_and_user_limit(self):
        plan = dashboard_plan(self.df)
        self.assertGreaterEqual(plan["chart_count"], 6)
        self.assertIn("selected", plan["note"])
        limited = dashboard_plan(self.df, chart_count=5)
        self.assertEqual(limited["chart_count"], 5)
        self.assertEqual(limited["auto_chart_count"], plan["chart_count"])


class TestBulletInsights(unittest.TestCase):
    def test_sections_with_numbers(self):
        bullets = bullet_insights(ecommerce_df())
        for key in ("wrong", "future", "actions", "key"):
            self.assertTrue(bullets[key], key)
        self.assertTrue(any("predicted" in b for b in bullets["future"]))
        self.assertTrue(any("Evidence" in b or "Plan" in b or
                            "Weakest" in b or "stable" in b
                            for b in bullets["actions"]))

    def test_sla_drop_wrong_and_manage_actions(self):
        bullets = bullet_insights(sla_df())
        joined_wrong = " ".join(bullets["wrong"]).lower()
        joined_actions = " ".join(bullets["actions"]).lower()
        self.assertIn("sla", joined_wrong + joined_actions)
        self.assertIn("manage sla", joined_actions)
        self.assertIn("daily sla board", joined_actions)


class TestQaFormatAndSla(unittest.TestCase):
    def test_single_number_answer_has_chart_and_bullets(self):
        ans = answer_question("total sales", ecommerce_df())
        self.assertEqual(ans.chart["type"], "bar")
        self.assertFalse(ans.chart_table.empty)
        self.assertGreaterEqual(len(ans.bullets), 2)

    def test_recommendation_answer_has_chart(self):
        ans = answer_question("why is sales dropping, what should we do?",
                              ecommerce_df())
        self.assertIn(ans.chart["type"], ("bar", "line"))
        self.assertFalse(ans.chart_table.empty)
        self.assertTrue(ans.bullets)

    def test_sla_question_steps_and_chart(self):
        ans = answer_question("SLA is dropping, how to increase it?",
                              sla_df())
        text = ans.text.lower()
        self.assertIn("daily sla board", text)
        self.assertIn("increase and manage sla", text)
        self.assertIn(ans.chart["type"], ("bar", "line"))
        self.assertFalse(ans.chart_table.empty)


class TestInteractiveHtmlExport(unittest.TestCase):
    def test_single_file_filters_visible_shareable(self):
        html = export_interactive_html(
            ecommerce_df(), initial_filters={"region": "North"}).decode()
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        # No external resources: works offline / easy distribution.
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("cdn", html.lower())
        # Filter state visible + baked-in initial selection + share link.
        self.assertIn("Filters applied", html)
        self.assertIn("North", html)
        self.assertIn("initialFilters", html)
        self.assertIn("Copy share link", html)
        self.assertIn("#filters=", html)
        self.assertIn("Download filtered CSV", html)
        # Charts with switcher + best-fit defaults embedded.
        self.assertIn("Donut", html)
        self.assertIn("Horizontal bar", html)
        # Bullet sections embedded.
        for heading in ("What is wrong", "Future insights", "What to do"):
            self.assertIn(heading, html)

    def test_script_breakout_escaped(self):
        df = ecommerce_df(50)
        df.loc[0, "product"] = "</script><b>x</b>"
        html = export_interactive_html(df).decode()
        self.assertNotIn("</script><b>", html)
        self.assertIn("<\\/script>", html)


class TestTwoPageApp(unittest.TestCase):
    def test_page1_no_insights_submit_goes_dashboard(self):
        from streamlit.testing.v1 import AppTest
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        at = AppTest.from_file(app_path, default_timeout=120).run()
        self.assertFalse(at.exception, at.exception)
        text = " ".join(str(getattr(e, "value", "")) for e in
                        list(at.markdown) + list(at.caption) +
                        list(at.subheader) + list(at.title))
        self.assertIn("How to upload", text)
        # Agent info may mention KPIs, but no insight sections, KPI
        # cards or charts are rendered on Page 1.
        self.assertNotIn("⚠️ What is wrong", text)
        self.assertNotIn("📈 Charts", text)
        self.assertEqual(len(at.metric), 0)
        # Choose sample + submit -> auto Page 2 dashboard.
        at.selectbox(key="sample_kind").set_value("Sales sample").run()
        at.button(key="submit_btn").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.session_state["page"], "dashboard")
        dash_text = " ".join(str(getattr(e, "value", "")) for e in
                             list(at.markdown) + list(at.caption) +
                             list(at.subheader) + list(at.title) +
                             list(at.info))
        self.assertIn("Dashboard", dash_text)
        self.assertIn("What is wrong", dash_text)
        self.assertIn("Future insights", dash_text)
        self.assertIn("interactive HTML", dash_text)


if __name__ == "__main__":
    unittest.main()
