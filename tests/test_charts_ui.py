"""Chart-type switcher + UI customization (theme/font/color/size) tests."""
import unittest

import pandas as pd

from src.charts import available_chart_types, build_chart, default_chart_type
from src.ui_style import (FONTS, THEMES, build_css, clamp_text_size,
                          contrast_ratio, is_readable, resolve_font_color)

CAT = pd.DataFrame({"region": ["North", "South", "East"], "value": [300, 200, 100]})
TREND = pd.DataFrame({"month": ["2026-01", "2026-02", "2026-03"], "value": [10, 15, 12]})
CONTRIB = pd.DataFrame({"segment": ["Billing", "Login"],
                        "contribution_points": [-5.9, -1.2]})
FORECAST = pd.DataFrame({"month": ["2026-01", "2026-02"],
                         "actual": [10, None], "predicted": [None, 14]})


class TestChartSwitcher(unittest.TestCase):
    def test_options_per_kind(self):
        self.assertEqual(available_chart_types("category"),
                         ["Bar", "Horizontal bar", "Pie", "Donut", "Line", "Area", "Table"])
        self.assertNotIn("Pie", available_chart_types("trend"))
        self.assertNotIn("Pie", available_chart_types("contribution"))
        self.assertEqual(default_chart_type("category"), "Bar")
        self.assertEqual(default_chart_type("trend"), "Line")
        with self.assertRaises(ValueError):
            available_chart_types("bogus")

    def test_same_data_every_category_type(self):
        for chart_type in available_chart_types("category"):
            fig = build_chart(CAT, "region", "value", chart_type)
            if chart_type == "Table":
                self.assertIsNone(fig)
            else:
                self.assertTrue(fig.data, chart_type)
        pie = build_chart(CAT, "region", "value", "Pie")
        self.assertEqual(list(pie.data[0].values), [300, 200, 100])
        donut = build_chart(CAT, "region", "value", "Donut")
        self.assertEqual(donut.data[0].hole, 0.45)
        hbar = build_chart(CAT, "region", "value", "Horizontal bar")
        self.assertEqual(hbar.data[0].orientation, "h")

    def test_trend_and_forecast_types(self):
        for chart_type in ["Line", "Area", "Bar"]:
            self.assertTrue(build_chart(TREND, "month", "value", chart_type).data)
            fig = build_chart(FORECAST, "month", ["actual", "predicted"], chart_type)
            self.assertEqual(len(fig.data), 2, chart_type)  # both series kept

    def test_bar_labels_match_each_bar_not_repeating_max(self):
        # Regression: color-split traces each got the full label list,
        # so every bar showed the same (max) value.
        for chart_type in ("Bar", "Horizontal bar"):
            fig = build_chart(CAT, "region", "value", chart_type)
            seen = {}
            for trace in fig.data:
                vals = list(trace.x if chart_type == "Horizontal bar"
                            else trace.y)
                labels = list(trace.text)
                self.assertEqual(len(labels), len(vals), chart_type)
                for v, lab in zip(vals, labels):
                    seen[float(v)] = lab
            self.assertEqual(seen, {300.0: "300", 200.0: "200",
                                    100.0: "100"}, chart_type)
        # Percent labels likewise per-bar.
        pct = pd.DataFrame({"region": ["A", "B"], "value": [9.7, 9.2]})
        fig = build_chart(pct, "region", "value", "Bar",
                          value_format="percent")
        labs = sorted(lab for t in fig.data for lab in t.text)
        self.assertEqual(labs, ["9.2%", "9.7%"])

    def test_forecast_yaxis_title_short_not_clipped(self):
        frame = pd.DataFrame({
            "month": ["2026-01", "2026-02", "2026-03"],
            "actual": [100.0, 120.0, None],
            "predicted": [None, None, 140.0],
            "lower": [None, None, 120.0],
            "upper": [None, None, 160.0]})
        fig = build_chart(frame, "month",
                          ["actual", "predicted", "lower", "upper"],
                          "Line")
        title = fig.layout.yaxis.title.text
        self.assertEqual(title, "Value")  # not joined series names
        self.assertGreaterEqual(fig.layout.margin.l, 90)
        self.assertTrue(fig.layout.yaxis.automargin)

    def test_pie_rejects_negative_and_multi_series(self):
        with self.assertRaises(ValueError):
            build_chart(CONTRIB, "segment", "contribution_points", "Pie")
        with self.assertRaises(ValueError):
            build_chart(FORECAST, "month", ["actual", "predicted"], "Pie")
        # contribution bar with negatives is fine
        self.assertTrue(build_chart(CONTRIB, "segment", "contribution_points", "Bar").data)


class TestUiStyle(unittest.TestCase):
    def test_themes_and_fonts_exist(self):
        for name in ["Light", "Dark", "Ocean Blue", "Forest Green", "Sunset",
                     "Royal Purple", "Charcoal"]:
            self.assertIn(name, THEMES)
            self.assertTrue(is_readable(THEMES[name]["text"], THEMES[name]["bg"]), name)
        self.assertIn("Georgia", FONTS)

    def test_font_color_resolution(self):
        self.assertEqual(resolve_font_color("Dark", "Auto (match theme)"),
                         THEMES["Dark"]["text"])
        self.assertEqual(resolve_font_color("Light", "Maroon"), "#6d071a")
        self.assertEqual(resolve_font_color("Light", "Custom…", "#12AB34"), "#12ab34")
        self.assertEqual(resolve_font_color("Light", "Custom…", "not-a-color"),
                         THEMES["Light"]["text"])

    def test_contrast_and_size_clamp(self):
        self.assertEqual(contrast_ratio("#000000", "#ffffff"), 21.0)
        self.assertFalse(is_readable("#ffffff", "#ffffff"))
        self.assertEqual(clamp_text_size(8), 12)
        self.assertEqual(clamp_text_size(99), 24)
        self.assertEqual(clamp_text_size(18), 18)

    def test_css_contains_choices(self):
        css = build_css("Dark", "Georgia", "#ff0000", 20)
        self.assertIn(THEMES["Dark"]["bg"], css)
        self.assertIn("Georgia", css)
        self.assertIn("#ff0000", css)
        self.assertIn("font-size: 20px", css)
        self.assertIn("font-size: 42px", css)  # h1 scales with slider
        # KPI metric labels wrap instead of truncating.
        self.assertIn("stMetricLabel", css)
        self.assertIn("white-space: normal", css)
        self.assertIn("text-overflow: clip", css)


if __name__ == "__main__":
    unittest.main()
