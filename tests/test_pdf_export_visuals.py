"""PDF export visuals: fonts, chart drawings, exact readable tables.

Regression for the audit defect where the bundled
NotoSansDevanagari (no Latin glyphs) was the base PDF font, so all
English text rendered invisible while digits/₹ still showed.
"""
import os

import pandas as pd
from reportlab.graphics.shapes import Circle, Line, Rect, Wedge
from reportlab.pdfbase import pdfmetrics

from src.analyzer import clean
from src.report import (_chart_drawing, _format_chart_value,
                        _pdf_clean_text, _pdf_format_cell,
                        _pdf_kpi_frame, _pdf_markup,
                        _pdf_table_layout, _register_pdf_fonts,
                        build_report_data, export_pdf)
from src.sample_data import make_sample_sales

FONT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets",
                        "fonts")


def _glyph(font_name, char):
    return pdfmetrics.getFont(font_name).face.charToGlyph.get(ord(char))


def test_bundled_fonts_cover_latin_rupee_and_devanagari():
    for filename in ("NotoSans-Regular.ttf", "NotoSans-Bold.ttf",
                     "NotoSansDevanagari-Regular.ttf",
                     "NotoSansDevanagari-Bold.ttf"):
        assert os.path.getsize(os.path.join(FONT_DIR, filename)) > 50000
    assert _register_pdf_fonts()
    # Latin + ₹ live in NotoSans (the base family)...
    for char in "AaZz09₹°•—":
        assert _glyph("NotoSans", char), char
        assert _glyph("NotoSans-Bold", char), char
    # ...Devanagari lives in its own family...
    for char in "अकश्र":
        assert _glyph("NotoSansDevanagari", char), char
    # ...which has no Latin, so it must never be the base font.
    assert not _glyph("NotoSansDevanagari", "A")


def test_markup_wraps_devanagari_and_rupee_runs():
    markup = _pdf_markup("Sales श्रेणी ₹1,23,456 done")
    assert '<font name="NotoSansDevanagari">श्रेणी</font>' in markup
    assert '<font name="NotoSans">₹1,23,456</font>' in markup
    bold = _pdf_markup("<b>Profit श्रेणी</b>", allow_bold=True)
    assert '<font name="NotoSansDevanagari-Bold">श्रेणी</font>' in bold
    # Data text cannot inject markup; emoji/arrows become readable.
    assert "&lt;b&gt;x&lt;/b&gt;" in _pdf_markup("<b>x</b>")
    assert _pdf_clean_text("📈 Monthly → up ⚠️") == "Monthly -> up"


def test_kpi_frame_uses_exact_values_not_abbreviations():
    frame = _pdf_kpi_frame({"kpi_cards": [
        {"label": "Total Sales", "value": "₹15.89 Cr",
         "exact": "₹15,89,44,366",
         "help": "Exact: 15,89,44,366 · INR"},
        {"label": "Profit margin", "value": "16.7%",
         "exact": "16.7%", "help": "Exact: 16.7%"},
        {"label": "Answered Calls", "value": "2,18,131",
         "exact": "2,18,131",
         "help": "Exact total: 2,18,131. Incoming = Answered + "
                 "Abandoned (2,18,131 + 27,326)."},
    ]})
    assert frame["Exact value"].tolist() == [
        "₹15,89,44,366", "16.7%", "2,18,131"]
    assert "15.89 Cr" not in frame.to_string()
    assert frame["How calculated"].tolist()[1] == ""
    assert "Incoming = Answered" in frame["How calculated"].tolist()[2]


def test_chart_values_carry_currency_percent_and_units():
    money = {"measure": "sales", "aggregation": "sum",
             "currency_symbol": "₹", "value_format": "number"}
    assert _format_chart_value(42035846, money) == "₹4,20,35,846"
    assert _format_chart_value(42035846, money, compact=True) \
        == "₹4.20 Cr"
    margin = {"measure": "profit", "aggregation": "ratio",
              "currency_symbol": "", "value_format": "percent"}
    assert _format_chart_value(16.6, margin) == "16.6%"
    csat = {"measure": "csat_pct", "aggregation": "mean",
            "currency_symbol": "", "value_format": "number"}
    assert _format_chart_value(84.98, csat) == "84.98%"
    temp = {"measure": "temperature_c", "aggregation": "mean",
            "currency_symbol": "", "value_format": "number"}
    assert _format_chart_value(31.05, temp) == "31.05 °C"
    rain = {"measure": "rainfall_mm", "aggregation": "mean",
            "currency_symbol": "", "value_format": "number"}
    assert _format_chart_value(1.1, rain) == "1.1 mm"
    handle = {"measure": "avg_handle_time_minutes",
              "aggregation": "mean", "currency_symbol": "",
              "value_format": "number"}
    assert _format_chart_value(6.68, handle) == "6.68 min"
    # Record counts are never money, even for a money measure.
    records = {"measure": "treatment_cost", "aggregation": "count",
               "currency_symbol": "₹", "value_format": "number"}
    assert _format_chart_value(96, records) == "96"


def _chart(kind="category", chart_type="Bar", purpose="ranking",
           labels=("South", "North"), values=(10.0, 8.0), **extra):
    chart = {"title": "Sales by Region", "kind": kind,
             "default_chart": chart_type, "purpose": purpose,
             "measure": "sales", "aggregation": "sum",
             "currency_symbol": "₹", "value_format": "number",
             "x": "region", "y": "value",
             "data": pd.DataFrame({"region": list(labels),
                                   "value": list(values)})}
    chart.update(extra)
    return chart


def test_chart_drawings_are_real_vector_shapes():
    bar = _chart_drawing(_chart())
    assert bar is not None
    assert sum(isinstance(s, Rect) for s in bar.contents) >= 2

    donut = _chart_drawing(_chart(chart_type="Donut",
                                   purpose="share"))
    assert sum(isinstance(s, Wedge) for s in donut.contents) == 2

    trend = _chart_drawing(_chart(
        kind="trend", chart_type="Line", purpose="trend",
        labels=("2026-01", "2026-02", "2026-03"),
        values=(5.0, 9.0, 7.0)))
    assert sum(isinstance(s, Line) for s in trend.contents) >= 4
    assert sum(isinstance(s, Circle) for s in trend.contents) >= 3

    # Many/long categories become horizontal bars, negatives included.
    hbar = _chart_drawing(_chart(
        labels=tuple(f"Very Long Category {i}" for i in range(10)),
        values=tuple(float(i - 3) for i in range(10))))
    assert hbar.height > 200
    assert sum(isinstance(s, Rect) for s in hbar.contents) >= 9

    # Multi-series trend (weather cities) draws one line per series.
    multi = _chart_drawing({
        "title": "Temperature by City", "kind": "trend",
        "default_chart": "Line", "purpose": "trend",
        "measure": "temperature_c", "aggregation": "mean",
        "currency_symbol": "", "value_format": "number",
        "x": "month", "y": ["Chennai", "Hyderabad"],
        "data": pd.DataFrame({
            "month": ["2026-01", "2026-02"],
            "Chennai": [31.0, 32.0], "Hyderabad": [29.0, 30.0],
            "partial": [False, True]})})
    assert multi is not None
    assert sum(isinstance(s, Circle) for s in multi.contents) >= 4


def test_wide_table_selects_readable_columns():
    frame = pd.DataFrame([{
        "column": "salesperson", "type": "category",
        "inferred_type": "category", "current_dtype": "object",
        "date_format": "", "missing": 0, "missing_pct": 0.0,
        "sentinel_labels": "", "unique_values": 5,
        "type_issues": "", "outliers_iqr": 0, "invalid_values": 0,
        "issues": "—", "recommended_missing": "none",
        "recommendation_reason": "because",
        "suggested_action": "No action needed"}])
    formatted = [[_pdf_format_cell(row[col], col) for col in frame.columns]
                 for _, row in frame.iterrows()]
    selected, widths, omitted = _pdf_table_layout(
        frame, formatted, "NotoSans", 7.0, 510.0)
    assert len(selected) <= 8
    assert abs(sum(widths) - 510.0) < 0.5
    assert "Current Dtype" in omitted
    kept = [frame.columns[i] for i in selected]
    assert "column" in kept and "suggested_action" in kept
    # The name column fits "salesperson" without a mid-word break.
    assert widths[kept.index("column")] > 47  # word + cell padding


def test_format_cell_never_truncates():
    long_text = "word " * 60
    assert _pdf_format_cell(long_text.strip()) == long_text.strip()
    assert _pdf_format_cell(True) == "Yes"
    assert _pdf_format_cell(16.64, "margin_pct") == "16.64%"
    assert _pdf_format_cell(pd.Timestamp("2026-03-19")) == "2026-03-19"
    assert _pdf_format_cell("2026-03-19 00:00:00") == "2026-03-19"


def test_export_pdf_embeds_noto_and_devanagari():
    sales_pdf = export_pdf(build_report_data(clean(make_sample_sales())))
    assert sales_pdf.startswith(b"%PDF")
    assert b"NotoSans-Regular" in sales_pdf
    assert b"NotoSans-Bold" in sales_pdf

    hindi = clean(pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=60, freq="D"),
        "श्रेणी": ["किताबें", "कपड़े"] * 30,
        "sales": range(1000, 1060),
        "currency": "INR"}))
    hindi_pdf = export_pdf(build_report_data(hindi))
    assert hindi_pdf.startswith(b"%PDF")
    assert b"NotoSansDevanagari" in hindi_pdf
    assert b"NotoSans-Regular" in hindi_pdf
