"""Excel Dashboard + Power BI visual/measure-order regressions.

Audit defects covered: Excel opened on a raw-header Summary with
text-only KPIs and no charts; Power BI measures followed file
column order (quantity before sales, age before treatment cost,
average open/high/low cards for stocks), call-centre rates were
simple averages, formats were missing, and the PBIP bar chart
grouped by customer_name with visuals overflowing the page.
"""
import io
import json
import zipfile

import openpyxl
import pandas as pd

from src.powerbi import (build_powerbi_pack, dax_measures,
                         measure_labels, powerbi_measures,
                         primary_category_column,
                         primary_measure_labels,
                         slicer_category_column)
from src.powerbi_pbip import build_pbip_zip, report_files, \
    semantic_model_tmdl
from src.report import export_excel


def _sales_df():
    return pd.DataFrame({
        "quantity": [1, 2, 3, 4],
        "customer_name": ["Asha", "Bala", "Chet", "Divya"],
        "category": ["Tech", "Home", "Tech", "Home"],
        "region": ["North", "South", "North", "South"],
        "sales": [100.0, 200.0, 150.0, 250.0],
        "profit": [10.0, 20.0, 15.0, 25.0],
        "currency": ["INR"] * 4,
        "order_date": pd.date_range("2026-01-01", periods=4),
    })


def _stocks_df():
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=4),
        "symbol": ["AAA", "AAA", "BBB", "BBB"],
        "open": [10.0, 11.0, 20.0, 21.0],
        "high": [12.0, 12.0, 22.0, 22.0],
        "low": [9.0, 10.0, 19.0, 20.0],
        "close": [11.0, 11.5, 21.0, 21.5],
        "volume": [1000, 2000, 3000, 4000],
    })


def _call_df(with_rates=True):
    df = pd.DataFrame({
        "incoming_calls": [100, 10],
        "answered_calls": [90, 5],
        "abandoned_calls": [10, 5],
        "service_level_pct": [80.0, 50.0],
        "avg_talk_duration": [5.0, 10.0],
        "avg_waiting_time": [2.0, 4.0],
    })
    if with_rates:
        df["answer_rate_pct"] = [90.0, 50.0]
        df["abandonment_rate_pct"] = [10.0, 50.0]
    return df


def _visuals(df):
    out = []
    for path, content in report_files(df, "X").items():
        if path.endswith("visual.json"):
            out.append(json.loads(content))
    return out


def _visual_measure(visual, role="Values"):
    proj = visual["visual"]["query"]["queryState"][role]["projections"][0]
    return proj["field"]["Measure"]["Property"]


def _visual_column(visual, role):
    proj = visual["visual"]["query"]["queryState"][role]["projections"][0]
    return proj["field"]["Column"]["Property"]


# ------------------------------------------------------------- Power BI
def test_measure_order_is_relevance_not_column_order():
    labels = [label for _c, label in measure_labels(_sales_df())]
    assert labels.index("Total Sales") < labels.index("Total Profit") \
        < labels.index("Total Quantity")
    hospital = pd.DataFrame({
        "age": [30, 40], "gender": ["F", "M"],
        "treatment_cost": [5000.0, 9000.0]})
    labels = [label for _c, label in measure_labels(hospital)]
    assert labels[0] == "Total Treatment Cost"
    assert labels.index("Total Treatment Cost") < \
        labels.index("Average Age")
    labels = [label for _c, label in measure_labels(_stocks_df())]
    assert labels[:2] == ["Latest Close", "Total Volume"]


def test_stocks_latest_close_not_average_ohlc():
    dax = dax_measures(_stocks_df())
    assert "Latest Close = VAR LatestDate = MAX" in dax
    assert "AVERAGE('Data'[close])" in dax  # latest-date average only
    assert "Average Close" not in dax
    assert "Average Open" not in dax
    assert "Average High" not in dax and "Average Low" not in dax
    cards = primary_measure_labels(_stocks_df(), 4)
    assert cards[:2] == ["Latest Close", "Total Volume"]
    assert not any(c in cards for c in
                   ("Latest Open", "Highest High", "Lowest Low"))


def test_call_center_weighted_and_derived_dax():
    dax = dax_measures(_call_df())
    # Rates reconcile from counts, never AVERAGE of the rate column.
    assert ("Answer Rate = DIVIDE(SUM('Data'[answered_calls]), "
            "SUM('Data'[incoming_calls]))") in dax
    assert ("Abandonment Rate = DIVIDE(SUM('Data'[abandoned_calls]), "
            "SUM('Data'[incoming_calls]))") in dax
    assert "AVERAGE('Data'[answer_rate_pct])" not in dax
    # Service level weighted by incoming, talk by answered,
    # waiting by incoming; stored percent points become a fraction.
    assert "SUMX(FILTER('Data', NOT ISBLANK('Data'[service_level_pct])" \
        in dax and "'Data'[incoming_calls])) / 100" in dax
    assert "Weighted Avg Talk Duration = DIVIDE(SUMX" in dax
    assert "'Data'[avg_talk_duration] * 'Data'[answered_calls]" in dax
    assert "'Data'[avg_waiting_time] * 'Data'[incoming_calls]" in dax
    assert "AVERAGE('Data'[avg_talk_duration])" not in dax
    # Counts-only file still gets the derived rates.
    dax = dax_measures(_call_df(with_rates=False))
    assert "Answer Rate = DIVIDE" in dax
    assert "Abandonment Rate = DIVIDE" in dax
    # Funnel first, then rates, then durations.
    labels = [s["label"] for s in powerbi_measures(_call_df())]
    assert labels[:4] == ["Total Incoming Calls",
                          "Total Answered Calls",
                          "Total Abandoned Calls", "Answer Rate"]


def test_format_strings_currency_percent_units():
    specs = {s["label"]: s for s in powerbi_measures(_sales_df())}
    assert specs["Total Sales"]["format_string"] == "₹#,##0"
    assert specs["Profit Margin %"]["format_string"] == "0.0%"
    assert specs["Total Quantity"]["format_string"] == "#,##0"
    # No stated currency -> no invented symbol.
    hospital = pd.DataFrame({"age": [30, 40],
                             "treatment_cost": [5000.0, 9000.0]})
    specs = {s["label"]: s for s in powerbi_measures(hospital)}
    assert specs["Total Treatment Cost"]["format_string"] == "#,##0"
    assert specs["Average Age"]["format_string"] == '0.0" years"'
    weather = pd.DataFrame({"temperature_c": [30.0, 31.0],
                            "humidity_pct": [60.0, 70.0]})
    specs = {s["label"]: s for s in powerbi_measures(weather)}
    assert specs["Average Temperature"]["format_string"] == '0.0" °C"'
    assert specs["Average Humidity"]["format_string"] == "0.0%"
    # Format strings reach the DAX instructions and the README.
    dax = dax_measures(_sales_df())
    assert "-- Format: ₹#,##0" in dax and "-- Format: 0.0%" in dax
    with zipfile.ZipFile(io.BytesIO(build_powerbi_pack(_sales_df()))) as zf:
        readme = zf.read("README-POWERBI.md").decode()
        schema = json.loads(zf.read("model_schema.json"))
    assert "| Total Sales | `₹#,##0` |" in readme
    assert "bar chart: Total Sales by Category" in readme
    assert "slicer: Region" in readme
    assert schema["primary_measure"] == "Total Sales"
    assert schema["bar_category"] == "category"
    # ... and the TMDL semantic model.
    _model, table = semantic_model_tmdl(_sales_df())
    assert "measure 'Total Sales' = SUM('Data'[sales])\n" \
           "\t\tformatString: ₹#,##0" in table
    assert "formatString: 0.0%" in table
    assert "summarizeBy: none" in table


def test_pbip_visuals_primary_measure_category_slicer_in_page():
    df = _sales_df()
    assert primary_category_column(df) == "category"
    assert slicer_category_column(df, exclude="category") == "region"
    visuals = _visuals(df)
    for visual in visuals:
        pos = visual["position"]
        assert pos["x"] + pos["width"] <= 1280
        assert pos["y"] + pos["height"] <= 720
        assert "customer_name" not in json.dumps(visual)
    cards = [_visual_measure(v) for v in visuals
             if v["visual"]["visualType"] == "card"]
    assert cards == ["Records", "Total Sales", "Total Profit",
                     "Profit Margin %"]
    bar = next(v for v in visuals
               if v["visual"]["visualType"] == "barChart")
    assert _visual_column(bar, "Category") == "category"
    assert _visual_measure(bar, "Y") == "Total Sales"
    line = next(v for v in visuals
                if v["visual"]["visualType"] == "lineChart")
    assert _visual_measure(line, "Y") == "Total Sales"
    slicer = next(v for v in visuals
                  if v["visual"]["visualType"] == "slicer")
    assert _visual_column(slicer, "Values") == "region"
    # Stocks: bar/line use Latest Close by symbol, slicer = symbol.
    visuals = _visuals(_stocks_df())
    bar = next(v for v in visuals
               if v["visual"]["visualType"] == "barChart")
    assert _visual_column(bar, "Category") == "symbol"
    assert _visual_measure(bar, "Y") == "Latest Close"
    cards = [_visual_measure(v) for v in visuals
             if v["visual"]["visualType"] == "card"]
    assert "Latest Close" in cards and "Total Volume" in cards
    assert not any("Open" in c or "High" in c or "Low" in c
                   for c in cards)
    # Call centre: funnel cards, no Records repeat, no fake slicer.
    visuals = _visuals(_call_df())
    cards = [_visual_measure(v) for v in visuals
             if v["visual"]["visualType"] == "card"]
    assert cards == ["Total Incoming Calls", "Total Answered Calls",
                     "Total Abandoned Calls", "Answer Rate"]
    assert not any(v["visual"]["visualType"] == "slicer"
                   for v in visuals)
    # Whole PBIP zip stays internally consistent.
    with zipfile.ZipFile(io.BytesIO(build_pbip_zip(df))) as zf:
        for name in zf.namelist():
            if name.endswith(".json") or name.endswith(".pbip") \
                    or name.endswith(".pbir") \
                    or name.endswith(".pbism"):
                json.loads(zf.read(name))


# ---------------------------------------------------------------- Excel
def _excel_data():
    empty = pd.DataFrame()
    charts = [
        {"title": "📈 Monthly Sales trend", "kind": "trend",
         "default_chart": "Line", "measure": "sales",
         "group_by": "__month__", "aggregation": "sum",
         "value_format": "number", "currency_symbol": "₹",
         "axis_label": "Sales (INR)", "x": "month", "y": "value",
         "data": pd.DataFrame({"month": ["2026-01", "2026-02"],
                               "value": [100.0, 150.0],
                               "partial": [False, True]})},
        {"title": "🏆 Sales by Region", "kind": "category",
         "default_chart": "Donut", "measure": "sales",
         "group_by": "region", "aggregation": "sum",
         "value_format": "number", "currency_symbol": "₹",
         "axis_label": "Sales (INR)", "x": "region", "y": "value",
         "data": pd.DataFrame({"region": ["North", "South"],
                               "value": [60.0, 40.0]})},
        {"title": "📊 Profit margin % by Region", "kind": "category",
         "default_chart": "Bar", "measure": "profit",
         "group_by": "region", "aggregation": "ratio",
         "value_format": "percent", "currency_symbol": "",
         "axis_label": "Profit %", "x": "region", "y": "value",
         "data": pd.DataFrame({"region": ["North", "South"],
                               "value": [16.0, 17.0]})},
    ]
    return {
        "generated": "2026-12-26",
        "data_quality": {"score": 93.2, "grade": "Good",
                         "table": pd.DataFrame({
                             "check": ["=2+2"], "severity": ["low"],
                             "detail": ["x" * 80]})},
        "definitions": ["Sales: money in."],
        "insights": ["North leads."],
        "kpi_cards": [
            {"label": "Records", "value": "300", "exact": "300",
             "help": "Exact: 300"},
            {"label": "Total Sales", "value": "₹7.69 Cr",
             "exact": "₹7,69,04,461", "help": "Exact: 7,69,04,461"},
            {"label": "Deepest max drawdown", "value": "-18.7%",
             "exact": "-18.7%", "help": "Worst fall."},
        ],
        "bullets": {"wrong": ["Margin slipped."],
                    "future": ["Sales may rise."],
                    "actions": ["Focus North."]},
        "charts": charts,
        "recommendations": [],
        "forecast": {"ok": False}, "ml": {"ok": False},
        "anomaly": {"ok": False, "table": empty},
        "rca": {"ok": False},
        "validation": {"table": pd.DataFrame(
            {"check": ["rows"], "conversion_rate": [0.42]})},
        "industry": {
            "priority": {"table": empty},
            "rfm": {"ok": False}, "cohort": {"ok": False},
            "churn": {"ok": False},
            "alerts": {"ok": False, "table": empty},
            "domain": {"ok": False},
            "email_crm": {"ok": False, "kpis": {}, "breakdowns": {}},
        },
        "custom_charts": [], "customization": {}, "agent_run": None,
    }


def test_excel_dashboard_first_kpi_cells_native_charts():
    wb = openpyxl.load_workbook(io.BytesIO(export_excel(_excel_data())))
    assert wb.sheetnames[0] == "Dashboard"
    assert wb.active.title == "Dashboard"
    dash = wb["Dashboard"]
    values = [c.value for row in dash.iter_rows() for c in row
              if c.value is not None]
    assert "Total Sales" in values and "₹7.69 Cr" in values
    assert "Exact: ₹7,69,04,461" in values
    # Negative percent is a value, not a formula: no apostrophe.
    assert "-18.7%" in values
    assert not any(str(v).startswith("'-") for v in values)
    assert any("What is wrong: Margin slipped." in str(v)
               for v in values)
    # Native charts of the right types, referencing Chart Data.
    kinds = [type(c).__name__ for c in dash._charts]
    assert kinds == ["LineChart", "DoughnutChart", "BarChart"]
    for chart in dash._charts:
        for series in chart.series:
            ref = series.val.numRef.f
            assert "Chart Data" in ref
    margin = dash._charts[2]
    assert margin.y_axis.scaling.min == 0  # bars start at zero
    assert dash.page_setup.orientation == "landscape"
    assert dash.sheet_properties.pageSetUpPr.fitToPage
    assert dash.print_area
    assert "Chart Data" in wb.sheetnames
    # Long-form table keeps its machine-readable shape, and the
    # partial-month flag is not charted as a series.
    dash_data = wb["Dashboard Data"]
    assert [c.value for c in dash_data[1]] == \
        ["chart", "group", "series", "value"]
    series_values = {dash_data.cell(row=r, column=3).value
                     for r in range(2, dash_data.max_row + 1)}
    assert "partial" not in series_values


def test_excel_pretty_headers_widths_print_and_formats():
    wb = openpyxl.load_workbook(io.BytesIO(export_excel(_excel_data())))
    summary = wb["Summary"]
    assert [c.value for c in summary[1]] == [
        "Generated", "Data Quality Score", "Data Quality Grade"]
    assert summary.column_dimensions["B"].width >= 21
    assert summary[1][1].alignment.wrap_text
    assert summary.row_dimensions[1].height >= 30
    assert summary.freeze_panes == "A2"
    assert summary.print_title_rows == "$1:$1"
    assert summary.sheet_properties.pageSetUpPr.fitToPage
    kpis = wb["KPIs"]
    assert [c.value for c in kpis[1]] == [
        "KPI", "Value", "Exact", "Exact Value", "Notes"]
    assert kpis["A2"].value == "Records"
    assert kpis["D3"].value == 76904461  # numeric exact, not text
    quality = wb["Data Quality"]
    assert [c.value for c in quality[1]] == \
        ["Check", "Severity", "Detail"]
    assert quality["A2"].value == "'=2+2"  # formula stays text
    assert quality.auto_filter.ref
    # Fraction-stored rate formats as a real percent (0.42 -> 42.0%),
    # not 0.4% via a percent-points format.
    validation = wb["Validation"]
    assert [c.value for c in validation[1]] == \
        ["Check", "Conversion Rate"]
    assert validation["B2"].number_format == "0.0%"
