"""Exportable report: PDF (reportlab) + Excel (openpyxl) downloads.

The report bundles everything the agent computed — KPIs, data quality,
insights, recommendations, forecast + ML model comparison, anomalies,
KPI-drop RCA, and the agent trace — so a manager can share it without
opening the app. Numbers come from the same tool functions the UI uses.
"""
from __future__ import annotations

import io
import re
from datetime import date

import pandas as pd

from src.analyzer import (data_definitions, format_number, insights, kpis,
                          measure_unit, pretty_label)
from src.dashboard import bullet_insights, dashboard_charts, dashboard_kpis
from src.data_quality import data_quality
from src.forecast import forecast as trend_forecast
from src.ml_models import anomaly_detection, ml_forecast_comparison
from src.rca import kpi_drop_rca
from src.recommend import recommendations
from src.cleaning import validate_data
from src.customer_analytics import industry_analytics


def build_report_data(df: pd.DataFrame, agent_run=None, horizon: int = 3,
                      measure: str | None = None,
                      custom_charts: list | None = None,
                      customization: dict | None = None) -> dict:
    """Compute every report section once; PDF and Excel share this."""
    data = {
        "generated": str(date.today()),
        "kpis": kpis(df),
        "data_quality": data_quality(df),
        "insights": insights(df),
        "recommendations": recommendations(df),
        "forecast": trend_forecast(df, horizon=horizon, measure=measure),
        "ml": ml_forecast_comparison(df, horizon=horizon, measure=measure),
        "anomaly": anomaly_detection(df),
        "rca": kpi_drop_rca(df),
        "agent_run": agent_run,
        "kpi_cards": dashboard_kpis(df),
        "bullets": bullet_insights(df, horizon=horizon, measure=measure),
        "charts": dashboard_charts(df),
        "definitions": data_definitions(df),
        "validation": validate_data(df),
        "industry": industry_analytics(df),
        "custom_charts": custom_charts or [],
        "customization": customization or {},
    }
    return data


def _kpi_table(data) -> pd.DataFrame:
    """Stakeholder KPI table: readable labels, formatted values."""
    return pd.DataFrame([{"KPI": c["label"], "Value": c["value"]}
                         for c in data["kpi_cards"]])


def _safe_sheet_name(name, used: set) -> str:
    """Excel sheet title: no []:*?/\\, <=31 chars, unique."""
    clean = re.sub(r"[\[\]:*?/\\\\]", " ", str(name)).strip() or "Sheet"
    clean = clean[:31].strip() or "Sheet"
    base, i = clean, 2
    while clean.lower() in used:
        suffix = f" ({i})"
        clean = base[:31 - len(suffix)] + suffix
        i += 1
    used.add(clean.lower())
    return clean


def _safe_accent(value) -> str:
    text = str(value or "#1f4e79").strip()
    return text if re.fullmatch(r"#[0-9a-fA-F]{6}", text) else "#1f4e79"


_CHART_PALETTE = ["1F4E79", "2E75B6", "ED7D31", "70AD47", "FFC000",
                  "5B5BD6", "C00000", "00A6A6", "7F6000", "404040"]


def _clean_chart_title(title) -> str:
    """Chart title without the leading emoji (Excel/LibreOffice may
    render it as a box); the words carry the meaning."""
    text = re.sub(r"^[^\w(]+", "", str(title or "Chart")).strip()
    return text or "Chart"


def _escape_cell_text(value):
    """Formula injection: data text that Excel would evaluate stays
    text.  A plain negative number/percent (-18.7%) is a value, not
    a formula, and must not gain a visible leading apostrophe."""
    if isinstance(value, str) and (
            value[:1] in ("=", "+", "@", "\t", "\r")
            or re.match(r"-\s*[\d(].*[-+*/^=]", value)):
        return "'" + value
    return value


def _chart_blocks(data: dict) -> list:
    """Wide, chart-ready blocks from the dashboard chart specs.

    Each block is one native Excel chart: category labels plus one
    numeric series per measure/entity.  Non-numeric helper columns
    (the trend ``partial`` flag) are never charted as a series.
    """
    blocks = []
    for chart in (data.get("charts") or [])[:8]:
        frame = chart.get("data")
        if frame is None or frame.empty or not len(frame.columns):
            continue
        group_col = chart.get("x") if chart.get("x") in frame.columns \
            else frame.columns[0]
        y = chart.get("y")
        if isinstance(y, (list, tuple)):
            series_cols = [c for c in y if c in frame.columns
                           and c != group_col]
        else:
            series_cols = [c for c in frame.columns if c != group_col]
        series = []
        for col in series_cols:
            values = pd.to_numeric(frame[col], errors="coerce")
            if values.notna().sum() == 0:
                continue  # partial flags / text helpers, not a series
            name = (pretty_label(chart.get("measure"))
                    if str(col) == "value" and chart.get("measure")
                    else str(col))
            series.append((name, [None if pd.isna(v) or v in
                                   (float("inf"), float("-inf"))
                                   else float(v) for v in values]))
        if not series:
            continue
        cap = 60 if chart.get("kind") == "trend" else 36
        categories = []
        for value in frame[group_col].tolist()[:cap]:
            if hasattr(value, "strftime"):
                categories.append(value.strftime("%Y-%m-%d"))
            elif isinstance(value, float) and value == int(value):
                categories.append(str(int(value)))
            else:
                categories.append(str(value))
        blocks.append({
            "title": _clean_chart_title(chart.get("title")),
            "group_label": pretty_label(str(group_col)),
            "categories": categories,
            "series": [(name, values[:cap]) for name, values in series],
            "kind": chart.get("kind"),
            "default_chart": chart.get("default_chart"),
            "value_format": chart.get("value_format"),
            "axis_label": chart.get("axis_label") or series[0][0],
            "currency_symbol": chart.get("currency_symbol") or "",
        })
    return blocks


def _write_chart_data_sheet(book, blocks, accent_hex):
    """Wide source blocks for the native charts (inspectable, unlike
    hidden columns whose data Excel charts may refuse to show).
    Returns [(block, header_row, first_row, last_row)]."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    sheet = book.create_sheet("Chart Data")
    sheet.sheet_properties.tabColor = "808080"
    accent = accent_hex.lstrip("#").upper()
    title_fill = PatternFill("solid", fgColor=accent)
    header_fill = PatternFill("solid", fgColor="D9E2F3")
    band_fill = PatternFill("solid", fgColor="F2F6FA")
    thin = Side(style="thin", color="D0D7E3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    positions, row = [], 1
    max_cols = 1
    for block in blocks:
        n_cols = 1 + len(block["series"])
        max_cols = max(max_cols, n_cols)
        sheet.merge_cells(start_row=row, start_column=1,
                          end_row=row, end_column=n_cols)
        cell = sheet.cell(row=row, column=1,
                          value=_escape_cell_text(block["title"]))
        cell.font = Font(name="Calibri", color="FFFFFF", bold=True, size=11)
        cell.fill = title_fill
        cell.alignment = Alignment(vertical="center")
        sheet.row_dimensions[row].height = 22
        header_row = row + 1
        headers = [block["group_label"]] + [name for name, _v
                                            in block["series"]]
        for col_idx, header in enumerate(headers, 1):
            cell = sheet.cell(row=header_row, column=col_idx,
                              value=_escape_cell_text(header))
            cell.font = Font(name="Calibri", bold=True, color="1F3864")
            cell.fill = header_fill
            cell.border = border
            cell.alignment = Alignment(wrap_text=True, vertical="center",
                                       horizontal="center")
        sheet.row_dimensions[header_row].height = 30
        if block["value_format"] == "percent":
            number_format = '0.0"%"'
        elif block["currency_symbol"]:
            number_format = f'{block["currency_symbol"]}#,##0'
        else:
            number_format = "#,##0.00"
        first_row = header_row + 1
        for i, category in enumerate(block["categories"]):
            r = first_row + i
            cell = sheet.cell(row=r, column=1,
                              value=_escape_cell_text(category))
            cell.border = border
            if i % 2:
                cell.fill = band_fill
            for j, (_name, values) in enumerate(block["series"], 2):
                cell = sheet.cell(row=r, column=j,
                                  value=values[i] if i < len(values)
                                  else None)
                cell.number_format = number_format
                cell.alignment = Alignment(horizontal="right")
                cell.border = border
                if i % 2:
                    cell.fill = band_fill
        last_row = first_row + len(block["categories"]) - 1
        positions.append((block, header_row, first_row, last_row))
        row = last_row + 3
    sheet.column_dimensions["A"].width = 30
    for col_idx in range(2, max_cols + 1):
        sheet.column_dimensions[get_column_letter(col_idx)].width = 20
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.print_title_rows = "1:1"
    return positions


def _native_chart(block):
    """One native openpyxl chart; data references are attached by
    the caller from the chart's Chart Data block."""
    from openpyxl.chart import BarChart, DoughnutChart, LineChart
    n_series = len(block["series"])
    values = [v for _n, vals in block["series"] for v in vals
              if v is not None]
    want = str(block.get("default_chart") or "")
    if block.get("kind") == "trend" or want == "Line":
        chart = LineChart()
    elif want == "Donut" and n_series == 1 and values \
            and min(values) >= 0 and len(block["categories"]) <= 8:
        chart = DoughnutChart()
        chart.holeSize = 55
    else:
        chart = BarChart()
        chart.type = "bar" if want == "Horizontal bar" else "col"
        chart.gapWidth = 60
        chart.overlap = 0
    chart.title = block["title"]
    chart.style = 2
    chart.height = 6.4
    chart.width = 13.8
    chart.visible_cells_only = False
    chart.display_blanks = "gap"
    return chart


def _add_native_charts(dashboard, chart_sheet, positions, start_row,
                       accent_hex):
    """Anchor native charts two per row on the Dashboard sheet.
    Returns the row below the last chart."""
    from openpyxl.chart import Reference
    from openpyxl.chart.label import DataLabelList
    from openpyxl.chart.marker import DataPoint
    accent = accent_hex.lstrip("#").upper()
    palette = [accent] + [c for c in _CHART_PALETTE if c != accent]
    row = start_row
    for idx, entry in enumerate(positions):
        block, header_row, first_row, last_row = entry
        chart = _native_chart(block)
        data_ref = Reference(chart_sheet, min_col=2,
                             max_col=1 + len(block["series"]),
                             min_row=header_row, max_row=last_row)
        chart.add_data(data_ref, titles_from_data=True)
        cats = Reference(chart_sheet, min_col=1, min_row=first_row,
                         max_row=last_row)
        chart.set_categories(cats)
        is_donut = chart.__class__.__name__ == "DoughnutChart"
        for s_idx, series in enumerate(chart.series):
            color = palette[s_idx % len(palette)]
            if chart.__class__.__name__ == "LineChart":
                series.graphicalProperties.line.solidFill = color
                series.graphicalProperties.line.width = 28000
                series.marker.symbol = "circle"
                series.marker.size = 5
                series.marker.graphicalProperties.solidFill = color
                series.marker.graphicalProperties.line.solidFill = color
                series.smooth = False
            elif is_donut:
                points = []
                for p_idx in range(len(block["categories"])):
                    point = DataPoint(idx=p_idx)
                    point.graphicalProperties.solidFill = \
                        palette[p_idx % len(palette)]
                    points.append(point)
                series.data_points = points
            else:
                series.graphicalProperties.solidFill = color
        if is_donut:
            # Percent only: LibreOffice otherwise also prints the
            # category, series name and raw value over each slice.
            chart.dataLabels = DataLabelList()
            chart.dataLabels.showPercent = True
            chart.dataLabels.showCatName = False
            chart.dataLabels.showSerName = False
            chart.dataLabels.showVal = False
            chart.dataLabels.showLegendKey = False
            chart.dataLabels.showLeaderLines = True
            chart.legend.position = "r"
        elif len(block["series"]) > 1:
            chart.legend.position = "b"
        else:
            chart.legend = None
        if not is_donut:
            chart.x_axis.title = block["group_label"]
            chart.y_axis.title = block["axis_label"]
            _max = max((abs(v) for _n, vals in block["series"]
                        for v in vals if v is not None), default=0)
            chart.y_axis.number_format = (
                '0"%"' if block["value_format"] == "percent"
                else '[>=1000000]#,##0,,"M";[>=1000]#,##0,"K";#,##0'
                if _max >= 100000 else "#,##0")
            if chart.__class__.__name__ == "BarChart":
                # Bars encode length: a truncated axis (margin
                # 16-17% drawn from 14%) exaggerates differences.
                chart.y_axis.scaling.min = 0
                if _max > 0:
                    # Explicit ceiling: some renderers otherwise
                    # auto-scale small-value bars (stay days ~9,
                    # satisfaction ~3.8) against a far larger axis.
                    chart.y_axis.scaling.max = _max * 1.15
            chart.x_axis.tickLblSkip = max(
                1, -(-len(block["categories"]) // 8))
            chart.y_axis.majorGridlines = None
        anchor_col = "A" if idx % 2 == 0 else "G"
        anchor_row = start_row + (idx // 2) * 15
        if idx % 4 == 2:
            # Print: page 1 is title/KPIs/takeaways + first chart
            # row; later pages carry two chart rows.  Break before
            # chart rows 2, 4, ... so no chart is sliced across a
            # page boundary.
            from openpyxl.worksheet.pagebreak import Break
            dashboard.row_breaks.append(Break(id=anchor_row - 1))
        dashboard.add_chart(chart, f"{anchor_col}{anchor_row}")
        row = anchor_row + 15
    return row


def _write_dashboard_sheet(book, data, positions, accent_hex):
    """Dashboard first sheet: title, KPI cards, takeaways, charts."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    sheet = book.create_sheet("Dashboard", 0)
    sheet.sheet_view.showGridLines = False
    accent = accent_hex.lstrip("#").upper()
    sheet.sheet_properties.tabColor = accent
    for col in "ABCDEFGHIJKL":
        sheet.column_dimensions[col].width = 14.5
    cust = data.get("customization") or {}
    title = cust.get("title") or "AI Data Analyst Agent — Dashboard"
    sheet.merge_cells("A1:L1")
    cell = sheet["A1"]
    cell.value = _escape_cell_text(str(title))
    cell.font = Font(name="Calibri", color="FFFFFF", bold=True, size=18)
    cell.fill = PatternFill("solid", fgColor=accent)
    cell.alignment = Alignment(vertical="center")
    sheet.row_dimensions[1].height = 34
    sheet.merge_cells("A2:L2")
    cell = sheet["A2"]
    quality = data.get("data_quality") or {}
    subtitle = cust.get("subtitle") or (
        f"Generated {data.get('generated', '')} · Data quality "
        f"{quality.get('score', '')}/100 ({quality.get('grade', '')})"
        " · KPI cards and native Excel charts; source data on the "
        "Chart Data and Dashboard Data sheets")
    cell.value = _escape_cell_text(str(subtitle))
    cell.font = Font(name="Calibri", color="FFFFFF", size=10)
    cell.fill = PatternFill("solid", fgColor=accent)
    cell.alignment = Alignment(vertical="center", wrap_text=True)
    sheet.row_dimensions[2].height = 24
    thin = Side(style="thin", color="D0D7E3")
    card_fill = PatternFill("solid", fgColor="F2F6FA")
    cards = data.get("kpi_cards") or []
    row = 4
    if cards:
        sheet.merge_cells(f"A{row}:L{row}")
        cell = sheet.cell(row=row, column=1, value="Key performance indicators")
        cell.font = Font(name="Calibri", bold=True, size=13, color=accent)
        sheet.row_dimensions[row].height = 22
        row += 1
        for start in range(0, len(cards), 6):
            chunk = cards[start:start + 6]
            for i, card in enumerate(chunk):
                c1, c2 = 1 + i * 2, 2 + i * 2
                top = Border(left=thin, right=thin,
                             top=Side(style="medium", color=accent))
                for r_offset, value, font, align in (
                        (0, card.get("label", ""),
                         Font(name="Calibri", bold=True, size=10, color="595959"),
                         Alignment(wrap_text=True, vertical="center",
                                   horizontal="center")),
                        (1, card.get("value", ""),
                         Font(name="Calibri", bold=True, size=16, color=accent),
                         Alignment(wrap_text=True, vertical="center",
                                   horizontal="center")),
                        (2, (f"Exact: {card['exact']}"
                             if card.get("exact")
                             and card["exact"] != card.get("value")
                             else "" if str(card.get("help") or "")
                             .startswith("Exact")
                             or card.get("help") == card.get("value")
                             else str(card.get("help") or "")[:110]),
                         Font(name="Calibri", size=9, color="595959"),
                         Alignment(wrap_text=True, vertical="center",
                                   horizontal="center"))):
                    sheet.merge_cells(start_row=row + r_offset,
                                      start_column=c1,
                                      end_row=row + r_offset,
                                      end_column=c2)
                    cell = sheet.cell(row=row + r_offset, column=c1,
                                      value=_escape_cell_text(
                                          str(value)))
                    cell.font = font
                    cell.fill = card_fill
                    cell.alignment = align
                    cell.border = top if r_offset == 0 else Border(
                        left=thin, right=thin,
                        bottom=thin if r_offset == 2 else None)
            sheet.row_dimensions[row].height = 30
            sheet.row_dimensions[row + 1].height = 30
            sheet.row_dimensions[row + 2].height = 30
            row += 4
    bullets = data.get("bullets") or {}
    takeaways = []
    for key, label in (("wrong", "What is wrong"),
                       ("future", "Future insight"),
                       ("actions", "What to do")):
        if bullets.get(key):
            takeaways.append(f"{label}: {bullets[key][0]}")
    if not takeaways:
        takeaways = list(data.get("insights") or [])[:3]
    if takeaways:
        sheet.merge_cells(f"A{row}:L{row}")
        cell = sheet.cell(row=row, column=1, value="Key takeaways")
        cell.font = Font(name="Calibri", bold=True, size=13, color=accent)
        sheet.row_dimensions[row].height = 22
        row += 1
        for text in takeaways[:3]:
            sheet.merge_cells(f"A{row}:L{row}")
            # Dashboard is a snapshot: full text lives on the
            # Bullet Insights sheet; an untruncated 600-char bullet
            # clips inside a fixed-height merged row.
            shown = str(text)
            if len(shown) > 260:
                shown = shown[:257].rsplit(" ", 1)[0].rstrip(".") + "…"
            cell = sheet.cell(row=row, column=1,
                              value=_escape_cell_text(f"• {shown}"))
            cell.font = Font(name="Calibri", size=11)
            cell.alignment = Alignment(wrap_text=True,
                                       vertical="center")
            sheet.row_dimensions[row].height = (
                32 if len(shown) <= 150 else 46)
            row += 1
        row += 1
    sheet.merge_cells(f"A{row}:L{row}")
    cell = sheet.cell(
        row=row, column=1,
        value=("Charts" if positions else
               "Charts — no chartable breakdown in this data; "
               "see the Insights and KPIs sheets"))
    cell.font = Font(name="Calibri", bold=True, size=13, color=accent)
    sheet.row_dimensions[row].height = 22
    row += 1
    end_row = row
    if positions:
        chart_sheet = book["Chart Data"]
        end_row = _add_native_charts(sheet, chart_sheet, positions,
                                     row, accent_hex)
    sheet.merge_cells(f"A{end_row + 1}:L{end_row + 1}")
    cell = sheet.cell(
        row=end_row + 1, column=1,
        value=("Verify numbers against source data before decisions. "
               "Detail: KPIs, Insights, Recommendations, Forecast "
               "and Dashboard Data sheets."))
    cell.font = Font(name="Calibri", size=9, italic=True, color="595959")
    cell.alignment = Alignment(wrap_text=True, vertical="center")
    sheet.row_dimensions[end_row + 1].height = 28
    sheet.freeze_panes = "A3"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.page_margins.left = sheet.page_margins.right = 0.3
    sheet.page_margins.top = sheet.page_margins.bottom = 0.4
    sheet.print_area = f"A1:L{end_row + 1}"
    sheet.oddFooter.center.text = "AI Data Analyst Agent — Page &P of &N"
    sheet.oddFooter.center.size = 9
    return sheet


def _parse_display_number(text):
    """Numeric value behind a KPI display string, or None.

    '₹15,89,44,366' -> 158944366, '16.7%' -> 16.7 (percent points),
    '₹15.89 Cr' -> 158900000.  Text KPIs (Best Symbol) stay text.
    """
    if text is None:
        return None
    cleaned = str(text).strip().replace(",", "")
    multiplier = 1.0
    for suffix, mult in (("Cr", 1e7), ("L", 1e5), ("M", 1e6),
                         ("K", 1e3)):
        if cleaned.endswith(suffix) and cleaned[:-len(suffix)].strip() \
                and cleaned[-len(suffix) - 1].isdigit():
            multiplier = mult
            cleaned = cleaned[:-len(suffix)].strip()
            break
    cleaned = cleaned.strip("₹$€£% ").strip()
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


def _excel_currency_symbol(data) -> str:
    """Currency symbol the data itself states (chart/KPI), else ''.
    Money columns are never dressed in an invented ₹."""
    for chart in data.get("charts") or []:
        if chart.get("currency_symbol"):
            return chart["currency_symbol"]
    for card in data.get("kpi_cards") or []:
        for key in ("exact", "value"):
            text = str(card.get(key) or "")
            if text[:1] in "₹$€£":
                return text[:1]
    return ""


def export_excel(data: dict) -> bytes:
    """Multi-sheet Excel workbook with a Dashboard first sheet.

    Dashboard = KPI cards + key takeaways + native openpyxl charts
    (bar/line/doughnut) referencing the wide blocks on Chart Data;
    the long-form Dashboard Data table is kept for filtering/pivots.
    Every other sheet gets pretty wrapped headers, banded rows,
    column-aware number formats, widths and print setup.
    """
    buffer = io.BytesIO()
    _used_sheets = {"dashboard", "chart data", "summary", "kpis",
                    "definitions", "data quality",
                    "insights", "bullet insights", "dashboard data",
                    "recommendations", "forecast", "model leaderboard",
                    "anomalies", "validation", "priority insights",
                    "rfm segments", "rfm customers", "cohort retention",
                    "churn risk", "anomaly alerts", "domain kpis",
                    "domain table", "email crm kpis", "custom layout",
                    "customization", "agent trace"}
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame([{"generated": data["generated"],
                       "data_quality_score": data["data_quality"]["score"],
                       "data_quality_grade": data["data_quality"]["grade"]}]) \
            .to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame([{
            "KPI": c["label"], "Value": c["value"],
            "Exact": c.get("exact", c["value"]),
            "Exact Value": _parse_display_number(
                c.get("exact", c["value"])),
            "Notes": c.get("help", ""),
        } for c in data["kpi_cards"]]).to_excel(
            writer, sheet_name="KPIs", index=False)
        pd.DataFrame({"definition": data["definitions"]}).to_excel(
            writer, sheet_name="Definitions", index=False)
        data["data_quality"]["table"].to_excel(writer, sheet_name="Data Quality", index=False)
        pd.DataFrame({"insight": data["insights"]}).to_excel(
            writer, sheet_name="Insights", index=False)
        pd.DataFrame(
            [{"section": section, "bullet": bullet}
             for section, key in (("What is wrong", "wrong"),
                                  ("Future insights", "future"),
                                  ("What to do", "actions"))
             for bullet in data["bullets"][key]]
        ).to_excel(writer, sheet_name="Bullet Insights", index=False)
        chart_rows = []
        for chart in data["charts"]:
            frame = chart["data"].copy()
            if frame.empty or not len(frame.columns):
                continue
            # Multi-series charts (close by symbol, forecast bands)
            # carry >2 columns; melt them to chart/group/series/value
            # instead of crashing on a 3-name rename.  Helper flags
            # (trend partial month) are not a series.
            group_col = frame.columns[0]
            value_cols = [c for c in frame.columns[1:]
                          if str(c) != "partial"
                          and pd.to_numeric(frame[c], errors="coerce")
                          .notna().any()]
            if not value_cols:
                continue
            frame = frame.rename(columns={
                c: f"__value_{i}" for i, c in enumerate(value_cols)
                if c == "value"})
            value_cols = [f"__value_{i}" if c == "value" else c
                          for i, c in enumerate(value_cols)]
            melted = frame.melt(id_vars=[group_col],
                                value_vars=value_cols,
                                var_name="series", value_name="value")
            melted["series"] = melted["series"].replace(
                {f"__value_{i}": "value"
                 for i in range(len(value_cols))})
            melted.insert(0, "chart", chart["title"])
            melted = melted.rename(columns={group_col: "group"})
            chart_rows.append(
                melted[["chart", "group", "series", "value"]])
        if chart_rows:
            pd.concat(chart_rows, ignore_index=True).to_excel(
                writer, sheet_name="Dashboard Data", index=False)
        pd.DataFrame([{"recommendation": r["title"], "evidence": r["evidence"],
                       "steps": " | ".join(r["steps"])}
                      for r in data["recommendations"]]) \
            .to_excel(writer, sheet_name="Recommendations", index=False)
        if data["forecast"].get("ok"):
            data["forecast"]["forecast"].to_excel(writer, sheet_name="Forecast", index=False)
        if data["ml"].get("ok"):
            # Leaderboard only: forecast sheet above is the single
            # winner-model forecast, no duplicate ML forecast.
            data["ml"]["comparison"].to_excel(writer, sheet_name="Model Leaderboard", index=False)
        if data["anomaly"].get("ok") and not data["anomaly"]["table"].empty:
            data["anomaly"]["table"].to_excel(writer, sheet_name="Anomalies", index=False)
        if data["rca"].get("ok"):
            for dim, table in data["rca"]["dimensions"].items():
                table.to_excel(writer, sheet_name=_safe_sheet_name(f"RCA {dim}", _used_sheets), index=False)
        data["validation"]["table"].to_excel(
            writer, sheet_name="Validation", index=False)
        _ind = data["industry"]
        _ind["priority"]["table"].to_excel(
            writer, sheet_name="Priority Insights", index=False)
        if _ind["rfm"].get("ok"):
            _ind["rfm"]["segments"].to_excel(
                writer, sheet_name="RFM Segments", index=False)
            _ind["rfm"]["table"].head(500).to_excel(
                writer, sheet_name="RFM Customers", index=False)
        if _ind["cohort"].get("ok"):
            _ind["cohort"]["table"].to_excel(
                writer, sheet_name="Cohort Retention", index=False)
        if _ind["churn"].get("ok"):
            _ind["churn"]["table"].to_excel(
                writer, sheet_name="Churn Risk", index=False)
        if _ind["alerts"].get("ok") and not _ind["alerts"]["table"].empty:
            _ind["alerts"]["table"].to_excel(
                writer, sheet_name="Anomaly Alerts", index=False)
        _domain = _ind.get("domain") or {}
        if _domain.get("ok"):
            pd.DataFrame([{"metric": k, "value": v} for k, v in
                          _domain["kpis"].items()]).to_excel(
                writer, sheet_name="Domain KPIs", index=False)
            if _domain.get("table") is not None and len(_domain["table"]):
                _domain["table"].head(500).to_excel(
                    writer, sheet_name="Domain Table", index=False)
        if _ind["email_crm"].get("ok"):
            pd.DataFrame([{"metric": k, "value": v} for k, v in
                          _ind["email_crm"]["kpis"].items()]).to_excel(
                writer, sheet_name="Email CRM KPIs", index=False)
            for _name, _tbl in _ind["email_crm"]["breakdowns"].items():
                _tbl.to_excel(writer, sheet_name=_safe_sheet_name(f"Email CRM {_name}", _used_sheets),
                              index=False)
        for _i, _chart in enumerate(data.get("custom_charts") or [], 1):
            pd.DataFrame(_chart["rows"]).to_excel(
                writer, sheet_name=_safe_sheet_name(f"Custom Chart {_i}", _used_sheets), index=False)
        if data.get("custom_charts"):
            pd.DataFrame([{k: v for k, v in c.items() if k != "rows"}
                          for c in data["custom_charts"]]).to_excel(
                writer, sheet_name="Custom Layout", index=False)
        if data.get("customization"):
            _cust = {k: (v[:80] + "…" if isinstance(v, str)
                         and v.startswith("data:image") else v)
                     for k, v in data["customization"].items()}
            pd.DataFrame([{"setting": k, "value": v}
                          for k, v in _cust.items()]).to_excel(
                writer, sheet_name="Customization", index=False)
        run = data.get("agent_run")
        if run is not None:
            pd.DataFrame(run.trace).to_excel(writer, sheet_name="Agent Trace", index=False)
        # Dashboard first + native charts from wide Chart Data blocks.
        _accent = _safe_accent((data.get("customization") or {}).get("accent_color"))
        _blocks = _chart_blocks(data)
        _positions = (_write_chart_data_sheet(writer.book, _blocks,
                                              _accent)
                      if _blocks else [])
        if _positions and "Dashboard Data" in writer.book.sheetnames:
            _names = writer.book.sheetnames
            writer.book.move_sheet(
                "Chart Data",
                offset=_names.index("Dashboard Data") + 1
                - _names.index("Chart Data"))
        _write_dashboard_sheet(writer.book, data, _positions, _accent)
        writer.book.active = 0
        writer.book.properties.title = (
            (data.get("customization") or {}).get("title")
            or "AI Data Analyst Agent — Report")
        writer.book.properties.creator = "AI Data Analyst Agent"
        # Presentation: pretty wrapped headers, banding, widths,
        # column-aware formats, freeze/filter, print setup.
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
        header_fill = PatternFill(
            "solid", fgColor=_accent.lstrip("#").upper())
        header_font = Font(name="Calibri", color="FFFFFF", bold=True)
        band_fill = PatternFill("solid", fgColor="F2F6FA")
        thin = Side(style="thin", color="D0D7E3")
        cell_border = Border(left=thin, right=thin, top=thin,
                             bottom=thin)
        _symbol = _excel_currency_symbol(data)
        for sheet in writer.book.worksheets:
            if sheet.title in ("Dashboard", "Chart Data"):
                continue  # custom layout above
            sheet.freeze_panes = "A2"
            sheet.sheet_properties.pageSetUpPr.fitToPage = True
            sheet.page_setup.paperSize = sheet.PAPERSIZE_A4
            sheet.page_setup.fitToWidth = 1
            sheet.page_setup.fitToHeight = 0
            sheet.page_margins.left = sheet.page_margins.right = 0.4
            sheet.page_margins.top = sheet.page_margins.bottom = 0.5
            sheet.print_title_rows = "1:1"
            sheet.oddHeader.center.text = (
                f"AI Data Analyst Agent — {sheet.title}")
            sheet.oddHeader.center.size = 9
            sheet.oddFooter.center.text = "Page &P of &N"
            sheet.oddFooter.center.size = 9
            if sheet.title in ("Summary", "KPIs"):
                sheet.sheet_properties.tabColor = \
                    _accent.lstrip("#").upper()
            if sheet.max_row > 1 and sheet.max_column > 1:
                sheet.auto_filter.ref = sheet.dimensions
            raw_headers = [str(c.value or "") for c in sheet[1]]
            metric_idx = (raw_headers.index("metric") + 1
                          if "metric" in raw_headers else None)
            # Pretty headers everywhere except the machine-readable
            # long-form Dashboard Data table (chart/group/series/
            # value is its documented shape for pivots).
            seen_headers = {}
            for cell, raw in zip(sheet[1], raw_headers):
                if sheet.title == "Dashboard Data":
                    label = raw
                else:
                    label = pretty_label(raw) if raw else raw
                    seen_headers[label.lower()] = \
                        seen_headers.get(label.lower(), 0) + 1
                    if seen_headers[label.lower()] > 1:
                        label = f"{label} ({seen_headers[label.lower()]})"
                cell.value = _escape_cell_text(label)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(wrap_text=True,
                                           vertical="center",
                                           horizontal="center")
                cell.border = cell_border
            sheet.row_dimensions[1].height = 32
            columns = list(sheet.columns)
            total_width = 0
            for idx, column in enumerate(columns, 1):
                cells = list(column)
                header = raw_headers[idx - 1].lower() \
                    if idx <= len(raw_headers) else ""
                numeric = [c.value for c in cells[1:]
                           if isinstance(c.value, (int, float))
                           and not isinstance(c.value, bool)]
                max_abs = max((abs(float(v)) for v in numeric),
                              default=0)
                fractional = any(float(v) % 1 for v in numeric)
                for cell in cells[1:]:
                    if isinstance(cell.value, str):
                        cell.value = _escape_cell_text(cell.value)
                        if metric_idx and idx == metric_idx:
                            cell.value = pretty_label(cell.value)
                    if isinstance(cell.value, bool):
                        cell.alignment = Alignment(
                            horizontal="center", vertical="top")
                    elif isinstance(cell.value, (int, float)):
                        metric_name = str(sheet.cell(
                            row=cell.row, column=metric_idx).value
                            or "").lower() if metric_idx else ""
                        label = header + " " + metric_name
                        if "rental rate" not in label \
                                and "rental_rate" not in label and any(
                                h in label for h in (
                                    "pct", "percent", "margin", "rate",
                                    "share", "%")):
                            # Fraction (0.167) vs percent points
                            # (16.7): format must match the storage
                            # or the sheet shows 0.2% / 1670%.
                            cell.number_format = (
                                '0.0%' if max_abs <= 1 else '0.0"%"')
                        elif any(h in label for h in (
                                "sales", "profit", "revenue", "amount",
                                "price", "salary", "cost", "fees",
                                "close", "billing", "income")):
                            cell.number_format = (
                                f"{_symbol}#,##0.00" if fractional
                                else f"{_symbol}#,##0")
                        elif "score" in label:
                            cell.number_format = '0.0'
                        elif fractional:
                            cell.number_format = '#,##0.00'
                        else:
                            cell.number_format = '#,##0'
                        cell.alignment = Alignment(
                            horizontal="right", vertical="top",
                            indent=1)
                    elif hasattr(cell.value, "strftime"):
                        cell.number_format = "yyyy-mm-dd"
                        cell.alignment = Alignment(
                            horizontal="center", vertical="top")
                    elif isinstance(cell.value, str) \
                            and len(cell.value) > 45:
                        cell.alignment = Alignment(
                            wrap_text=True, vertical="top")
                    if cell.row <= 5000:
                        cell.border = cell_border
                        if cell.row % 2 == 0:
                            cell.fill = band_fill
                sample = [str(c.value)[:60] for c in cells[:301]
                          if c.value is not None]
                pretty = pretty_label(raw_headers[idx - 1]) \
                    if idx <= len(raw_headers) else ""
                width = min(48, max(
                    13, len(pretty) + 3,
                    max((len(v) for v in sample), default=13) + 2))
                if numeric:
                    width = min(24, max(15, width))
                sheet.column_dimensions[
                    get_column_letter(idx)].width = width
                total_width += width
            # Wrapped long text needs row height or LibreOffice/
            # Excel clip it behind the next row.
            for row_cells in sheet.iter_rows(min_row=2):
                needed = 15
                for cell in row_cells:
                    if isinstance(cell.value, str) \
                            and len(cell.value) > 45:
                        width = sheet.column_dimensions[
                            get_column_letter(cell.column)].width or 13
                        lines = -(-len(cell.value) // max(10, int(width)))
                        needed = max(needed, min(90, lines * 15))
                if needed > 15:
                    sheet.row_dimensions[row_cells[0].row].height = needed
            sheet.page_setup.orientation = (
                "landscape" if sheet.max_column > 6
                or total_width > 110 else "portrait")
    return buffer.getvalue()



# ---------------------------------------------------------------- PDF
# Fonts: NotoSans (Latin + ₹) is the base family and
# NotoSansDevanagari is used only for Devanagari runs. The bundled
# Devanagari font has NO Latin glyphs, so using it as the base font
# (the old behaviour) rendered every English word invisible while
# digits/₹ still showed. Both families are OFL-1.1 (assets/fonts/).
_PDF_FONT = "NotoSans"
_PDF_FONT_BOLD = "NotoSans-Bold"
_PDF_DEVA_FONT = "NotoSansDevanagari"
_PDF_DEVA_FONT_BOLD = "NotoSansDevanagari-Bold"
_PDF_PALETTE = ["#1f4e79", "#ed7d31", "#70ad47", "#bf8f00", "#7030a0",
                "#c00000", "#2e75b6", "#0096c7", "#7f7f7f", "#385723"]
_PDF_SYMBOL_MAP = {
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>",
    "↑": "up", "↓": "down", "▲": "up", "▼": "down",
    "⬆": "up", "⬇": "down", "✓": "Yes", "✔": "Yes",
    "✗": "No", "✘": "No", "✖": "No", "≤": "<=", "≥": ">=",
    "≈": "~", "∞": "inf", "−": "-", "●": "•", "○": "o",
    "■": "", "□": "", "▪": "•", "★": "", "☆": "", "⚠": "",
}


def _register_pdf_fonts() -> bool:
    """Register the bundled Noto fonts once; False if files missing."""
    try:
        import os

        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        font_dir = os.path.join(os.path.dirname(__file__), "..",
                                "assets", "fonts")
        registered = set(pdfmetrics.getRegisteredFontNames())
        for name, filename in (
                (_PDF_FONT, "NotoSans-Regular.ttf"),
                (_PDF_FONT_BOLD, "NotoSans-Bold.ttf"),
                (_PDF_DEVA_FONT, "NotoSansDevanagari-Regular.ttf"),
                (_PDF_DEVA_FONT_BOLD, "NotoSansDevanagari-Bold.ttf")):
            if name not in registered:
                pdfmetrics.registerFont(
                    TTFont(name, os.path.join(font_dir, filename)))
        pdfmetrics.registerFontFamily(
            _PDF_FONT, normal=_PDF_FONT, bold=_PDF_FONT_BOLD,
            italic=_PDF_FONT, boldItalic=_PDF_FONT_BOLD)
        pdfmetrics.registerFontFamily(
            _PDF_DEVA_FONT, normal=_PDF_DEVA_FONT,
            bold=_PDF_DEVA_FONT_BOLD, italic=_PDF_DEVA_FONT,
            boldItalic=_PDF_DEVA_FONT_BOLD)
        return True
    except Exception:
        return False


def _is_devanagari(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f"


def _pdf_clean_text(text, strip: bool = True) -> str:
    """Plain text that the bundled fonts can actually draw.

    Emoji and dingbats have no glyph in NotoSans/Devanagari and
    would render as black boxes, so they are dropped; arrows and
    math symbols become readable ASCII equivalents.
    """
    s = "" if text is None else str(text)
    for src, dst in _PDF_SYMBOL_MAP.items():
        s = s.replace(src, dst)
    out = []
    for i, ch in enumerate(s):
        code = ord(ch)
        if ch in "\u200c\u200d":  # ZWNJ/ZWJ: keep inside Hindi words
            prev = s[i - 1] if i else ""
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if _is_devanagari(prev) or _is_devanagari(nxt):
                out.append(ch)
            continue
        if (code == 0xFE0F or code == 0x20E3
                or 0x1F000 <= code <= 0x1FAFF
                or 0x2600 <= code <= 0x27BF
                or 0x2B00 <= code <= 0x2BFF):
            continue
        out.append(ch)
    s = "".join(out).replace("\xa0", " ").replace("\t", " ")
    s = re.sub(r" {2,}", " ", s)
    return s.strip() if strip else s


def _pdf_runs(text: str) -> list[tuple[str, str]]:
    """Split cleaned text into (segment, kind) runs.

    kind is "deva" (Devanagari font), "rupee" (₹ + its amount, in
    NotoSans even when the base font is Times/Courier) or "plain".
    """
    runs: list[tuple[str, str]] = []
    current, kind = "", None
    for ch in text:
        if _is_devanagari(ch) or ch in "\u200c\u200d":
            ch_kind = "deva"
        elif ch == "₹" or (kind == "rupee" and ch in "0123456789,."):
            ch_kind = "rupee"
        else:
            ch_kind = "plain"
        if current and ch_kind != kind:
            runs.append((current, kind))
            current = ""
        current += ch
        kind = ch_kind
    if current:
        runs.append((current, kind))
    return runs


def _pdf_run_font(kind: str, base_font: str, bold: bool,
                  fonts_ok: bool) -> str:
    if fonts_ok and kind == "deva":
        return _PDF_DEVA_FONT_BOLD if bold else _PDF_DEVA_FONT
    if fonts_ok and kind == "rupee":
        return _PDF_FONT_BOLD if bold else _PDF_FONT
    return base_font


def _pdf_markup(text, *, bold: bool = False, allow_bold: bool = False,
                fonts_ok: bool = True) -> str:
    """Paragraph markup: escaped, glyph-safe, Devanagari wrapped.

    Only intentional <b> tags survive (allow_bold); every other
    angle bracket in data text is escaped so a category literally
    named "<b>x</b>" cannot break or restyle the report.
    """
    import html as _html

    source = "" if text is None else str(text)
    parts = re.split(r"(<b>|</b>)", source) if allow_bold else [source]
    in_bold = False
    out = []
    for part in parts:
        if part == "<b>":
            in_bold = True
            out.append(part)
            continue
        if part == "</b>":
            in_bold = False
            out.append(part)
            continue
        cleaned = _pdf_clean_text(part, strip=False)
        for segment, kind in _pdf_runs(cleaned):
            if not fonts_ok and kind == "rupee":
                segment = segment.replace("₹", "Rs. ")
                out.append(_html.escape(segment))
            elif fonts_ok and kind in ("deva", "rupee"):
                name = _pdf_run_font(kind, _PDF_FONT, bold or in_bold,
                                     fonts_ok)
                out.append(f'<font name="{name}">'
                           f'{_html.escape(segment)}</font>')
            else:
                out.append(_html.escape(segment))
    return "".join(out).strip()


def _pdf_text_width(text, font: str, size: float, *,
                    bold: bool = False, fonts_ok: bool = True) -> float:
    from reportlab.pdfbase.pdfmetrics import stringWidth

    is_bold = bold or font.endswith("-Bold") or font.endswith("-bold")
    total = 0.0
    for segment, kind in _pdf_runs(_pdf_clean_text(text)):
        name = _pdf_run_font(kind, font, is_bold, fonts_ok)
        try:
            total += stringWidth(segment, name, size)
        except Exception:
            total += stringWidth(segment, "Helvetica", size)
    return total


def _drawing_text(target, x, y, text, font, size, color,
                  anchor: str = "start", *, bold: bool = False,
                  fonts_ok: bool = True) -> float:
    """Add segmented text to a Drawing/Group; returns its width.

    Canvas/String shapes take a single font, so Devanagari and ₹
    runs are drawn as adjacent Strings in their own font.
    """
    from reportlab.graphics.shapes import String

    is_bold = bold or font.endswith("-Bold")
    runs = _pdf_runs(_pdf_clean_text(text))
    widths = [_pdf_text_width(seg, font, size, bold=is_bold,
                              fonts_ok=fonts_ok) for seg, _ in runs]
    total = sum(widths)
    cursor = x if anchor == "start" else (
        x - total if anchor == "end" else x - total / 2)
    for (segment, kind), width in zip(runs, widths):
        if segment.strip() or segment:
            name = _pdf_run_font(kind, font, is_bold, fonts_ok)
            if not fonts_ok and kind == "rupee":
                segment = segment.replace("₹", "Rs. ")
            target.add(String(cursor, y, segment, fontName=name,
                              fontSize=size, fillColor=color,
                              textAnchor="start"))
        cursor += width
    return total


def _trim_decimals(text: str, keep: int = 0) -> str:
    if "." not in text:
        return text
    whole, frac = text.split(".", 1)
    frac = frac.rstrip("0")
    if len(frac) < keep:
        frac = frac.ljust(keep, "0")
    return whole + ("." + frac if frac else "")


def _exact_number(value: float) -> str:
    """Indian-grouped number keeping the value's real decimals."""
    number = float(value)
    if number == int(number) or abs(number) >= 1e15:
        return format_number(number, decimals=0)
    decimals = 4 if abs(number) < 10 else 2
    return _trim_decimals(format_number(number, decimals=decimals))


def _pdf_format_cell(value, column: str = "") -> str:
    """One table cell as stakeholder text (never truncated)."""
    if value is None:
        return ""
    try:
        if not isinstance(value, (list, tuple, dict)) and pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool,)) or type(value).__name__ == "bool_":
        return "Yes" if value else "No"
    if isinstance(value, pd.Timestamp) or hasattr(value, "strftime") \
            and type(value).__name__ in ("datetime", "date"):
        try:
            stamp = pd.Timestamp(value)
            if stamp.hour or stamp.minute:
                return stamp.strftime("%Y-%m-%d %H:%M")
            return stamp.strftime("%Y-%m-%d")
        except Exception:
            return str(value)
    if isinstance(value, (int,)) or type(value).__name__ in (
            "int64", "int32", "uint64"):
        return format_number(int(value), decimals=0)
    if isinstance(value, float) or type(value).__name__ in (
            "float64", "float32"):
        number = float(value)
        label = str(column).lower()
        if "rental rate" not in label and "rental_rate" not in label \
                and any(h in label for h in
                        ("pct", "percent", "margin", "rate", "share",
                         "%")):
            return _trim_decimals(f"{number:.2f}", keep=1) + "%"
        return _exact_number(number)
    text = _pdf_clean_text(value)
    return re.sub(r"^(\d{4}-\d{2}-\d{2})[ T]00:00:00$", r"\1", text)


# Column priority for wide tables: stakeholder meaning first,
# diagnostics/metadata last. Unknown numeric columns outrank
# unknown long-text columns because they fit in less width.
_PDF_COLUMN_PRIORITY = {
    "column": 96, "month": 96, "date": 94, "priority": 94,
    "insight": 92, "evidence": 88, "action": 90,
    "suggested_action": 84, "why_unusual": 88, "issues": 90,
    "severity": 88, "score": 82, "confidence": 78,
    "inferred_type": 80, "missing": 84, "missing_pct": 84,
    "unique_values": 76, "actual": 86, "expected_median": 80,
    "deviation_pct": 86, "measure": 82, "model": 88, "rank": 86,
    "winner": 80, "backtest_mae": 80, "backtest_rmse": 78,
    "backtest_mape_pct": 82, "note": 72, "predicted": 88,
    "lower": 80, "upper": 80, "segment": 90, "customer": 88,
    "customer_id": 88, "risk": 86, "churn_risk": 86,
    "type": 60, "current_dtype": 30, "date_format": 25,
    "sentinel_labels": 35, "type_issues": 40, "invalid_values": 45,
    "outliers_iqr": 55, "recommended_missing": 35,
    "recommendation_reason": 30, "tied": 35, "episode": 40,
    "months_in_episode": 35, "age_months": 35,
    "priority_score": 45, "anomaly_score": 50,
}


def _pdf_table_layout(frame: pd.DataFrame, formatted: list[list[str]],
                      font: str, size: float, available: float, *,
                      fonts_ok: bool = True,
                      priority_overrides: dict | None = None):
    """Pick readable columns + widths for a PDF table.

    Returns (selected_indices, widths_pt, omitted_column_names).
    A table that fits keeps every column; a wide one keeps the
    highest-priority columns that fit at a readable width instead
    of squeezing 16 columns into illegible slivers. Numeric
    columns are never narrower than their longest exact value.
    """
    columns = list(frame.columns)
    infos = []
    for idx, col in enumerate(columns):
        header = pretty_label(str(col))
        values = [row[idx] for row in formatted] or [""]
        numeric = bool(values) and all(
            re.fullmatch(r"[₹$€£]?-?[\d,]+(\.\d+)?%?", v.strip())
            for v in values if v.strip())
        longest = max((_pdf_text_width(v, font, size,
                                       fonts_ok=fonts_ok)
                       for v in values), default=0)
        header_word = max((_pdf_text_width(w, font, size, bold=True,
                                           fonts_ok=fonts_ok)
                           for w in header.split()), default=0)
        header_full = _pdf_text_width(header, font, size, bold=True,
                                      fonts_ok=fonts_ok)
        if numeric:
            min_w = max(longest, min(header_word, 72)) + 11
            desired = max(min_w, min(header_full + 11, 96))
        else:
            lengths = sorted(len(v) for v in values)
            p75_len = lengths[int(0.9 * (len(lengths) - 1))] \
                if lengths else 0
            # Never narrower than the longest single word, or names
            # like "salesperson"/"Hyderabad" break mid-word.
            longest_word = max(
                (_pdf_text_width(word, font, size, fonts_ok=fonts_ok)
                 for v in values for word in v.split()), default=0)
            min_w = max(38.0, min(longest_word, 84) + 11,
                        min(header_word, 72) + 11)
            desired = min(170.0, max(min_w, header_full + 11,
                                     p75_len * size * 0.50))
        priority = (priority_overrides or {}).get(
            str(col).strip().lower(),
            _PDF_COLUMN_PRIORITY.get(str(col).strip().lower(),
                                     52 if numeric else 44))
        if str(col).strip().lower() == "type" and \
                "inferred_type" in [str(c).lower() for c in columns]:
            priority = 15  # inferred_type already says this
        if idx == 0:
            priority = max(priority, 97)
        infos.append({"idx": idx, "min": min_w, "desired": desired,
                      "priority": priority, "numeric": numeric})
    compact_numeric = sum(1 for i in infos if i["numeric"]) \
        >= len(infos) - 1 and all(i["min"] <= 52 for i in infos)
    if sum(i["min"] for i in infos) <= available and \
            (len(infos) <= 8 or compact_numeric):
        selected = infos
    else:
        selected, used = [], 0.0
        for info in sorted(infos, key=lambda i: (-i["priority"],
                                                 i["idx"])):
            if len(selected) >= 8:
                break
            if selected and used + info["min"] > available:
                continue
            selected.append(info)
            used += info["min"]
        selected.sort(key=lambda i: i["idx"])
    total_min = sum(i["min"] for i in selected) or 1
    extra = max(0.0, available - total_min)
    growth = sum(max(0.0, i["desired"] - i["min"]) for i in selected)
    widths = []
    for info in selected:
        share = (max(0.0, info["desired"] - info["min"]) / growth
                 if growth else 1 / len(selected))
        widths.append(info["min"] + extra * share)
    scale = available / (sum(widths) or 1)
    widths = [w * scale for w in widths]
    chosen = {i["idx"] for i in selected}
    omitted = [pretty_label(str(c)) for i, c in enumerate(columns)
               if i not in chosen]
    return [i["idx"] for i in selected], widths, omitted


def _chart_series(chart: dict):
    """(labels, [(series_name, [values])], x_column) for a chart spec."""
    data = chart.get("data")
    if data is None:
        rows = chart.get("rows") or []
        data = pd.DataFrame(rows)
    if data is None or len(data) == 0 or not len(data.columns):
        return [], [], None
    x_col = chart.get("x")
    if x_col not in data.columns:
        x_col = data.columns[0]
    y = chart.get("y")
    if isinstance(y, (list, tuple)):
        series_cols = [c for c in y if c in data.columns]
    elif y in data.columns:
        series_cols = [y]
    else:
        series_cols = [c for c in data.columns
                       if c != x_col and c != "partial"
                       and pd.api.types.is_numeric_dtype(data[c])]
    labels = []
    for value in data[x_col].tolist():
        if isinstance(value, pd.Timestamp):
            labels.append(value.strftime("%Y-%m"))
        else:
            labels.append(_pdf_clean_text(value))
    series = []
    for col in series_cols:
        values = []
        for value in pd.to_numeric(data[col], errors="coerce").tolist():
            values.append(None if pd.isna(value) else float(value))
        series.append((str(col), values))
    return labels, series, x_col


def _chart_value_kind(chart: dict) -> tuple[str, str]:
    """(kind, symbol/unit) deciding how chart values are labelled.

    Counts are never money/percent even when the underlying measure
    is (Records by Department must not show ₹), percent measures
    keep %, stated currency keeps its symbol, and units stated in
    the measure name (°C, mm, km/h, hPa, minutes...) are shown.
    """
    aggregation = str(chart.get("aggregation") or "")
    measure = str(chart.get("measure") or "")
    if aggregation in ("count", "nunique", "distribution", "totals"):
        return "count", ""
    unit = measure_unit(measure)
    if chart.get("value_format") == "percent" or unit == "%":
        return "percent", "%"
    symbol = str(chart.get("currency_symbol") or "")
    if symbol:
        return "currency", symbol
    if unit:
        return "unit", unit
    tokens = set(re.split(r"[^a-z]+", measure.lower()))
    for token, label in (("minutes", "min"), ("minute", "min"),
                         ("seconds", "sec"), ("second", "sec"),
                         ("hours", "hr"), ("hour", "hr"),
                         ("days", "days"), ("day", "days")):
        if token in tokens:
            return "unit", label
    return "number", ""


def _compact_number(value: float, keep_decimals: bool = False) -> str:
    number = float(value)
    sign = "-" if number < 0 else ""
    magnitude = abs(number)
    if magnitude >= 1e7:
        body = f"{magnitude / 1e7:.2f}"
        return sign + (body if keep_decimals
                       else _trim_decimals(body)) + " Cr"
    if magnitude >= 1e5:
        body = f"{magnitude / 1e5:.2f}"
        return sign + (body if keep_decimals
                       else _trim_decimals(body)) + " L"
    return _exact_number(number)


def _format_chart_value(value, chart: dict, *, compact: bool = False) -> str:
    """Chart value with its currency/percent/unit, exact by default."""
    if value is None:
        return ""
    kind, mark = _chart_value_kind(chart)
    number = float(value)
    if kind == "percent":
        if compact:
            return _trim_decimals(f"{number:.1f}", keep=1) + "%"
        return _trim_decimals(f"{number:.2f}", keep=1) + "%"
    if kind == "currency":
        body = _compact_number(number, keep_decimals=True) if compact else _exact_number(number)
        return f"-{mark}{body[1:]}" if body.startswith("-") \
            else f"{mark}{body}"
    if kind == "unit":
        body = _compact_number(number, keep_decimals=True) if compact else _exact_number(number)
        return f"{body} {mark}"
    return _compact_number(number, keep_decimals=True) if compact else _exact_number(number)


def _format_axis_tick(value: float, chart: dict) -> str:
    """Short axis tick; the axis label carries the unit."""
    kind, mark = _chart_value_kind(chart)
    if kind == "percent":
        return _trim_decimals(f"{float(value):.1f}", keep=0) + "%"
    if kind == "currency":
        body = _compact_number(value)
        return f"-{mark}{body[1:]}" if body.startswith("-") \
            else f"{mark}{body}"
    return _compact_number(value)


def _chart_axis_label(chart: dict) -> str:
    kind, mark = _chart_value_kind(chart)
    aggregation = str(chart.get("aggregation") or "")
    if kind == "count":
        if aggregation == "nunique":
            return f"Distinct {pretty_label(chart.get('measure'))}"
        title = _pdf_clean_text(chart.get("title"))
        return "Orders" if title.lower().startswith("orders") \
            else "Records"
    label = pretty_label(chart.get("measure"))
    if kind == "percent" and "%" not in label:
        label += " (%)"
    elif kind == "currency" and mark not in label:
        label += f" ({mark})"
    elif kind == "unit" and mark not in label:
        label += f" ({mark})"
    return label


def _chart_value_header(chart: dict) -> str:
    """Stakeholder header for the single-series value column."""
    kind, mark = _chart_value_kind(chart)
    if kind == "count":
        return _chart_axis_label(chart)
    title = _pdf_clean_text(chart.get("title"))
    if chart.get("kind") == "category" and " by " in title:
        header = title.split(" by ")[0].strip()
        header = re.sub(r"^Top \d+ ", "", header)
    else:
        header = pretty_label(chart.get("measure"))
    if kind == "currency" and mark not in header:
        header += f" ({mark})"
    elif kind == "percent" and "%" not in header:
        header += " (%)"
    elif kind == "unit" and mark not in header:
        header += f" ({mark})"
    return header


def _nice_ticks(low: float, high: float, target: int = 5):
    """Round axis ticks covering [low, high]; returns (ticks, lo, hi)."""
    import math

    if low == high:
        pad = abs(low) * 0.1 or 1.0
        low, high = low - pad, high + pad
    span = high - low
    raw_step = span / max(target, 1)
    magnitude = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / magnitude
    step = magnitude * (1 if norm <= 1 else 2 if norm <= 2 else
                        2.5 if norm <= 2.5 else 5 if norm <= 5 else 10)
    start = math.floor(low / step) * step
    end = math.ceil(high / step) * step
    ticks, tick = [], start
    while tick <= end + step * 1e-9:
        ticks.append(round(tick, 10))
        tick += step
    return ticks, start, end


def _wrap_label(text: str, font: str, size: float, max_width: float,
                fonts_ok: bool = True) -> list[str]:
    words = _pdf_clean_text(text).split()
    if not words:
        return [""]
    lines, current = [], words[0]
    for word in words[1:]:
        trial = current + " " + word
        if _pdf_text_width(trial, font, size, fonts_ok=fonts_ok) \
                <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _chart_drawing(chart: dict, width: float = 510.0,
                   accent: str = "#1f4e79", *, fonts_ok: bool = True,
                   base_font: str = _PDF_FONT,
                   bold_font: str = _PDF_FONT_BOLD):
    """Real vector chart (reportlab.graphics shapes, no matplotlib).

    Trend -> line, share with few groups -> donut, otherwise bars
    (horizontal when labels are many/long). Bars keep a zero
    baseline; lines use a padded data range so a 29-36 °C trend is
    not flattened against zero. Value labels are compact; the
    table under the chart carries the exact values.
    """
    import math

    from reportlab.graphics.shapes import (Circle, Drawing, Group, Line,
                                           Polygon, Rect, Wedge)
    from reportlab.lib import colors

    labels, series, _x_col = _chart_series(chart)
    if not labels or not series:
        return None
    flat = [v for _name, values in series for v in values
            if v is not None]
    if not flat:
        return None
    chart_type = str(chart.get("default_chart")
                     or chart.get("chart_type") or "")
    if chart_type.lower() == "table":
        return None
    kind = str(chart.get("kind") or "")
    single = len(series) == 1
    values = series[0][1] if single else []
    if chart_type in ("Donut", "Pie") or (
            chart.get("purpose") == "share" and single
            and 2 <= len(labels) <= 6):
        mode = "donut"
        if not single or len(labels) > 8 or any(
                v is None or v <= 0 for v in values):
            mode = "bar"
    elif kind == "trend" or chart_type in ("Line", "Area"):
        mode = "area" if chart_type == "Area" else "line"
    elif chart_type == "Horizontal bar":
        mode = "hbar"
    else:
        mode = "bar"
    if mode == "bar" and single and (
            len(labels) >= 9
            or max((len(label) for label in labels), default=0) > 18):
        mode = "hbar"
    if not single and mode in ("bar", "hbar", "donut"):
        mode = "line"

    font = base_font if fonts_ok else "Helvetica"
    bold = bold_font if fonts_ok else "Helvetica-Bold"
    palette = [accent] + [c for c in _PDF_PALETTE
                          if c.lower() != str(accent).lower()]
    ink = colors.HexColor("#243447")
    grey = colors.HexColor("#5b6b7c")
    grid = colors.HexColor("#d9e2ec")
    axis_colour = colors.HexColor("#8a97a5")
    negative = colors.HexColor("#c00000")
    label_size, tick_size = 7.5, 7.0

    def text(target, x, y, content, size=label_size, colour=ink,
             anchor="start", use_bold=False):
        return _drawing_text(target, x, y, content,
                             bold if use_bold else font, size, colour,
                             anchor, bold=use_bold, fonts_ok=fonts_ok)

    def text_width(content, size=label_size, use_bold=False):
        return _pdf_text_width(content, bold if use_bold else font,
                               size, bold=use_bold, fonts_ok=fonts_ok)

    # ---------------------------------------------------------- donut
    if mode == "donut":
        height = 188.0
        drawing = Drawing(width, height)
        total = sum(values)
        centre_x, centre_y, radius = 128.0, height / 2, 74.0
        hole = 0.0 if chart_type == "Pie" else 44.0
        cumulative = 0.0
        for i, value in enumerate(values):
            share = value / total
            start_angle = 90 - (cumulative + share) * 360
            end_angle = 90 - cumulative * 360
            drawing.add(Wedge(
                centre_x, centre_y, radius, start_angle, end_angle,
                fillColor=colors.HexColor(palette[i % len(palette)]),
                strokeColor=colors.white, strokeWidth=1.5))
            cumulative += share
        if hole:
            drawing.add(Circle(centre_x, centre_y, hole,
                               fillColor=colors.white,
                               strokeColor=None))
            centre_text = _format_chart_value(total, chart, compact=True) \
                if _chart_value_kind(chart)[0] != "count" \
                else _exact_number(total)
            text(drawing, centre_x, centre_y + 3, centre_text, size=11,
                 anchor="middle", use_bold=True)
            text(drawing, centre_x, centre_y - 11, "Total", size=7.5,
                 colour=grey, anchor="middle")
        legend_x = centre_x + radius + 26
        row_h = min(30.0, (height - 16) / max(len(labels), 1))
        legend_top = centre_y + row_h * len(labels) / 2
        for i, (label, value) in enumerate(zip(labels, values)):
            y = legend_top - row_h * i - row_h / 2
            drawing.add(Rect(legend_x, y - 1, 10, 10,
                              fillColor=colors.HexColor(
                                  palette[i % len(palette)]),
                              strokeColor=None))
            share_pct = value / total * 100
            detail = (f"{share_pct:.1f}% · "
                      f"{_format_chart_value(value, chart, compact=True)}")
            label_lines = _wrap_label(label, font, 8.5,
                                      width - legend_x - 20, fonts_ok)
            if len(label_lines) == 1 and text_width(
                    f"{label} — {detail}", 8.5) <= width - legend_x - 20:
                text(drawing, legend_x + 16, y,
                     f"{label} — {detail}", size=8.5)
            else:
                line_y = y + 5 + (len(label_lines) - 1) * 5
                for line in label_lines[:2]:
                    text(drawing, legend_x + 16, line_y, line, size=8.5)
                    line_y -= 10
                text(drawing, legend_x + 16, line_y + 3, detail,
                     size=7.5, colour=grey)
        return drawing

    # ---------------------------------------------- horizontal bars
    if mode == "hbar":
        wrapped = [_wrap_label(label, font, label_size, 118, fonts_ok)
                   for label in labels]
        label_w = max((text_width(line) for lines in wrapped
                       for line in lines), default=40) + 10
        label_w = min(label_w, 132.0)
        value_labels = [_format_chart_value(v, chart, compact=True)
                        for v in values]
        right_w = max((text_width(v, label_size, True)
                       for v in value_labels), default=30) + 12
        row_h = 24.0 if any(len(lines) > 1 for lines in wrapped) \
            else 20.0
        top, bottom = 26.0, 30.0
        height = top + bottom + row_h * len(labels)
        drawing = Drawing(width, height)
        plot_left, plot_right = label_w, width - right_w
        plot_top, plot_bottom = height - top, bottom
        low = min(0.0, min(flat))
        high = max(0.0, max(flat))
        if high > 0:
            high *= 1.04
        if low < 0:
            low *= 1.10
        ticks, tick_low, tick_high = _nice_ticks(low, high)
        span = (tick_high - tick_low) or 1

        def x_pos(value):
            return plot_left + (value - tick_low) / span \
                * (plot_right - plot_left)

        text(drawing, plot_left, height - 13, _chart_axis_label(chart),
             size=7.5, colour=grey)
        for tick in ticks:
            x = x_pos(tick)
            drawing.add(Line(x, plot_bottom, x, plot_top,
                             strokeColor=grid, strokeWidth=0.5))
            text(drawing, x, plot_bottom - 13,
                 _format_axis_tick(tick, chart), size=tick_size,
                 colour=grey, anchor="middle")
        zero_x = x_pos(0)
        drawing.add(Line(zero_x, plot_bottom, zero_x, plot_top,
                         strokeColor=axis_colour, strokeWidth=0.8))
        bar_h = min(14.0, row_h - 6)
        for i, (label, value) in enumerate(zip(labels, values)):
            centre_y = plot_top - row_h * (i + 0.5)
            lines = wrapped[i]
            start_y = centre_y + (len(lines) - 1) * 4.5 - 2.5
            for j, line in enumerate(lines):
                text(drawing, plot_left - 7, start_y - j * 9, line,
                     anchor="end")
            if value is None:
                continue
            x_value = x_pos(value)
            drawing.add(Rect(min(zero_x, x_value), centre_y - bar_h / 2,
                             abs(x_value - zero_x), bar_h,
                             fillColor=negative if value < 0 else
                             colors.HexColor(palette[0]),
                             strokeColor=None))
            if value >= 0:
                text(drawing, x_value + 5, centre_y - 2.5,
                     value_labels[i], use_bold=True)
            else:
                text(drawing, x_value - 5, centre_y - 2.5,
                     value_labels[i], anchor="end", use_bold=True)
        return drawing

    # ------------------------------------------- vertical bars / line
    tick_labels_probe = [_format_axis_tick(v, chart) for v in
                         _nice_ticks(min(flat), max(flat))[0]]
    left_w = max((text_width(t, tick_size) for t in tick_labels_probe),
                 default=30) + 12
    slot = (width - left_w - 14) / max(len(labels), 1)
    rotate = max((text_width(label) for label in labels),
                 default=0) > slot - 4
    bottom = 58.0 if rotate else 30.0
    # Legend rows for multi-series lines (wrap instead of overflow).
    legend_rows: list[list[tuple[str, str]]] = []
    if len(series) > 1:
        row, row_w = [], 0.0
        for i, (name, _vals) in enumerate(series):
            item_w = 16 + text_width(name, 7.5) + 14
            if row and row_w + item_w > width - left_w - 10:
                legend_rows.append(row)
                row, row_w = [], 0.0
            row.append((name, palette[i % len(palette)]))
            row_w += item_w
        if row:
            legend_rows.append(row)
    top = 26.0 + 13 * len(legend_rows)
    height = 196.0 + 13 * len(legend_rows) + (28 if rotate else 0)
    drawing = Drawing(width, height)
    plot_left, plot_right = left_w, width - 14
    plot_top, plot_bottom = height - top, bottom
    if mode == "bar":
        low, high = min(0.0, min(flat)), max(0.0, max(flat))
        if high > 0:
            high *= 1.10
        if low < 0:
            low *= 1.14
        if _chart_value_kind(chart)[0] == "percent":
            if max(flat) <= 100:
                high = min(high, 100.0)
            if min(flat) >= 0:
                low = max(low, 0.0)
    else:
        low, high = min(flat), max(flat)
        pad = (high - low) * 0.12 or abs(high) * 0.1 or 1.0
        low, high = low - pad, high + pad
        if _chart_value_kind(chart)[0] == "percent":
            if min(flat) >= 0:
                low = max(low, 0.0)
            if max(flat) <= 100:
                high = min(high, 100.0)
    ticks, tick_low, tick_high = _nice_ticks(low, high)
    span = (tick_high - tick_low) or 1

    def y_pos(value):
        return plot_bottom + (value - tick_low) / span \
            * (plot_top - plot_bottom)

    def x_centre(i):
        return plot_left + slot * (i + 0.5)

    text(drawing, plot_left, height - 13, _chart_axis_label(chart),
         size=7.5, colour=grey)
    for r, row in enumerate(legend_rows):
        cursor = plot_left
        y = height - 26 - 13 * r
        for name, colour in row:
            drawing.add(Rect(cursor, y - 1, 10, 7,
                              fillColor=colors.HexColor(colour),
                              strokeColor=None))
            cursor += 14
            cursor += text(drawing, cursor, y, name, size=7.5) + 14
    for tick in ticks:
        y = y_pos(tick)
        drawing.add(Line(plot_left, y, plot_right, y,
                         strokeColor=grid, strokeWidth=0.5))
        text(drawing, plot_left - 5, y - 2.5,
             _format_axis_tick(tick, chart), size=tick_size,
             colour=grey, anchor="end")
    if tick_low <= 0 <= tick_high:
        drawing.add(Line(plot_left, y_pos(0), plot_right, y_pos(0),
                         strokeColor=axis_colour, strokeWidth=0.8))
    drawing.add(Line(plot_left, plot_bottom, plot_left, plot_top,
                     strokeColor=axis_colour, strokeWidth=0.8))

    # Category / month labels under the axis.
    step = 1
    if len(labels) > 16:
        step = math.ceil(len(labels) / 12)
    for i, label in enumerate(labels):
        if i % step:
            continue
        x = x_centre(i)
        if rotate:
            group = Group()
            _drawing_text(group, 0, 0, label, font, label_size, ink,
                          anchor="end", fonts_ok=fonts_ok)
            angle = math.radians(30)
            group.transform = (math.cos(angle), math.sin(angle),
                               -math.sin(angle), math.cos(angle),
                               x, plot_bottom - 8)
            drawing.add(group)
        else:
            text(drawing, x, plot_bottom - 14, label, anchor="middle")

    if mode == "bar":
        bar_w = min(54.0, slot * 0.62)
        zero_y = y_pos(0)
        for i, value in enumerate(values):
            if value is None:
                continue
            x = x_centre(i)
            y_value = y_pos(value)
            drawing.add(Rect(x - bar_w / 2, min(zero_y, y_value),
                             bar_w, abs(y_value - zero_y),
                             fillColor=negative if value < 0 else
                             colors.HexColor(palette[0]),
                             strokeColor=None))
            label = _format_chart_value(value, chart, compact=True)
            if value >= 0:
                text(drawing, x, y_value + 4, label, anchor="middle",
                     use_bold=True)
            else:
                text(drawing, x, y_value - 11, label, anchor="middle",
                     use_bold=True)
        return drawing

    # Line / area, one polyline per series.
    end_labels = []
    for s_idx, (_name, series_values) in enumerate(series):
        colour = colors.HexColor(palette[s_idx % len(palette)])
        points = [(x_centre(i), y_pos(v))
                  for i, v in enumerate(series_values) if v is not None]
        if mode == "area" and len(points) > 1:
            base_y = y_pos(max(tick_low, 0.0)) \
                if tick_low <= 0 else plot_bottom
            polygon = [points[0][0], base_y]
            for px, py in points:
                polygon += [px, py]
            polygon += [points[-1][0], base_y]
            fill = colors.Color(colour.red, colour.green, colour.blue,
                                alpha=0.16)
            drawing.add(Polygon(polygon, fillColor=fill,
                                strokeColor=None))
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            drawing.add(Line(x1, y1, x2, y2, strokeColor=colour,
                             strokeWidth=1.8))
        for px, py in points:
            drawing.add(Circle(px, py, 2.3, fillColor=colour,
                               strokeColor=colors.white,
                               strokeWidth=0.7))
        present = [(i, v) for i, v in enumerate(series_values)
                   if v is not None]
        if not present:
            continue
        if single:
            marks = {present[0][0], present[-1][0],
                     max(present, key=lambda p: p[1])[0],
                     min(present, key=lambda p: p[1])[0]}
            lowest = min(present, key=lambda p: p[1])[0]
            highest = max(present, key=lambda p: p[1])[0]
        else:
            marks = {present[-1][0]}
            lowest = highest = None
        for i in sorted(marks):
            value = series_values[i]
            x, y = x_centre(i), y_pos(value)
            label = _format_chart_value(value, chart, compact=True)
            above = i != lowest or i == highest
            # End labels sit on the empty side of the line.
            if i == present[0][0] and len(present) > 1 \
                    and i not in (lowest, highest):
                above = present[1][1] <= value
            if i == present[-1][0] and len(present) > 1 \
                    and i not in (lowest, highest):
                above = present[-2][1] <= value
            if y > plot_top - 16:
                above = False
            if y < plot_bottom + 18:
                above = True
            if i == present[0][0] and len(labels) > 2:
                anchor, label_x = "start", x + 3
            elif i == present[-1][0] and len(labels) > 2:
                anchor, label_x = "end", x - 3
            else:
                anchor, label_x = "middle", x
            if single:
                text(drawing, label_x, y + 6 if above else y - 13,
                     label, anchor=anchor, use_bold=True)
            else:
                end_labels.append([label_x, y + 6, label])
    # Multi-series end labels: keep them from overlapping each other.
    end_labels.sort(key=lambda item: item[1])
    for i in range(1, len(end_labels)):
        if end_labels[i][1] - end_labels[i - 1][1] < 11:
            end_labels[i][1] = end_labels[i - 1][1] + 11
    for label_x, label_y, label in end_labels:
        text(drawing, label_x, label_y, label, anchor="end",
             use_bold=True)
    return drawing


def _pdf_kpi_frame(data: dict) -> pd.DataFrame:
    """KPI table with EXACT values (not the abbreviated card text)."""
    rows = []
    for card in data.get("kpi_cards") or []:
        exact = str(card.get("exact") or card.get("value") or "")
        detail = str(card.get("help") or "")
        # Help often repeats the exact value (sometimes without the
        # currency symbol); keep only the extra explanation
        # (formula, denominator, partial-month warning).
        detail = re.sub(
            r"^Exact(?: total)?: .*?(?:·|\.(?=\s+[A-Z])|$)",
            "", detail).strip(" .·")
        if detail in ("INR", "USD", "EUR", "GBP"):
            detail = f"Currency stated in file ({detail})"
        rows.append({"KPI": card.get("label", ""),
                     "Exact value": exact,
                     "How calculated": detail})
    return pd.DataFrame(rows)


def export_pdf(data: dict) -> bytes:
    """Professional PDF report (reportlab Platypus + graphics)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (KeepTogether, Paragraph,
                                    SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=15 * mm,
                            bottomMargin=15 * mm, leftMargin=15 * mm,
                            rightMargin=15 * mm,
                            title="AI Data Analyst Agent Report")
    available = doc.width  # 180mm on A4 with these margins
    styles = getSampleStyleSheet()
    _cust = data.get("customization") or {}
    _accent = _safe_accent(_cust.get("accent_color"))
    fonts_ok = _register_pdf_fonts()
    # Latin/₹ always have a real glyph: NotoSans by default, or the
    # user's serif/mono choice with ₹/Devanagari runs wrapped back
    # into the Noto families by _pdf_markup.
    _font_map = {"Georgia": ("Times-Roman", "Times-Bold"),
                 "Times New Roman": ("Times-Roman", "Times-Bold"),
                 "Courier New": ("Courier", "Courier-Bold")}
    if fonts_ok and _cust.get("font") in _font_map:
        _pdf_font, _bold_font = _font_map[_cust["font"]]
    elif fonts_ok:
        _pdf_font, _bold_font = _PDF_FONT, _PDF_FONT_BOLD
    else:
        _pdf_font, _bold_font = "Helvetica", "Helvetica-Bold"

    def markup(text, **kwargs):
        return _pdf_markup(text, fonts_ok=fonts_ok, **kwargs)

    # Stated currency only (from dashboard chart specs, which only
    # carry a symbol when the file states one) — never assumed.
    _report_currency = next(
        (c.get("currency_symbol") for c in data.get("charts") or []
         if c.get("currency_symbol")), "")
    _money_tokens = {"sales", "profit", "revenue", "amount", "price",
                     "salary", "cost", "fees", "billing", "charge",
                     "spend", "expense", "income", "predicted",
                     "lower", "upper", "backtest_mae", "backtest_rmse"}

    def money_cols(frame, measure=None):
        if not _report_currency or frame is None:
            return ()
        if measure is not None and not (
                set(re.split(r"[^a-z]+", str(measure).lower()))
                & _money_tokens):
            return ()
        return tuple(
            col for col in frame.columns
            if str(col).lower() in _money_tokens
            or set(re.split(r"[^a-z]+", str(col).lower()))
            & (_money_tokens - {"predicted", "lower", "upper"}))

    normal = ParagraphStyle(
        "ReportNormal", parent=styles["Normal"], fontName=_pdf_font,
        fontSize=9.5, leading=13.5, spaceAfter=4)
    bullet_style = ParagraphStyle(
        "ReportBullet", parent=normal, leftIndent=11,
        firstLineIndent=-8, spaceAfter=2.5)
    heading_style = ParagraphStyle(
        "ReportHeading", parent=styles["Heading2"],
        fontName=_bold_font, fontSize=13, leading=16,
        textColor=colors.HexColor(_accent), spaceBefore=10,
        spaceAfter=4, keepWithNext=1)
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontName=_bold_font,
        fontSize=20, leading=24, alignment=0, spaceAfter=4)
    chart_title_style = ParagraphStyle(
        "ChartTitle", parent=normal, fontSize=10.5, leading=13.5,
        spaceBefore=8, spaceAfter=1, keepWithNext=1)
    chart_subtitle_style = ParagraphStyle(
        "ChartSubtitle", parent=normal, fontSize=8.5, leading=11,
        textColor=colors.HexColor("#5b6b7c"), spaceAfter=3,
        keepWithNext=1)
    note_style = ParagraphStyle(
        "TableNote", parent=normal, fontSize=7.5, leading=10,
        textColor=colors.HexColor("#5b6b7c"), spaceBefore=2,
        spaceAfter=6)

    story = []
    if _cust.get("logo_data_uri"):
        try:
            import base64 as _b64

            from PIL import Image as _PILImage
            from reportlab.platypus import Image as _RLImage

            _raw = _b64.b64decode(_cust["logo_data_uri"].split(",", 1)[1])
            _img = _PILImage.open(io.BytesIO(_raw)).convert("RGB")
            _buf = io.BytesIO()
            _img.save(_buf, format="PNG")
            _buf.seek(0)
            story.append(_RLImage(_buf, width=35 * mm, height=18 * mm,
                                  kind="proportional"))
            story.append(Spacer(1, 3 * mm))
        except Exception:
            pass
    story.append(Paragraph(
        markup(_cust.get("title") or "AI Data Analyst Agent — Report",
               bold=True), title_style))
    if _cust.get("subtitle"):
        story.append(Paragraph(markup(_cust["subtitle"]), normal))
    story.append(Paragraph(markup(
        "Presentation-ready export · Generated "
        f"{data['generated']} · Data quality "
        f"{data['data_quality']['score']}/100 "
        f"({data['data_quality']['grade']})"), normal))
    story.append(Spacer(1, 4 * mm))

    def heading(text):
        story.append(Paragraph(markup(text, bold=True), heading_style))

    def bullets(lines):
        for line in lines:
            if line is None or str(line).strip() == "":
                continue
            story.append(Paragraph(
                "• " + markup(line, allow_bold=True), bullet_style))
        story.append(Spacer(1, 2 * mm))

    def table(frame: pd.DataFrame, max_rows=12, *, col_widths=None,
              font_size=None, align_right=(), bold_cols=(),
              preformatted=False, currency_cols=(),
              priority_overrides=None):
        """Readable table: selected columns, exact values, no cut text."""
        if frame is None or len(frame) == 0 or not len(frame.columns):
            return
        total_rows = len(frame)
        shown = frame if max_rows is None else frame.head(max_rows)
        columns = list(shown.columns)
        formatted = []
        for _, row in shown.iterrows():
            formatted.append([
                str(row[col]) if preformatted else
                pretty_label(str(row[col])) if col == "metric" else
                _format_chart_value(
                    row[col], {"measure": col, "aggregation": "sum",
                               "currency_symbol": _report_currency,
                               "value_format": "number"})
                if col in currency_cols
                and isinstance(row[col], (int, float))
                and not isinstance(row[col], bool)
                and pd.notna(row[col]) else
                _pdf_format_cell(
                    row[col], str(col)
                    if col != "value" or "metric" not in shown.columns
                    else str(row.get("metric", "")))
                for col in columns])
        if col_widths is not None:
            selected = list(range(len(columns)))
            widths, omitted = list(col_widths), []
            size = font_size or 8.5
        else:
            size = font_size or (8.5 if len(columns) <= 4 else
                                 8.0 if len(columns) <= 6 else
                                 7.5 if len(columns) <= 8 else 7.0)
            selected, widths, omitted = _pdf_table_layout(
                shown, formatted, _pdf_font, size, available,
                fonts_ok=fonts_ok,
                priority_overrides=priority_overrides)
        cell_style = ParagraphStyle(
            f"cell{size}", parent=normal, fontSize=size,
            leading=size + 2.4, spaceAfter=0)
        right_style = ParagraphStyle(
            f"cellR{size}", parent=cell_style, alignment=2)
        bold_style = ParagraphStyle(
            f"cellB{size}", parent=cell_style, fontName=_bold_font)
        head_style = ParagraphStyle(
            f"head{size}", parent=cell_style, fontName=_bold_font,
            textColor=colors.white)
        rows = [[Paragraph(markup(pretty_label(str(columns[i])),
                                  bold=True), head_style)
                 for i in selected]]
        for formatted_row in formatted:
            cells = []
            for pos, idx in enumerate(selected):
                col = columns[idx]
                value = formatted_row[idx]
                is_number = bool(re.fullmatch(
                    r"[₹$€£]?-?[\d,]+(\.\d+)?%?", value.strip()))
                style = bold_style if col in bold_cols else (
                    right_style if col in align_right or is_number
                    else cell_style)
                cells.append(Paragraph(
                    markup(value, bold=col in bold_cols), style))
            rows.append(cells)
        table_flowable = Table(rows, repeatRows=1, colWidths=widths)
        table_flowable.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_accent)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4,
             colors.HexColor("#b8c4d0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#eef3f8")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(table_flowable)
        notes = []
        if omitted:
            notes.append(
                f"Showing {len(selected)} of {len(columns)} columns "
                "for readability. Omitted: " + ", ".join(omitted)
                + ". Full table is in the Excel export.")
        if max_rows is not None and total_rows > max_rows:
            notes.append(
                f"Showing top {max_rows} of {total_rows} rows. "
                "Full table is in the Excel export.")
        if notes:
            story.append(Paragraph(markup(" ".join(notes)),
                                   note_style))
        else:
            story.append(Spacer(1, 3 * mm))

    def chart_block(chart: dict):
        """Chart title + visual + exact data table underneath."""
        title = _pdf_clean_text(chart.get("title"))
        subtitle = _pdf_clean_text(
            chart.get("subtitle") or chart.get("reason") or "")
        header = [Paragraph(
            markup(f"<b>{title}</b>", allow_bold=True),
            chart_title_style)]
        if subtitle:
            header.append(Paragraph(markup(subtitle),
                                    chart_subtitle_style))
        drawing = None
        try:
            drawing = _chart_drawing(
                chart, width=available, accent=_accent,
                fonts_ok=fonts_ok, base_font=_pdf_font,
                bold_font=_bold_font)
        except Exception:
            drawing = None  # table below still carries the numbers
        if drawing is not None:
            story.append(KeepTogether(header + [drawing]))
        else:
            story.extend(header)
        # Exact data table: every row, currency/percent/unit kept.
        labels, series, x_col = _chart_series(chart)
        if not labels or not series:
            return
        data = chart.get("data")
        if data is None:
            data = pd.DataFrame(chart.get("rows") or [])
        group_header = pretty_label(str(x_col))
        if str(x_col).lower() in ("month", "date") or \
                chart.get("group_by") == "__month__":
            group_header = "Month"
        if str(x_col).lower() == "band":
            group_header = f"{pretty_label(chart.get('measure'))} band"
        frame_data = {group_header: labels}
        align_right = []
        if len(series) == 1:
            header_name = _chart_value_header(chart)
            frame_data[header_name] = [
                _format_chart_value(v, chart) for v in series[0][1]]
            align_right.append(header_name)
            values = [v for v in series[0][1] if v is not None]
            if chart.get("purpose") == "share" and values and \
                    all(v >= 0 for v in values) and sum(values) > 0:
                total = sum(values)
                frame_data["Share"] = [
                    f"{v / total * 100:.1f}%" if v is not None else ""
                    for v in series[0][1]]
                align_right.append("Share")
        else:
            for name, series_values in series:
                frame_data[name] = [
                    _format_chart_value(v, chart) for v in series_values]
                align_right.append(name)
        if "partial" in data.columns:
            frame_data["Partial month"] = [
                "Yes" if bool(v) else "No"
                for v in data["partial"].tolist()]
        frame = pd.DataFrame(frame_data)
        n_cols = len(frame.columns)
        if n_cols == 2:
            widths = [available * 0.52, available * 0.48]
        elif n_cols == 3:
            widths = [available * 0.44, available * 0.34,
                      available * 0.22]
        else:
            first = available * 0.24
            rest = (available - first) / (n_cols - 1)
            widths = [first] + [rest] * (n_cols - 1)
        table(frame, max_rows=None, col_widths=widths, font_size=8.5,
              align_right=tuple(align_right), preformatted=True)

    heading("KPIs")
    table(_pdf_kpi_frame(data),
          max_rows=None,
          col_widths=[available * 0.30, available * 0.22,
                      available * 0.48],
          font_size=8.5, bold_cols=("Exact value",))
    heading("Executive summary — prioritised insights "
            "(highest priority first)")
    bullets([data["industry"]["priority"]["summary"]])
    table(data["industry"]["priority"]["table"], max_rows=8)
    heading("Data validation (before cleaning choices)")
    bullets([data["validation"]["summary"]])
    table(data["validation"]["table"], max_rows=15)
    _ind = data["industry"]
    if _ind["rfm"].get("ok"):
        heading("Customer RFM segments")
        bullets([_ind["rfm"]["summary"], _ind["rfm"]["limits"]])
        table(_ind["rfm"]["segments"], max_rows=10)
    if _ind["cohort"].get("ok"):
        heading("Cohort retention %")
        bullets([_ind["cohort"]["summary"], _ind["cohort"]["limits"]])
        table(_ind["cohort"]["table"], max_rows=12)
    if _ind["churn"].get("ok"):
        heading("Churn risk — save list")
        bullets([_ind["churn"]["summary"], _ind["churn"]["limits"]])
        table(_ind["churn"]["table"], max_rows=15)
    if _ind["alerts"].get("ok") and len(_ind["alerts"]["table"]):
        heading("Anomaly alerts")
        bullets([_ind["alerts"]["summary"], _ind["alerts"]["limits"]])
        table(_ind["alerts"]["table"], max_rows=12)
    _domain = _ind.get("domain") or {}
    if _domain.get("ok") and _domain.get("kpis"):
        heading("Domain KPIs")
        table(pd.DataFrame([{"metric": k, "value": v} for k, v in
                            _domain["kpis"].items()]), max_rows=None,
              col_widths=[available * 0.58, available * 0.42],
              font_size=8.5)
        if _domain.get("table") is not None and len(_domain["table"]):
            table(_domain["table"], max_rows=12)
    if _ind["email_crm"].get("ok"):
        heading("Email / CRM funnel")
        bullets([_ind["email_crm"]["summary"],
                 _ind["email_crm"]["limits"]])
        table(pd.DataFrame([{"metric": k, "value": v} for k, v in
                            _ind["email_crm"]["kpis"].items()]),
              max_rows=15,
              col_widths=[available * 0.58, available * 0.42],
              font_size=8.5)
        for _name, _tbl in _ind["email_crm"]["breakdowns"].items():
            story.append(Paragraph(
                markup(f"<b>By {_name}</b>", allow_bold=True), normal))
            table(_tbl, max_rows=12)
    if data.get("custom_charts"):
        heading("Your custom dashboard (chart builder layout)")
        for _chart in data["custom_charts"]:
            _spec = dict(_chart)
            _spec.setdefault("subtitle",
                             f"{_chart.get('aggregation')} "
                             f"{_chart.get('measure') or 'count'} by "
                             f"{_chart.get('breakdown')}, "
                             f"{_chart.get('chart_type')}"
                             + (f", filters {_chart['filters']}"
                                if _chart.get("filters") else ""))
            if _report_currency and not _spec.get("currency_symbol") \
                    and _spec.get("aggregation") != "count" and \
                    set(re.split(r"[^a-z]+",
                                 str(_spec.get("measure") or "").lower())) \
                    & _money_tokens:
                _spec["currency_symbol"] = _report_currency
            if _chart.get("ok") is False:
                story.append(Paragraph(
                    markup(f"<b>{_chart.get('title')}</b> — not "
                           "available on the current filtered data.",
                           allow_bold=True), normal))
                continue
            chart_block(_spec)
    heading("Definitions")
    bullets(data["definitions"])
    heading("Data quality")
    bullets([data["data_quality"]["summary"]] +
            [f"[{i['severity']}] {i['detail']}"
             for i in data["data_quality"]["issues"]])
    heading("Insights")
    bullets(data["insights"])
    heading("What is wrong")
    bullets(data["bullets"]["wrong"])
    heading("Future insights")
    bullets(data["bullets"]["future"])
    heading("What to do")
    bullets(data["bullets"]["actions"])
    heading("Dashboard charts")
    for chart in data["charts"]:
        chart_block(chart)
    heading("Recommendations (evidence + steps)")
    for rec in data["recommendations"]:
        bullets([f"<b>{rec['title']}</b> — Evidence: {rec['evidence']}"] +
                [f"{i + 1}. {s}" for i, s in enumerate(rec["steps"])])
    if data["forecast"].get("ok"):
        _fc = data["forecast"]
        heading(f"Forecast — {pretty_label(_fc.get('measure'))}, "
                f"{_fc.get('period_label')} "
                f"({_fc.get('model', 'single model')})")
        _word = _fc.get("period_word") or "average"
        bullets([f"Predicted {_word}: "
                 f"{format_number(_fc.get('total_predicted'))} "
                 f"(range {format_number(_fc.get('total_lower'))}–"
                 f"{format_number(_fc.get('total_upper'))}).",
                 f"Method: {_fc['method']}. {_fc['limits']}"])
        table(data["forecast"]["forecast"], max_rows=None,
              currency_cols=money_cols(data["forecast"]["forecast"],
                                       _fc.get("measure")))
    if data["ml"].get("ok"):
        heading("Model leaderboard (3-month backtest, incl. "
                "seasonal-naive benchmark)")
        bullets([data["ml"]["summary"], data["ml"]["limits"]])
        table(data["ml"]["comparison"], max_rows=None,
              currency_cols=money_cols(
                  data["ml"]["comparison"],
                  data["forecast"].get("measure")))
    if data["anomaly"].get("ok"):
        heading("Anomalies (IsolationForest)")
        bullets([data["anomaly"]["summary"]])
        table(data["anomaly"]["table"], max_rows=10,
              currency_cols=money_cols(data["anomaly"]["table"]),
              priority_overrides={"suggested_action": 35,
                                  "anomaly_score": 30})
    if data["rca"].get("ok"):
        heading("KPI drop root-cause analysis")
        bullets([data["rca"]["summary"]] + data["rca"]["reasons"]
                + data["rca"]["steps"])
        top = data["rca"]["top_contributor"]
        if top:
            table(data["rca"]["dimensions"][top["dimension"]],
                  max_rows=None)
    run = data.get("agent_run")
    if run is not None:
        heading("Agent trace (planner steps)")
        bullets([f"Goal: {run.goal}", f"Planner: {run.planner}"] +
                [f"Step {t['step']}: {t['tool']} — {t['reason']} "
                 f"[{t['status']}, {t['ms']} ms]" for t in run.trace])
        heading("Agent final answer")
        bullets([run.final_answer])
    heading("Honest limits")
    bullets(["Sample data in the demo is synthetic; uploaded files "
             "are analyzed as-is.",
             "Forecast/ML assume past pattern continues; backtest is "
             "last 3 months only.",
             "Neural net is a small MLP demo, not large deep learning.",
             "RCA shows where a drop came from, not the human/process "
             "cause inside a segment."])

    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#b8c4d0"))
        canvas.setLineWidth(0.5)
        canvas.line(15 * mm, 13 * mm, A4[0] - 15 * mm, 13 * mm)
        canvas.setFillColor(colors.HexColor("#5b6b7c"))
        footer_text = ("AI Data Analyst Agent — verify numbers "
                       "against source data before decisions.")
        cursor = 15 * mm
        for segment, kind in _pdf_runs(_pdf_clean_text(footer_text)):
            name = _pdf_run_font(kind, _pdf_font, False, fonts_ok)
            canvas.setFont(name, 7.5)
            canvas.drawString(cursor, 9.5 * mm, segment)
            cursor += canvas.stringWidth(segment, name, 7.5)
        canvas.setFont(_pdf_font, 7.5)
        canvas.drawRightString(A4[0] - 15 * mm, 9.5 * mm,
                               f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
