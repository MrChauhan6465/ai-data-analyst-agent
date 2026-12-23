"""Exportable report: PDF (reportlab) + Excel (openpyxl) downloads.

The report bundles everything the agent computed — KPIs, data quality,
insights, recommendations, forecast + ML model comparison, anomalies,
KPI-drop RCA, and the agent trace — so a manager can share it without
opening the app. Numbers come from the same tool functions the UI uses.
"""
from __future__ import annotations

import io
from datetime import date

import pandas as pd

from src.analyzer import (data_definitions, format_number, insights, kpis,
                          pretty_label)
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


def export_excel(data: dict) -> bytes:
    """Multi-sheet Excel workbook."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame([{"generated": data["generated"],
                       "data_quality_score": data["data_quality"]["score"],
                       "data_quality_grade": data["data_quality"]["grade"]}]) \
            .to_excel(writer, sheet_name="Summary", index=False)
        _kpi_table(data).to_excel(writer, sheet_name="KPIs", index=False)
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
            frame.insert(0, "chart", chart["title"])
            frame.columns = ["chart", "group", "value"][:len(frame.columns)]
            chart_rows.append(frame)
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
                table.to_excel(writer, sheet_name=f"RCA {dim}"[:31], index=False)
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
                _tbl.to_excel(writer, sheet_name=f"Email CRM {_name}"[:31],
                              index=False)
        for _i, _chart in enumerate(data.get("custom_charts") or [], 1):
            pd.DataFrame(_chart["rows"]).to_excel(
                writer, sheet_name=f"Custom Chart {_i}"[:31], index=False)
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
        # Presentation: header style, freeze panes, filters, widths.
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
        _accent = (data.get("customization") or {}).get("accent_color") or "#1f4e79"
        header_fill = PatternFill("solid", fgColor=_accent.lstrip("#").upper())
        header_font = Font(color="FFFFFF", bold=True)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.sheet_properties.pageSetUpPr.fitToPage = True
            sheet.page_setup.orientation = "landscape"
            sheet.page_setup.fitToWidth = 1
            sheet.page_setup.fitToHeight = 0
            sheet.print_title_rows = "1:1"
            if sheet.max_row > 1 and sheet.max_column > 1:
                sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.fill = header_fill
                cell.font = header_font
            for idx, column in enumerate(sheet.columns, 1):
                values = [str(c.value)[:60] for c in column
                          if c.value is not None]
                width = min(70, max(12, max((len(v) for v in values),
                                            default=12) + 2))
                sheet.column_dimensions[get_column_letter(idx)].width = width
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, float):
                        cell.number_format = '#,##0'
    return buffer.getvalue()


def export_pdf(data: dict) -> bytes:
    """Professional PDF report (reportlab Platypus)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=15 * mm, bottomMargin=15 * mm,
                            leftMargin=15 * mm, rightMargin=15 * mm,
                            title="AI Data Analyst Agent Report")
    styles = getSampleStyleSheet()
    _cust = data.get("customization") or {}
    _font_map = {"Georgia": "Times-Roman", "Times New Roman": "Times-Roman",
                 "Courier New": "Courier"}
    _pdf_font = _font_map.get(_cust.get("font"), "Helvetica")
    for _style in styles.byName.values():
        try:
            _style.fontName = _pdf_font
        except Exception:
            pass
    story = []
    if _cust.get("logo_data_uri"):
        try:
            import base64 as _b64
            from reportlab.platypus import Image as _RLImage
            _raw = _b64.b64decode(_cust["logo_data_uri"].split(",", 1)[1])
            from PIL import Image as _PILImage
            _img = _PILImage.open(io.BytesIO(_raw)).convert("RGB")
            _buf = io.BytesIO(); _img.save(_buf, format="PNG"); _buf.seek(0)
            story.append(_RLImage(_buf, width=35 * mm,
                                  height=18 * mm, kind="proportional"))
            story.append(Spacer(1, 3 * mm))
        except Exception:
            pass
    story += [Paragraph(_cust.get("title") or "AI Data Analyst Agent — Report",
                        styles["Title"])] + (
        [Paragraph(_cust["subtitle"], styles["Normal"])]
        if _cust.get("subtitle") else []) + [
             Paragraph("Presentation-ready export · Generated " + f"{data['generated']} · Data quality "
                       f"{data['data_quality']['score']}/100 "
                       f"({data['data_quality']['grade']})", styles["Normal"]),
             Spacer(1, 6 * mm)]

    def heading(text):
        story.append(Paragraph(text, styles["Heading2"]))
        story.append(Spacer(1, 2 * mm))

    def bullets(lines):
        import html as _html
        for line in lines:
            # Keep intentional <b> in recommendation titles, escape data.
            text = _html.escape(str(line)).replace(
                "&lt;b&gt;", "<b>").replace("&lt;/b&gt;", "</b>")
            story.append(Paragraph(f"• {text}", styles["Normal"]))
        story.append(Spacer(1, 3 * mm))

    def table(frame: pd.DataFrame, max_rows=12):
        if frame is None or frame.empty:
            return
        frame = frame.head(max_rows)
        def _fmt(v):
            if isinstance(v, float):
                return format_number(v, decimals=1 if abs(v) < 100 else 0)
            return str(v)[:60]
        rows = [[str(c) for c in frame.columns]] + \
               [[_fmt(v) for v in row] for row in frame.itertuples(index=False)]
        t = Table(rows, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_cust.get("accent_color") or "#1f4e79")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#eef3f8")]),
        ]))
        story.append(t)
        story.append(Spacer(1, 4 * mm))

    heading("KPIs")
    table(_kpi_table(data))
    heading("Executive summary — prioritised insights (P1 first)")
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
    if _ind["alerts"].get("ok"):
        heading("Anomaly alerts")
        bullets([_ind["alerts"]["summary"], _ind["alerts"]["limits"]])
        table(_ind["alerts"]["table"], max_rows=12)
    if _ind["email_crm"].get("ok"):
        heading("Email / CRM funnel")
        bullets([_ind["email_crm"]["summary"], _ind["email_crm"]["limits"]])
        table(pd.DataFrame([{"metric": k, "value": v} for k, v in
                            _ind["email_crm"]["kpis"].items()]), max_rows=15)
        for _name, _tbl in _ind["email_crm"]["breakdowns"].items():
            story.append(Paragraph(f"<b>By {_name}</b>", styles["Normal"]))
            table(_tbl, max_rows=12)
    if data.get("custom_charts"):
        heading("Your custom dashboard (chart builder layout)")
        for _chart in data["custom_charts"]:
            story.append(Paragraph(
                f"<b>{_chart['title']}</b> — {_chart['aggregation']} "
                f"{_chart.get('measure') or 'count'} by "
                f"{_chart['breakdown']}, {_chart['chart_type']}"
                + (f", filters {_chart['filters']}" if _chart.get("filters") else ""),
                styles["Normal"]))
            table(pd.DataFrame(_chart["rows"]), max_rows=15)
    heading("Definitions")
    bullets(data["definitions"])
    heading("Data quality")
    bullets([data["data_quality"]["summary"]] +
            [f"[{i['severity']}] {i['detail']}" for i in data["data_quality"]["issues"]])
    heading("Insights")
    bullets(data["insights"])
    heading("What is wrong")
    bullets(data["bullets"]["wrong"])
    heading("Future insights")
    bullets(data["bullets"]["future"])
    heading("What to do")
    bullets(data["bullets"]["actions"])
    heading("Dashboard charts (data behind the charts)")
    for chart in data["charts"]:
        story.append(Paragraph(
            f"<b>{chart['title']}</b> — {chart['reason']}",
            styles["Normal"]))
        table(chart["data"], max_rows=11)
    heading("Recommendations (evidence + steps)")
    for rec in data["recommendations"]:
        bullets([f"<b>{rec['title']}</b> — Evidence: {rec['evidence']}"] +
                [f"{i+1}. {s}" for i, s in enumerate(rec["steps"])])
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
        table(data["forecast"]["forecast"])
    if data["ml"].get("ok"):
        heading("Model leaderboard (3-month backtest, incl. seasonal-naive benchmark)")
        bullets([data["ml"]["summary"], data["ml"]["limits"]])
        table(data["ml"]["comparison"])
    if data["anomaly"].get("ok"):
        heading("Anomalies (IsolationForest)")
        bullets([data["anomaly"]["summary"]])
        table(data["anomaly"]["table"], max_rows=10)
    if data["rca"].get("ok"):
        heading("KPI drop root-cause analysis")
        bullets([data["rca"]["summary"]] + data["rca"]["reasons"] + data["rca"]["steps"])
        top = data["rca"]["top_contributor"]
        if top:
            table(data["rca"]["dimensions"][top["dimension"]])
    run = data.get("agent_run")
    if run is not None:
        heading("Agent trace (planner steps)")
        bullets([f"Goal: {run.goal}", f"Planner: {run.planner}"] +
                [f"Step {t['step']}: {t['tool']} — {t['reason']} [{t['status']}, {t['ms']} ms]"
                 for t in run.trace])
        heading("Agent final answer")
        bullets([run.final_answer])
    heading("Honest limits")
    bullets(["Sample data in the demo is synthetic; uploaded files are analyzed as-is.",
             "Forecast/ML assume past pattern continues; backtest is last 3 months only.",
             "Neural net is a small MLP demo, not large deep learning.",
             "RCA shows where a drop came from, not the human/process cause inside a segment."])
    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(15 * mm, 10 * mm,
                          "AI Data Analyst Agent — verify numbers "
                          "against source data before decisions.")
        canvas.drawRightString(A4[0] - 15 * mm, 10 * mm,
                               f"Page {doc_.page}")
        canvas.restoreState()
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
