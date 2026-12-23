import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean_data, validate_data
from src.customer_analytics import (anomaly_alerts, churn_risk,
                                    cohort_retention, email_crm_analysis,
                                    industry_analytics, prioritized_insights,
                                    rfm_analysis)
from src.html_dashboard import export_interactive_html
from src.planner import rule_plan
from src.report import build_report_data, export_excel, export_pdf


def customer_df():
    rng = np.random.default_rng(42)
    rows = []
    for c in range(60):
        start = c % 6
        for m in range(start, 14):
            if rng.random() < 0.75:
                rows.append({
                    "customer_id": f"C{c:03d}",
                    "order_date": pd.Timestamp("2025-01-15")
                    + pd.offsets.MonthBegin(m),
                    "sales": float(rng.integers(100, 3000)),
                    "region": rng.choice(["North", "South", "East"])})
    # One clearly lost high-value customer.
    rows.append({"customer_id": "LOST1",
                 "order_date": pd.Timestamp("2025-01-15"),
                 "sales": 50000.0, "region": "North"})
    return pd.DataFrame(rows)


def test_rfm_segments_and_shares():
    result = rfm_analysis(customer_df())
    assert result["ok"]
    assert result["segments"]["customer_share_pct"].sum() == pytest.approx(100, abs=0.5)
    assert result["segments"]["monetary_share_pct"].sum() == pytest.approx(100, abs=0.5)
    assert set(result["table"]["segment"]) <= {
        "Champions", "Loyal", "New / Promising", "At Risk",
        "Lost / Hibernating", "Big Spenders", "Needs Attention"}
    assert result["table"]["recommended_action"].notna().all()


def test_rfm_honest_refusal_without_customer():
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=10),
                       "sales": range(10)})
    assert not rfm_analysis(df)["ok"]
    assert not cohort_retention(df)["ok"]
    assert not churn_risk(df)["ok"]


def test_cohort_retention_bounds_and_blanks():
    result = cohort_retention(customer_df())
    assert result["ok"]
    vals = result["table"].filter(like="month_").values
    finite = vals[~pd.isna(vals)]
    assert ((finite >= 0) & (finite <= 100)).all()
    assert result["table"]["month_0"].eq(100).all()


def test_churn_risk_score_and_masking():
    df = customer_df()
    df["customer_id"] = df["customer_id"] + "@example.com"
    df = df.rename(columns={"customer_id": "customer_email"})
    result = churn_risk(df)
    assert result["ok"]
    assert result["table"]["churn_risk_score"].between(0, 100).all()
    assert not result["table"]["customer"].str.contains("C001@").any()
    assert result["table"].iloc[0]["churn_risk_score"] >= \
        result["table"].iloc[-1]["churn_risk_score"]


def test_anomaly_alerts_spike():
    months = pd.date_range("2025-01-01", periods=12, freq="MS")
    df = pd.DataFrame({"date": months,
                       "sales": [1000] * 11 + [3000]})
    result = anomaly_alerts(df)
    assert result["ok"] and len(result["table"]) >= 1
    assert result["table"].iloc[-1]["type"] == "spike"


def test_email_crm_funnel_and_warnings():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "email": [f"u{i}@x.com" for i in range(200)],
        "campaign": ["A"] * 100 + ["B"] * 100,
        "status": rng.choice(["Lead", "Qualified", "Won"], 200),
        "sent": 1, "opened": rng.integers(0, 2, 200),
        "clicked": rng.integers(0, 2, 200),
        "bounced": [1] * 20 + [0] * 180,
        "date": pd.date_range("2026-01-01", periods=200)})
    result = email_crm_analysis(df)
    assert result["ok"] and result["kpis"]["unique_emails"] == 200
    assert result["kpis"]["bounce_rate_pct"] == 10.0
    assert result["warnings"]
    assert "campaign" in result["breakdowns"]


def test_email_crm_refusal_generic():
    df = pd.DataFrame({"product": ["a", "b"], "sales": [1, 2]})
    assert not email_crm_analysis(df)["ok"]


def test_prioritized_insights_sorted():
    result = prioritized_insights(customer_df())
    scores = result["table"]["score"].tolist()
    assert scores == sorted(scores, reverse=True)
    assert result["table"].iloc[0]["priority"] in ("P1", "P2", "P3")


def messy_df():
    return pd.DataFrame({
        "customer": [" Alice ", "alice", "Bob", "Bob", None, "unknown"],
        "amount": ["₹1,000", "2000", "3000", "3000", "bad", "500"],
        "quantity": [1, 2, -1, -1, 3, 1000],
        "date": ["2026-01-01", "2026-01-02", "2026-01-03",
                 "2026-01-03", "not-a-date", "2026-01-06"],
        "region": ["North", "north", "South", "South", None, "East"]})


def test_validation_report():
    result = validate_data(messy_df())
    assert result["ok"]
    table = result["table"].set_index("column")
    assert table.loc["customer", "sentinel_labels"] == 1
    assert table.loc["customer", "missing"] == 2
    assert result["duplicates"] >= 1


def test_cleaning_choices_audit_before_after():
    original = messy_df()
    result = clean_data(original, missing="impute_median",
                        duplicates="drop", outliers="cap")
    cleaned = result["df"]
    assert len(original) == 6  # original untouched
    assert result["after"]["duplicate_rows"] == 0
    assert result["after"]["missing_cells"] < result["before"]["missing_cells"]
    steps = set(result["audit"]["step"])
    assert "sentinel_to_missing" in steps
    assert "drop_duplicates" in steps
    assert set(result["comparison"]["metric"]) >= {"rows", "quality_score"}
    # Case variants merged.
    assert cleaned["region"].dropna().str.lower().nunique() == \
        cleaned["region"].nunique()


def test_cleaning_drop_rows_and_invalid_choice():
    result = clean_data(messy_df(), missing="drop_rows",
                        duplicates="keep", outliers="keep")
    assert result["df"].isna().sum().sum() == 0
    with pytest.raises(ValueError):
        clean_data(messy_df(), missing="guess")


def test_planner_new_tools():
    df = customer_df()
    tools = [s.tool for s in rule_plan(
        "RFM segments, cohort retention, churn risk and email campaign "
        "priority, clean missing duplicates", df)]
    for expected in ("rfm", "cohort", "churn", "email_crm", "priority",
                     "cleaning"):
        assert expected in tools


def test_exports_include_industry_and_validation():
    df = customer_df()
    data = build_report_data(df)
    assert data["industry"]["rfm"]["ok"]
    assert data["validation"]["ok"]
    xlsx = export_excel(data)
    pdf = export_pdf(data)
    html = export_interactive_html(df)
    assert len(xlsx) > 1000 and pdf[:4] == b"%PDF"
    text = html.decode()
    assert "prioritised insights" in text
    assert "Customer RFM segments" in text
    assert "Data validation" in text


def test_industry_analytics_one_call():
    result = industry_analytics(customer_df())
    assert set(result) == {"rfm", "cohort", "churn", "alerts",
                           "email_crm", "domain", "priority"}


def test_chart_builder_custom_layout_and_export():
    from src.chart_builder import (DashboardLayout, builder_options,
                                   make_chart_spec)
    df = customer_df()
    opts = builder_options(df)
    assert "sales" in opts["measures"] and "region" in opts["breakdowns"]
    spec = make_chart_spec(df, "sales", "region", chart_type="Donut",
                           aggregation="sum", top_n=5,
                           filters={"region": ["North"]})
    assert spec["ok"] and spec["rows_used"] < len(df)
    bad = make_chart_spec(df, "nope", "region")
    assert not bad["ok"]
    layout = DashboardLayout()
    assert layout.add(spec)["action"] == "added"
    assert layout.add(spec)["action"] == "updated"  # dedupe same chart
    monthly = make_chart_spec(df, "sales", "order_date (monthly)",
                              chart_type="Pie")
    assert monthly["ok"] and monthly["chart_type"] == "Line"
    layout.add(monthly)
    assert layout.move(1, -1) and layout.charts[0]["kind"] == "trend"
    exported = layout.to_export()
    rebuilt, skipped = DashboardLayout.from_export(df, exported)
    assert len(rebuilt.charts) == 2 and not skipped
    assert layout.remove(0) and len(layout.charts) == 1
    # Layout travels into exports.
    data = build_report_data(df, custom_charts=exported)
    assert len(export_excel(data)) > 1000
    assert export_pdf(data)[:4] == b"%PDF"
    html = export_interactive_html(df, custom_charts=exported).decode()
    assert "Your custom dashboard" in html


def test_dashboard_customization_and_exports():
    import base64
    from src.ui_style import (DashboardCustomization, image_data_uri)
    # 1x1 transparent PNG
    import io as _io
    from PIL import Image as _Image
    _buf = _io.BytesIO()
    _Image.new("RGB", (4, 4), (18, 52, 86)).save(_buf, format="PNG")
    png = _buf.getvalue()
    uri = image_data_uri(png, "logo.png")
    assert uri.startswith("data:image/png;base64,")
    with pytest.raises(ValueError):
        image_data_uri(b"not an image", "x.png")
    with pytest.raises(ValueError):
        image_data_uri(b"\x89PNG\r\n\x1a\n" + b"0" * (2 * 1024 * 1024), "big.png")
    cust = DashboardCustomization(
        title="Sales Command Center", subtitle="Weekly review",
        theme="Ocean Blue", font="Georgia", accent_color="#123456",
        background_color="#eef6ff", font_color="#111111",
        logo_data_uri=uri, background_image_data_uri=uri).validated()
    assert "background-image" in cust.css()
    assert DashboardCustomization.from_export(cust.to_export()).title == \
        "Sales Command Center"
    df = customer_df()
    data = build_report_data(df, customization=cust.to_export())
    assert len(export_excel(data)) > 1000
    assert export_pdf(data)[:4] == b"%PDF"
    html = export_interactive_html(
        df, title=cust.title, customization=cust.to_export()).decode()
    assert "Sales Command Center" in html
    assert "Weekly review" in html or "customSubtitle" in html
    assert "data:image/png" in html
