"""Deep QA P1/P2 regressions: dark text/buttons, cleaning flags,
insight contradictions, multi-part + churn Q&A, filter banner,
currency, filtered forecast horizon, chart labels, churn median."""
import pandas as pd

from src.agent import answer_question
from src.analyzer import currency_info, data_definitions, profile
from src.charts import apply_chart_theme, build_chart
from src.cleaning import clean_data
from src.customer_analytics import churn_risk
from src.dashboard import (bullet_insights, dashboard_filter_columns,
                           dashboard_plan, filter_banner_text)
from src.recommend import recommendations
from src.sample_data import (make_sample_customers, make_sample_sales,
                             make_sample_tickets)
from src.ui_style import (THEMES, build_css, contrast_ratio,
                          readable_foreground)


def test_button_foreground_contrast_every_theme():
    for name, theme in THEMES.items():
        fg = readable_foreground(theme["accent"])
        assert contrast_ratio(fg, theme["accent"]) >= 4.5, name
        css = build_css(name, "Default (sans)", theme["text"], 16)
        assert ".stDownloadButton > button" in css
        assert 'button[kind="primary"]' in css
        assert f"color: {fg}" in css


def test_dark_chart_text_forced_readable():
    df = pd.DataFrame({"category_name": ["Very Long Category Name", "B"],
                       "sales_amount": [10, 5]})
    fig = build_chart(df, "category_name", "sales_amount", "Bar")
    apply_chart_theme(fig, template="plotly_dark", background="#0e1117",
                      font_color="#000000")  # unreadable preset replaced
    assert contrast_ratio(fig.layout.font.color, "#0e1117") >= 4.5
    assert fig.layout.xaxis.title.text == "Category Name"
    assert fig.layout.yaxis.title.text == "Sales Amount"
    assert fig.data[0].textfont.color == fig.layout.font.color
    # Outside bar labels get axis headroom, not clipping.
    assert fig.layout.yaxis.range[1] > 10


def test_cleaning_flags_excluded_from_kpi_filters_builder():
    cleaned = clean_data(make_sample_sales(), duplicates="flag",
                         outliers="flag")["df"]
    prof = profile(cleaned)
    assert "is_exact_duplicate" in prof.flag_cols
    assert not any(c in prof.numeric_cols + prof.categorical_cols
                   for c in prof.flag_cols)
    labels = [k["label"] for k in dashboard_plan(cleaned)["kpis"]]
    assert not any("duplicate" in x.lower() or "outlier" in x.lower()
                   for x in labels)
    assert not any(c in dashboard_filter_columns(cleaned)
                   for c in prof.flag_cols)


def test_binary_kpi_rate_not_sum_and_rca_first_no_duplicates():
    tickets = make_sample_tickets()
    plan = dashboard_plan(tickets)
    labels = [k["label"] for k in plan["kpis"]]
    assert "Total Rca Correct" not in labels
    assert any("rate" in x.lower() for x in labels)
    titles = [c["title"] for c in plan["charts"]]
    assert any("rate %" in t for t in titles)
    bullets = bullet_insights(tickets)
    # Dynamic sample: exact rates move with the calendar.
    assert "rca_correct went from" in bullets["wrong"][0]
    assert "Billing" in bullets["wrong"][0]
    assert "partial month" in bullets["wrong"][0]
    # Contributor explained once, not three times.
    assert sum("Biggest contributor" in w
               for w in bullets["wrong"]) == 1
    assert not any("weakest" in w.lower() for w in bullets["wrong"])
    assert "Billing" in bullets["actions"][0]
    # Repeated ticket rows are not called deletable duplicates.
    assert any("Do not delete blindly" in w for w in bullets["wrong"])


def test_alerts_contradiction_and_horizon_action():
    sales = make_sample_sales()
    bullets = bullet_insights(sales, horizon=12)
    assert not any(w.startswith("No major problem")
                   for w in bullets["wrong"])
    assert any("alert" in w.lower() for w in bullets["wrong"])
    assert any("Plan next 12 months" in a for a in bullets["actions"])
    recs = recommendations(sales, horizon=12)
    assert any(r["title"].startswith("Plan next 12 months") for r in recs)


def test_churn_query_and_missing_breakdown():
    customers = make_sample_customers()
    ans = answer_question("which customers are at high churn risk?",
                          customers)
    assert "High risk" in ans.text
    assert not ans.table.empty
    assert set(ans.table["risk_band"]) == {"High"}
    ans2 = answer_question("churn risk by segment", customers)
    assert "no 'segment' column" in ans2.text
    assert not ans2.table.empty  # overall list, honestly labelled


def test_churn_median_basis_labelled():
    result = churn_risk(make_sample_customers())
    table = result["all_customers"]
    single = table[table["distinct_active_days"] == 1]
    assert len(single)
    assert single["median_gap_days"].isna().all()
    assert single["median_gap_basis"].str.contains("assumed 90d").all()
    assert single["reason"].str.contains("assumed 90d").any()
    assert not single["reason"].str.contains("own median gap").any()


def test_multi_part_totals_and_partial_breakdown():
    sales = make_sample_sales()
    ans = answer_question("total sales and total profit", sales)
    assert "Total Sales" in ans.text and "Total Profit" in ans.text
    assert len(ans.table) == 2
    ans2 = answer_question("sales by region and profit by category", sales)
    assert "South" in ans2.text          # answerable clause answered
    assert "no 'category' column" in ans2.text  # other clause named


def test_value_compare_present_and_absent():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01"] * 4),
        "category": ["Technology", "Technology", "Furniture", "Furniture"],
        "sales": [100.0, 200.0, 150.0, 50.0],
        "profit": [30.0, 60.0, 10.0, 5.0]})
    ans = answer_question(
        "compare Technology vs Furniture on sales, profit and margin, "
        "then prioritize", df)
    assert "Technology" in ans.text and "Furniture" in ans.text
    assert "Margin %" in ans.text and "Prioritize" in ans.text
    assert len(ans.table) == 2
    missing = answer_question(
        "compare Technology vs Furniture on sales, profit and margin, "
        "then prioritize", make_sample_sales())
    assert "do not both appear" in missing.text
    assert "won't substitute a year" in missing.text


def test_filter_banner_truthful():
    assert filter_banner_text(600, 600, {}, "2025-01-01",
                              "2025-01-01") is None
    banner = filter_banner_text(600, 150, {"region": ["North"]})
    assert "Region = North" in banner and "150 of 600" in banner
    assert "forecast" in banner


def test_currency_source_units_not_rupees():
    # Sample states INR explicitly now; a user file without any
    # stated currency must still be source units, never rupees.
    assert currency_info(make_sample_sales())["code"] == "INR"
    sales = make_sample_sales().drop(columns=["currency"])
    assert currency_info(sales)["label"].startswith("source units")
    assert any("not a rupee claim" in d for d in data_definitions(sales))
    kpi = next(k for k in dashboard_plan(sales)["kpis"]
               if k["label"] == "Total Sales")
    assert "source units" in kpi["help"]
    usd = sales.assign(currency="USD")
    assert currency_info(usd)["code"] == "USD"
